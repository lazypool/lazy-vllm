//! Minimal HTTP front end: POST /v1/completions with a `model` field.
//! HTTP handler threads forward jobs to a single engine thread over a channel.
use crate::engine::{Engine, QueueFull};
use crate::sampler::SamplingParams;
use crate::scheduler::Finished;
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use tokenizers::Tokenizer;

pub struct Job {
    model: String,
    prompt: Vec<u32>,
    params: SamplingParams,
    reply: Sender<Result<Finished, (u16, String)>>,
    abort: Arc<AtomicBool>,
}

fn params_from(v: &Value) -> SamplingParams {
    let d = SamplingParams::default();
    SamplingParams {
        max_new_tokens: v["max_tokens"].as_u64().map_or(d.max_new_tokens, |x| x as usize),
        temperature: v["temperature"].as_f64().map_or(d.temperature, |x| x as f32),
        top_k: v["top_k"].as_u64().map_or(d.top_k, |x| x as usize),
        top_p: v["top_p"].as_f64().map_or(d.top_p, |x| x as f32),
        seed: v["seed"].as_u64().unwrap_or(d.seed),
        ignore_eos: v["ignore_eos"].as_bool().unwrap_or(false),
    }
}

pub enum Msg {
    Job(Job),
    Query(Box<dyn FnOnce(&Engine) + Send>),
}

/// Engine loop: block for work when idle, otherwise drain new jobs and step.
fn engine_loop(mut engine: Engine, rx: Receiver<Msg>) {
    let mut waiters: HashMap<u64, (Sender<Result<Finished, (u16, String)>>, Arc<AtomicBool>)> = HashMap::new();
    loop {
        let mut incoming: Vec<Msg> = rx.try_iter().collect();
        if !engine.has_work() && incoming.is_empty() {
            match rx.recv() {
                Ok(m) => incoming.push(m),
                Err(_) => return,
            }
        }
        let mut jobs = vec![];
        for m in incoming {
            match m {
                Msg::Job(j) => jobs.push(j),
                Msg::Query(f) => f(&engine),
            }
        }
        if !engine.has_work() && jobs.is_empty() {
            continue;
        }
        for j in jobs {
            match engine.add(&j.model, j.prompt, j.params) {
                Ok(id) => {
                    waiters.insert(id, (j.reply, j.abort));
                }
                Err(e) => {
                    let code = if e.is::<QueueFull>() { 503 } else { 400 };
                    let _ = j.reply.send(Err((code, e.to_string())));
                }
            }
        }
        waiters.retain(|&id, (_, a)| {
            if a.load(Ordering::Relaxed) {
                engine.cancel(id);
                return false;
            }
            true
        });
        match engine.step() {
            Ok(done) => {
                for f in done {
                    if let Some((w, _)) = waiters.remove(&f.id) {
                        let _ = w.send(Ok(f));
                    }
                }
            }
            Err(e) => {
                eprintln!("engine step failed: {e:#}");
                for (_, (w, _)) in waiters.drain() {
                    let _ = w.send(Err((500, format!("engine error: {e}"))));
                }
                // Drop queued work so one bad state cannot wedge the server.
                for ent in &mut engine.entries {
                    ent.sched.waiting.clear();
                    ent.sched.running.clear();
                    ent.loaded = None;
                }
            }
        }
    }
}

pub fn query<T: Send + 'static>(tx: &Sender<Msg>, f: impl FnOnce(&Engine) -> T + Send + 'static) -> Option<T> {
    let (rtx, rrx) = channel();
    tx.send(Msg::Query(Box::new(move |e| {
        let _ = rtx.send(f(e));
    })))
    .ok()?;
    rrx.recv().ok()
}

pub struct AbortOnDrop(pub Arc<AtomicBool>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn health(tx: &Sender<Msg>) -> (u16, Value) {
    let (rtx, rrx) = channel();
    let probe = Msg::Query(Box::new(move |e: &Engine| {
        let dev = &e.cfg.device;
        let gpu_ok = candle_core::Tensor::zeros(1, candle_core::DType::F32, dev).and_then(|t| t.to_vec1::<f32>()).is_ok();
        let models: Vec<Value> = e
            .entries
            .iter()
            .map(|x| json!({"id": x.name, "loaded": x.loaded.is_some(), "num_waiting": x.sched.waiting.len(), "num_running": x.sched.running.len()}))
            .collect();
        let _ = rtx.send(json!({
            "status": if gpu_ok { "ok" } else { "degraded" },
            "num_waiting": e.num_waiting(), "num_running": e.num_running(), "loaded_bytes": e.loaded_bytes(),
            "max_waiting": e.cfg.max_waiting, "device": format!("{dev:?}"), "gpu_ok": gpu_ok, "models": models,
        }));
    }));
    if tx.send(probe).is_err() {
        return (503, json!({"status": "engine stopped"}));
    }
    match rrx.recv_timeout(std::time::Duration::from_secs(10)) {
        Ok(v) if v["gpu_ok"] == true => (200, v),
        Ok(v) => (503, v),
        Err(_) => (503, json!({"status": "engine busy"})),
    }
}

fn handle(body: &str, tx: &Sender<Msg>, toks: &HashMap<String, Tokenizer>) -> Result<Value, (u16, String)> {
    let v: Value = serde_json::from_str(body).map_err(|e| (400, e.to_string()))?;
    let model = v["model"].as_str().ok_or((400, "missing model".to_string()))?.to_string();
    let tok = toks.get(&model).ok_or((404, format!("unknown model {model}")))?;
    let prompt: Vec<u32> = match (&v["prompt_ids"], v["prompt"].as_str()) {
        (Value::Array(a), _) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
        (_, Some(s)) => tok.encode(s, true).map_err(|e| (400, e.to_string()))?.get_ids().to_vec(),
        _ => return Err((400, "missing prompt".into())),
    };
    let (rtx, rrx) = channel();
    let abort = AbortOnDrop(Arc::new(AtomicBool::new(false)));
    tx.send(Msg::Job(Job { model: model.clone(), prompt, params: params_from(&v), reply: rtx, abort: abort.0.clone() })).map_err(|_| (503, "engine stopped".to_string()))?;
    let f = rrx.recv().map_err(|_| (500, "engine dropped request".to_string()))??;
    if let Some(e) = f.error {
        return Err((400, e));
    }
    let text = tok.decode(&f.output, true).unwrap_or_default();
    Ok(json!({
        "id": f.id, "model": model, "text": text, "token_ids": f.output,
        "usage": {"prompt_tokens": f.prompt_len, "completion_tokens": f.output.len(), "cached_tokens": f.cached_tokens},
    }))
}

pub struct Server {
    http: tiny_http::Server,
    tx: Sender<Msg>,
    toks: Arc<HashMap<String, Tokenizer>>,
    models: Arc<Value>,
}

pub fn bind(engine: Engine, addr: &str) -> Result<Server> {
    let mut toks = HashMap::new();
    for e in &engine.entries {
        let t = Tokenizer::from_file(e.path.join("tokenizer.json")).map_err(|x| anyhow::anyhow!("{}: {x}", e.name))?;
        toks.insert(e.name.clone(), t);
    }
    let models: Vec<Value> = engine
        .entries
        .iter()
        .map(|e| {
            let max_len = crate::models::peek_spec(&e.path, &e.overrides).map(|s| s.max_pos).ok();
            json!({"id": e.name, "object": "model", "owned_by": "lazy-vllm", "max_model_len": max_len})
        })
        .collect();
    let models = Arc::new(json!({"object": "list", "data": models}));
    let http = tiny_http::Server::http(addr).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (tx, rx) = channel::<Msg>();
    std::thread::spawn(move || engine_loop(engine, rx));
    Ok(Server { http, tx, toks: Arc::new(toks), models })
}

fn reply(req: tiny_http::Request, code: u16, out: Value) {
    let resp = tiny_http::Response::from_string(out.to_string())
        .with_status_code(code)
        .with_header("Content-Type: application/json".parse::<tiny_http::Header>().unwrap());
    let _ = req.respond(resp);
}

impl Server {
    pub fn addr(&self) -> std::net::SocketAddr {
        self.http.server_addr().to_ip().expect("tcp listener")
    }

    pub fn run(self) {
        for mut req in self.http.incoming_requests() {
            let (tx, toks, models) = (self.tx.clone(), self.toks.clone(), self.models.clone());
            std::thread::spawn(move || {
                let mut body = String::new();
                let _ = std::io::Read::read_to_string(req.as_reader(), &mut body);
                let (code, out) = match (req.method(), req.url()) {
                    (tiny_http::Method::Post, "/v1/completions") => match handle(&body, &tx, &toks) {
                        Ok(v) => (200, v),
                        Err((c, m)) => (c, json!({"error": m})),
                    },
                    (tiny_http::Method::Get, "/v1/models") => (200, (*models).clone()),
                    (tiny_http::Method::Get, "/health") => health(&tx),
                    _ => (404, json!({"error": "not found"})),
                };
                reply(req, code, out);
            });
        }
    }
}

pub fn serve(engine: Engine, addr: &str) -> Result<()> {
    let s = bind(engine, addr)?;
    eprintln!("listening on http://{}", s.addr());
    s.run();
    Ok(())
}
