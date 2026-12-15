//! Minimal HTTP front end: POST /v1/completions with a `model` field.
//! HTTP handler threads forward jobs to a single engine thread over a channel.
use crate::engine::Engine;
use crate::sampler::SamplingParams;
use crate::scheduler::Finished;
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;
use std::sync::mpsc::{Receiver, Sender, channel};
use tokenizers::Tokenizer;

pub struct Job {
    model: String,
    prompt: Vec<u32>,
    params: SamplingParams,
    reply: Sender<Result<Finished, String>>,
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
    let mut waiters: HashMap<u64, Sender<Result<Finished, String>>> = HashMap::new();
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
                    waiters.insert(id, j.reply);
                }
                Err(e) => {
                    let _ = j.reply.send(Err(e.to_string()));
                }
            }
        }
        match engine.step() {
            Ok(done) => {
                for f in done {
                    if let Some(w) = waiters.remove(&f.id) {
                        let _ = w.send(Ok(f));
                    }
                }
            }
            Err(e) => {
                eprintln!("engine step failed: {e:#}");
                for (_, w) in waiters.drain() {
                    let _ = w.send(Err(format!("engine error: {e}")));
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
    tx.send(Msg::Job(Job { model: model.clone(), prompt, params: params_from(&v), reply: rtx })).map_err(|_| (503, "engine stopped".to_string()))?;
    let f = rrx.recv().map_err(|_| (500, "engine dropped request".to_string()))?.map_err(|e| (400, e))?;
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
}

pub fn bind(engine: Engine, addr: &str) -> Result<Server> {
    let mut toks = HashMap::new();
    for e in &engine.entries {
        let t = Tokenizer::from_file(e.path.join("tokenizer.json")).map_err(|x| anyhow::anyhow!("{}: {x}", e.name))?;
        toks.insert(e.name.clone(), t);
    }
    let http = tiny_http::Server::http(addr).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (tx, rx) = channel::<Msg>();
    std::thread::spawn(move || engine_loop(engine, rx));
    Ok(Server { http, tx, toks: Arc::new(toks) })
}

fn metrics(req: tiny_http::Request, tx: &Sender<Msg>, prom: bool) {
    let Some(snap) = query(tx, crate::metrics::snapshot) else {
        return reply(req, 503, json!({"error": "engine stopped"}));
    };
    if !prom {
        return reply(req, 200, crate::metrics::stats_json(&snap));
    }
    let resp = tiny_http::Response::from_string(crate::metrics::prometheus(&snap))
        .with_header("Content-Type: text/plain; version=0.0.4; charset=utf-8".parse::<tiny_http::Header>().unwrap());
    let _ = req.respond(resp);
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
            let (tx, toks) = (self.tx.clone(), self.toks.clone());
            std::thread::spawn(move || {
                let mut body = String::new();
                let _ = std::io::Read::read_to_string(req.as_reader(), &mut body);
                let (code, out) = match (req.method(), req.url()) {
                    (tiny_http::Method::Post, "/v1/completions") => match handle(&body, &tx, &toks) {
                        Ok(v) => (200, v),
                        Err((c, m)) => (c, json!({"error": m})),
                    },
                    (tiny_http::Method::Get, "/metrics") => return metrics(req, &tx, true),
                    (tiny_http::Method::Get, "/stats") => return metrics(req, &tx, false),
                    (tiny_http::Method::Get, "/v1/models") => (200, json!({"data": toks.keys().collect::<Vec<_>>()})),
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
