//! Minimal HTTP front end: /v1/completions and /v1/chat/completions, optionally
//! SSE-streamed. Handler threads forward jobs to one engine thread over a channel.
use crate::chat::{self, ChatTemplate};
use crate::engine::{Engine, QueueFull};
use crate::sampler::SamplingParams;
use crate::scheduler::{FinishReason, Finished, StepEvent};
use anyhow::Result;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::io::Write;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender, channel};
use tokenizers::Tokenizer;

pub enum Ev {
    Token(u32),
    Done(Result<Finished, (u16, String)>),
}

pub struct Job {
    model: String,
    prompt: Vec<u32>,
    params: SamplingParams,
    reply: Sender<Ev>,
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
        repeat_penalty: v["repetition_penalty"].as_f64().or(v["repeat_penalty"].as_f64()).map_or(d.repeat_penalty, |x| x as f32),
        frequency_penalty: v["frequency_penalty"].as_f64().map_or(d.frequency_penalty, |x| x as f32),
        presence_penalty: v["presence_penalty"].as_f64().map_or(d.presence_penalty, |x| x as f32),
        min_p: v["min_p"].as_f64().map_or(d.min_p, |x| x as f32),
        logit_bias: v["logit_bias"]
            .as_object()
            .map(|o| o.iter().filter_map(|(k, b)| Some((k.parse().ok()?, b.as_f64()? as f32))).collect())
            .unwrap_or_default(),
        stop_strings: match &v["stop"] {
            Value::String(x) => vec![x.clone()],
            Value::Array(a) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
            _ => d.stop_strings,
        },
    }
}

pub enum Msg {
    Job(Job),
    Query(Box<dyn FnOnce(&Engine) + Send>),
}

/// Engine loop: block for work when idle, otherwise drain new jobs and step.
fn engine_loop(mut engine: Engine, rx: Receiver<Msg>) {
    let mut waiters: HashMap<u64, (Sender<Ev>, Arc<AtomicBool>)> = HashMap::new();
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
                    let _ = j.reply.send(Ev::Done(Err((code, e.to_string()))));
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
        match engine.step_events() {
            Ok(events) => {
                for ev in events {
                    match ev {
                        StepEvent::Token { id, token } => {
                            if let Some((w, _)) = waiters.get(&id)
                                && w.send(Ev::Token(token)).is_err()
                            {
                                waiters.remove(&id);
                                engine.cancel(id);
                            }
                        }
                        StepEvent::Finished(f) => {
                            if let Some((w, _)) = waiters.remove(&f.id) {
                                let _ = w.send(Ev::Done(Ok(f)));
                            }
                        }
                    }
                }
            }
            Err(e) => {
                eprintln!("engine step failed: {e:#}");
                for (_, (w, _)) in waiters.drain() {
                    let _ = w.send(Ev::Done(Err((500, format!("engine error: {e}")))));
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

struct Model {
    tok: Tokenizer,
    chat: ChatTemplate,
}

struct Prepared {
    model: String,
    prompt: Vec<u32>,
    params: SamplingParams,
    stream: bool,
    chat: bool,
}

fn prepare(body: &str, models: &HashMap<String, Model>, chat: bool) -> Result<Prepared, (u16, String)> {
    let v: Value = serde_json::from_str(body).map_err(|e| (400, e.to_string()))?;
    let model = v["model"].as_str().ok_or((400, "missing model".to_string()))?.to_string();
    let m = models.get(&model).ok_or((404, format!("unknown model {model}")))?;
    let prompt: Vec<u32> = if chat {
        let msgs = chat::messages(&v["messages"]).map_err(|e| (400, e.to_string()))?;
        let text = m.chat.render(&msgs).map_err(|e| (400, e.to_string()))?;
        m.tok.encode(text, false).map_err(|e| (400, e.to_string()))?.get_ids().to_vec()
    } else {
        match (&v["prompt_ids"], v["prompt"].as_str()) {
            (Value::Array(a), _) => a.iter().filter_map(|x| x.as_u64().map(|x| x as u32)).collect(),
            (_, Some(s)) => m.tok.encode(s, true).map_err(|e| (400, e.to_string()))?.get_ids().to_vec(),
            _ => return Err((400, "missing prompt".into())),
        }
    };
    Ok(Prepared { model, prompt, params: params_from(&v), stream: v["stream"].as_bool().unwrap_or(false), chat })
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

fn submit(p: &Prepared, tx: &Sender<Msg>) -> Result<(Receiver<Ev>, AbortOnDrop), (u16, String)> {
    let (rtx, rrx) = channel();
    let abort = AbortOnDrop(Arc::new(AtomicBool::new(false)));
    let job = Job { model: p.model.clone(), prompt: p.prompt.clone(), params: p.params.clone(), reply: rtx, abort: abort.0.clone() };
    tx.send(Msg::Job(job)).map_err(|_| (503, "engine stopped".to_string()))?;
    Ok((rrx, abort))
}

fn wait(rrx: &Receiver<Ev>) -> Result<Finished, (u16, String)> {
    loop {
        match rrx.recv() {
            Ok(Ev::Token(_)) => {}
            Ok(Ev::Done(r)) => {
                let f = r?;
                return match f.error {
                    Some(e) => Err((400, e)),
                    None => Ok(f),
                };
            }
            Err(_) => return Err((500, "engine dropped request".to_string())),
        }
    }
}

fn finish(f: &Finished) -> (&'static str, Value) {
    match &f.finish_reason {
        Some(FinishReason::Eos) => ("stop", json!("eos")),
        Some(FinishReason::Stop(s)) => ("stop", json!(s)),
        Some(FinishReason::Length) => ("length", Value::Null),
        Some(FinishReason::Cancelled) => ("abort", Value::Null),
        None => ("stop", Value::Null),
    }
}

fn stop_cut(f: &Finished, text: &str) -> usize {
    match &f.finish_reason {
        Some(FinishReason::Stop(s)) => text.find(s.as_str()).unwrap_or(text.len()),
        _ => text.len(),
    }
}

fn usage(f: &Finished) -> Value {
    json!({"prompt_tokens": f.prompt_len, "completion_tokens": f.output.len(), "cached_tokens": f.cached_tokens})
}

fn complete(p: &Prepared, tx: &Sender<Msg>, tok: &Tokenizer) -> Result<Value, (u16, String)> {
    let (rrx, _abort) = submit(p, tx)?;
    let f = wait(&rrx)?;
    let mut text = tok.decode(&f.output, true).unwrap_or_default();
    text.truncate(stop_cut(&f, &text));
    let (reason, stop_reason) = finish(&f);
    Ok(if p.chat {
        json!({
            "id": f.id, "object": "chat.completion", "model": p.model, "token_ids": f.output,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason, "stop_reason": stop_reason}],
            "usage": usage(&f),
        })
    } else {
        json!({"id": f.id, "model": p.model, "text": text, "token_ids": f.output, "finish_reason": reason, "stop_reason": stop_reason, "usage": usage(&f)})
    })
}

pub struct Detok {
    ids: Vec<u32>,
    sent: usize,
}

impl Detok {
    pub fn new() -> Self {
        Self { ids: vec![], sent: 0 }
    }
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.ids.push(id);
        let text = tok.decode(&self.ids, true).unwrap_or_default();
        if text.ends_with('\u{FFFD}') || text.len() <= self.sent || !text.is_char_boundary(self.sent) {
            return String::new();
        }
        let d = text[self.sent..].to_string();
        self.sent = text.len();
        d
    }
}

impl Default for Detok {
    fn default() -> Self {
        Self::new()
    }
}

fn chunk(p: &Prepared, id: Option<u64>, delta: &str, token: Option<u32>, finish: Option<&str>) -> Value {
    let choice = if p.chat {
        json!({"index": 0, "delta": {"content": delta}, "token_ids": token.map_or(vec![], |t| vec![t]), "finish_reason": finish})
    } else {
        json!({"index": 0, "text": delta, "token_ids": token.map_or(vec![], |t| vec![t]), "finish_reason": finish})
    };
    json!({"id": id, "object": if p.chat { "chat.completion.chunk" } else { "text_completion" }, "model": p.model, "choices": [choice]})
}

fn write_chunk(w: &mut dyn Write, data: &str) -> std::io::Result<()> {
    write!(w, "{:x}\r\n{data}\r\n", data.len())?;
    w.flush()
}

fn stream(req: tiny_http::Request, p: &Prepared, tx: &Sender<Msg>, tok: &Tokenizer) {
    let (rrx, abort) = match submit(p, tx) {
        Ok(x) => x,
        Err((c, m)) => return reply(req, c, json!({"error": m})),
    };
    let mut w = req.into_writer();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let mut ok = w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_ok();
    let mut detok = Detok::new();
    let hold = p.params.stop_strings.iter().map(String::len).max().unwrap_or(0);
    let (mut full, mut sent) = (String::new(), 0);
    while ok {
        let frame = match rrx.recv() {
            Ok(Ev::Token(t)) => {
                full += &detok.push(tok, t);
                let mut upto = full.len().saturating_sub(hold).max(sent);
                while !full.is_char_boundary(upto) {
                    upto -= 1;
                }
                let delta = full[sent..upto].to_string();
                sent = upto;
                chunk(p, None, &delta, Some(t), None)
            }
            Ok(Ev::Done(Ok(f))) if f.error.is_none() => {
                let cut = stop_cut(&f, &full).max(sent);
                let (reason, stop_reason) = finish(&f);
                let mut c = chunk(p, Some(f.id), &full[sent..cut], None, Some(reason));
                c["choices"][0]["stop_reason"] = stop_reason;
                c["usage"] = usage(&f);
                let end = format!("data: {c}\n\ndata: [DONE]\n\n");
                let _ = write_chunk(&mut *w, &end).and_then(|_| write_chunk(&mut *w, ""));
                return;
            }
            Ok(Ev::Done(Ok(f))) => json!({"error": f.error}),
            Ok(Ev::Done(Err((_, e)))) => json!({"error": e}),
            Err(_) => json!({"error": "engine dropped request"}),
        };
        let done = frame.get("error").is_some();
        ok = write_chunk(&mut *w, &format!("data: {frame}\n\n")).is_ok();
        if done {
            let _ = write_chunk(&mut *w, "data: [DONE]\n\n").and_then(|_| write_chunk(&mut *w, ""));
            return;
        }
    }
    abort.0.store(true, Ordering::Relaxed);
}

fn completions(req: tiny_http::Request, body: &str, tx: &Sender<Msg>, models: &HashMap<String, Model>, chat: bool) {
    let p = match prepare(body, models, chat) {
        Ok(p) => p,
        Err((c, m)) => return reply(req, c, json!({"error": m})),
    };
    let tok = &models[&p.model].tok;
    if p.stream {
        return stream(req, &p, tx, tok);
    }
    match complete(&p, tx, tok) {
        Ok(v) => reply(req, 200, v),
        Err((c, m)) => reply(req, c, json!({"error": m})),
    }
}

pub struct Server {
    http: tiny_http::Server,
    tx: Sender<Msg>,
    models: Arc<HashMap<String, Model>>,
    model_list: Arc<Value>,
}

pub fn bind(engine: Engine, addr: &str) -> Result<Server> {
    let mut models = HashMap::new();
    for e in &engine.entries {
        let tok = Tokenizer::from_file(e.path.join("tokenizer.json")).map_err(|x| anyhow::anyhow!("{}: {x}", e.name))?;
        models.insert(e.name.clone(), Model { tok, chat: ChatTemplate::load(&e.path) });
    }
    let model_list: Vec<Value> = engine
        .entries
        .iter()
        .map(|e| {
            let max_len = crate::models::peek_spec(&e.path, &e.overrides).map(|s| s.max_pos).ok();
            json!({"id": e.name, "object": "model", "owned_by": "lazy-vllm", "max_model_len": max_len})
        })
        .collect();
    let model_list = Arc::new(json!({"object": "list", "data": model_list}));
    let http = tiny_http::Server::http(addr).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (tx, rx) = channel::<Msg>();
    std::thread::spawn(move || engine_loop(engine, rx));
    Ok(Server { http, tx, models: Arc::new(models), model_list })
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
            let (tx, models, model_list) = (self.tx.clone(), self.models.clone(), self.model_list.clone());
            std::thread::spawn(move || {
                let mut body = String::new();
                let _ = std::io::Read::read_to_string(req.as_reader(), &mut body);
                let (code, out) = match (req.method(), req.url()) {
                    (tiny_http::Method::Post, "/v1/completions") => return completions(req, &body, &tx, &models, false),
                    (tiny_http::Method::Post, "/v1/chat/completions") => return completions(req, &body, &tx, &models, true),
                    (tiny_http::Method::Get, "/v1/models") => (200, (*model_list).clone()),
                    (tiny_http::Method::Get, "/health") => health(&tx),
                    (tiny_http::Method::Get, "/metrics") => return metrics(req, &tx, true),
                    (tiny_http::Method::Get, "/stats") => return metrics(req, &tx, false),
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
