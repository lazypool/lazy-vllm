//! Minimal HTTP front end: /v1/completions and /v1/chat/completions, optionally
//! SSE-streamed. Handler threads forward jobs to one engine thread over a channel.
use crate::chat::{self, ChatTemplate};
use crate::engine::{Engine, QueueFull};
use crate::sampler::{SamplingParams, TokenLogprob};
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
    Started(u64),
    Token(u32, Option<TokenLogprob>),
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
        max_new_tokens: v["max_tokens"].as_u64().or(v["max_completion_tokens"].as_u64()).map_or(d.max_new_tokens, |x| x as usize),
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
        logprobs: None,
    }
}

fn logprobs_from(v: &Value, chat: bool) -> Result<Option<usize>, (u16, String)> {
    if chat {
        let enabled = match &v["logprobs"] {
            Value::Null => false,
            Value::Bool(b) => *b,
            _ => return Err((400, "logprobs must be a boolean for chat completions".into())),
        };
        let top = match &v["top_logprobs"] {
            Value::Null => 0,
            Value::Number(n) => n.as_u64().filter(|&n| n <= 20).ok_or((400, "top_logprobs must be an integer between 0 and 20".to_string()))? as usize,
            _ => return Err((400, "top_logprobs must be an integer between 0 and 20".into())),
        };
        if top > 0 && !enabled {
            return Err((400, "logprobs must be true when top_logprobs is set".into()));
        }
        Ok(enabled.then_some(top))
    } else {
        match &v["logprobs"] {
            Value::Null => Ok(None),
            Value::Bool(b) => Ok(b.then_some(0)),
            Value::Number(n) => {
                let n = n.as_u64().filter(|&n| n <= 20).ok_or((400, "logprobs must be an integer between 0 and 20".to_string()))? as usize;
                Ok(Some(n))
            }
            _ => Err((400, "logprobs must be a boolean or an integer between 0 and 20".into())),
        }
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
                    let _ = j.reply.send(Ev::Started(id));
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
                        StepEvent::Token { id, token, logprob } => {
                            if let Some((w, _)) = waiters.get(&id)
                                && w.send(Ev::Token(token, logprob)).is_err()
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
    max_len: Option<usize>,
}

struct Prepared {
    model: String,
    prompt: Vec<u32>,
    params: SamplingParams,
    stream: bool,
    usage: bool,
    chat: bool,
    created: u64,
}

fn prepare(body: &str, models: &HashMap<String, Model>, chat: bool) -> Result<Prepared, (u16, String)> {
    let v: Value = serde_json::from_str(body).map_err(|e| (400, e.to_string()))?;
    let model = v["model"].as_str().ok_or((400, "missing model".to_string()))?.to_string();
    let m = models.get(&model).ok_or((404, format!("unknown model {model}")))?;
    if v["n"].as_u64().is_some_and(|n| n != 1) {
        return Err((400, "only n = 1 is supported".into()));
    }
    let prompt: Vec<u32> = if chat {
        let msgs = chat::messages(&v["messages"]).map_err(|e| (400, e.to_string()))?;
        let text = m.chat.render(&msgs).map_err(|e| (400, e.to_string()))?;
        m.tok.encode(text, false).map_err(|e| (400, e.to_string()))?.get_ids().to_vec()
    } else {
        match (&v["prompt_ids"], &v["prompt"]) {
            (Value::Array(a), _) | (_, Value::Array(a)) => {
                a.iter().map(|x| x.as_u64().map(|x| x as u32)).collect::<Option<_>>().ok_or((400, "prompt must be a string or a list of token ids".to_string()))?
            }
            (_, Value::String(s)) => m.tok.encode(s.as_str(), true).map_err(|e| (400, e.to_string()))?.get_ids().to_vec(),
            _ => return Err((400, "missing prompt".into())),
        }
    };
    let created = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_secs());
    let mut params = params_from(&v);
    params.logprobs = logprobs_from(&v, chat)?;
    Ok(Prepared {
        model,
        prompt,
        params,
        stream: v["stream"].as_bool().unwrap_or(false),
        usage: v["stream_options"]["include_usage"].as_bool().unwrap_or(false),
        chat,
        created,
    })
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
            Ok(Ev::Started(_) | Ev::Token(..)) => {}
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
    json!({
        "prompt_tokens": f.prompt_len, "completion_tokens": f.output.len(), "total_tokens": f.prompt_len + f.output.len(),
        "prompt_tokens_details": {"cached_tokens": f.cached_tokens},
    })
}

fn envelope(p: &Prepared, id: u64, stream: bool) -> Value {
    let (prefix, object) = match (p.chat, stream) {
        (true, true) => ("chatcmpl", "chat.completion.chunk"),
        (true, false) => ("chatcmpl", "chat.completion"),
        (false, _) => ("cmpl", "text_completion"),
    };
    json!({"id": format!("{prefix}-{id}"), "object": object, "created": p.created, "model": p.model})
}

fn error(code: u16, message: &str) -> Value {
    let kind = match code {
        400 => "BadRequestError",
        404 => "NotFoundError",
        503 => "ServiceUnavailableError",
        _ => "InternalServerError",
    };
    json!({"error": {"message": message, "type": kind, "param": null, "code": code}})
}

fn token_string(tok: &Tokenizer, id: u32) -> String {
    tok.decode(&[id], true).unwrap_or_default()
}

fn top_map(tok: &Tokenizer, lp: &TokenLogprob) -> Value {
    let mut m = serde_json::Map::new();
    for &(t, l) in &lp.top {
        m.entry(token_string(tok, t)).or_insert(json!(l));
    }
    Value::Object(m)
}

fn completion_token_logprob(tok: &Tokenizer, lp: &TokenLogprob, text: &str, offset: usize) -> Value {
    json!({"tokens": [text], "token_logprobs": [lp.logprob], "top_logprobs": [top_map(tok, lp)], "text_offset": [offset]})
}

fn chat_token_logprob(tok: &Tokenizer, lp: &TokenLogprob, text: &str) -> Value {
    let top: Vec<Value> = lp.top.iter().map(|&(t, l)| {
        let s = token_string(tok, t);
        json!({"token": s, "logprob": l, "bytes": s.as_bytes()})
    }).collect();
    json!({"content": [{"token": text, "logprob": lp.logprob, "bytes": text.as_bytes(), "top_logprobs": top}]})
}

fn token_texts(tok: &Tokenizer, ids: &[u32]) -> Vec<String> {
    let mut d = Detok::new();
    ids.iter().map(|&id| d.push(tok, id)).collect()
}

fn complete(p: &Prepared, tx: &Sender<Msg>, tok: &Tokenizer) -> Result<Value, (u16, String)> {
    let (rrx, _abort) = submit(p, tx)?;
    let f = wait(&rrx)?;
    let mut text = tok.decode(&f.output, true).unwrap_or_default();
    text.truncate(stop_cut(&f, &text));
    let (reason, stop_reason) = finish(&f);
    let mut choice = json!({"index": 0, "logprobs": null, "finish_reason": reason, "stop_reason": stop_reason, "token_ids": f.output.clone()});
    if let Some(_n) = p.params.logprobs {
        let texts = token_texts(tok, &f.output);
        if p.chat {
            let content: Vec<Value> = f.logprobs.iter().zip(&texts).map(|(lp, t)| {
                chat_token_logprob(tok, lp, t)["content"][0].clone()
            }).collect();
            choice["logprobs"] = json!({"content": content});
        } else {
            let mut offset = 0usize;
            let offsets: Vec<usize> = texts.iter().map(|t| {
                let at = offset;
                offset += t.len();
                at
            }).collect();
            choice["logprobs"] = json!({
                "tokens": texts,
                "token_logprobs": f.logprobs.iter().map(|x| x.logprob).collect::<Vec<_>>(),
                "top_logprobs": f.logprobs.iter().map(|x| top_map(tok, x)).collect::<Vec<_>>(),
                "text_offset": offsets,
            });
        }
    }
    if p.chat {
        choice["message"] = json!({"role": "assistant", "content": text});
    } else {
        choice["text"] = json!(text);
    }
    let mut v = envelope(p, f.id, false);
    v["choices"] = json!([choice]);
    v["usage"] = usage(&f);
    Ok(v)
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

fn chunk(p: &Prepared, id: u64, delta: &str, token: Option<u32>, logprobs: Option<Value>, finish: Option<&str>, first: bool) -> Value {
    let mut choice = json!({"index": 0, "logprobs": logprobs.unwrap_or(Value::Null), "finish_reason": finish, "token_ids": token.map_or(vec![], |t| vec![t])});
    if !p.chat {
        choice["text"] = json!(delta);
    } else if first {
        choice["delta"] = json!({"role": "assistant", "content": delta});
    } else {
        choice["delta"] = json!({"content": delta});
    }
    let mut v = envelope(p, id, true);
    v["choices"] = json!([choice]);
    v
}

fn write_chunk(w: &mut dyn Write, data: &str) -> std::io::Result<()> {
    write!(w, "{:x}\r\n{data}\r\n", data.len())?;
    w.flush()
}

fn stream(req: tiny_http::Request, p: &Prepared, tx: &Sender<Msg>, tok: &Tokenizer) {
    let (rrx, abort) = match submit(p, tx) {
        Ok(x) => x,
        Err((c, m)) => return reply(req, c, error(c, &m)),
    };
    let mut w = req.into_writer();
    let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n";
    let mut ok = w.write_all(head.as_bytes()).and_then(|_| w.flush()).is_ok();
    let mut detok = Detok::new();
    let hold = p.params.stop_strings.iter().map(String::len).max().unwrap_or(0);
    let (mut full, mut sent, mut id, mut first) = (String::new(), 0, 0, true);
    let mut offset = 0usize;
    while ok {
        let frame = match rrx.recv() {
            Ok(Ev::Started(x)) => {
                id = x;
                continue;
            }
            Ok(Ev::Token(t, lp)) => {
                let tok_text = detok.push(tok, t);
                full += &tok_text;
                let mut upto = full.len().saturating_sub(hold).max(sent);
                while !full.is_char_boundary(upto) {
                    upto -= 1;
                }
                let delta = full[sent..upto].to_string();
                sent = upto;
                let lpv = match lp {
                    Some(lp) if p.params.logprobs.is_some() => {
                        if p.chat {
                            Some(chat_token_logprob(tok, &lp, &tok_text))
                        } else {
                            let at = offset;
                            offset += tok_text.len();
                            Some(completion_token_logprob(tok, &lp, &tok_text, at))
                        }
                    }
                    _ => None,
                };
                let c = chunk(p, id, &delta, Some(t), lpv, None, first);
                first = false;
                c
            }
            Ok(Ev::Done(Ok(f))) if f.error.is_none() => {
                let cut = stop_cut(&f, &full).max(sent);
                let (reason, stop_reason) = finish(&f);
                let mut c = chunk(p, f.id, &full[sent..cut], None, None, Some(reason), first);
                c["choices"][0]["stop_reason"] = stop_reason;
                let mut frames = vec![c];
                if p.usage {
                    let mut u = envelope(p, f.id, true);
                    u["choices"] = json!([]);
                    u["usage"] = usage(&f);
                    frames.push(u);
                }
                let _ = frames
                    .iter()
                    .try_for_each(|c| write_chunk(&mut *w, &format!("data: {c}\n\n")))
                    .and_then(|_| write_chunk(&mut *w, "data: [DONE]\n\n"))
                    .and_then(|_| write_chunk(&mut *w, ""));
                return;
            }
            Ok(Ev::Done(Ok(f))) => error(400, f.error.as_deref().unwrap_or_default()),
            Ok(Ev::Done(Err((c, e)))) => error(c, &e),
            Err(_) => error(500, "engine dropped request"),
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
        Err((c, m)) => return reply(req, c, error(c, &m)),
    };
    let tok = &models[&p.model].tok;
    if p.stream {
        return stream(req, &p, tx, tok);
    }
    match complete(&p, tx, tok) {
        Ok(v) => reply(req, 200, v),
        Err((c, m)) => reply(req, c, error(c, &m)),
    }
}

pub struct Server {
    http: tiny_http::Server,
    tx: Sender<Msg>,
    models: Arc<HashMap<String, Model>>,
    model_list: Arc<Value>,
    model_map: Arc<HashMap<String, Value>>,
}

pub fn bind(engine: Engine, addr: &str) -> Result<Server> {
    let mut models = HashMap::new();
    let mut model_list = Vec::new();
    let mut model_map = HashMap::new();
    for e in &engine.entries {
        let tok = Tokenizer::from_file(e.path.join("tokenizer.json")).map_err(|x| anyhow::anyhow!("{}: {x}", e.name))?;
        let max_len = crate::models::peek_spec(&e.path, &e.overrides).map(|s| s.max_pos).ok();
        models.insert(e.name.clone(), Model { tok, chat: ChatTemplate::load(&e.path), max_len });
        let obj = json!({"id": e.name, "object": "model", "owned_by": "lazy-vllm", "max_model_len": max_len});
        model_list.push(obj.clone());
        model_map.insert(e.name.clone(), obj);
    }
    let model_list = Arc::new(json!({"object": "list", "data": model_list}));
    let http = tiny_http::Server::http(addr).map_err(|e| anyhow::anyhow!("{e}"))?;
    let (tx, rx) = channel::<Msg>();
    std::thread::spawn(move || engine_loop(engine, rx));
    Ok(Server { http, tx, models: Arc::new(models), model_list, model_map: Arc::new(model_map) })
}

fn metrics(req: tiny_http::Request, tx: &Sender<Msg>, prom: bool) {
    let Some(snap) = query(tx, crate::metrics::snapshot) else {
        return reply(req, 503, error(503, "engine stopped"));
    };
    if !prom {
        return reply(req, 200, crate::metrics::stats_json(&snap));
    }
    let resp = tiny_http::Response::from_string(crate::metrics::prometheus(&snap))
        .with_header("Content-Type: text/plain; version=0.0.4; charset=utf-8".parse::<tiny_http::Header>().unwrap());
    let _ = req.respond(resp);
}

fn tokenize(body: &str, models: &HashMap<String, Model>) -> (u16, Value) {
    let v: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(e) => return (400, error(400, &e.to_string())),
    };
    let Some(model) = v["model"].as_str() else { return (400, error(400, "missing model")) };
    let Some(m) = models.get(model) else { return (404, error(404, &format!("unknown model {model}"))) };
    let (text, add_special) = if !v["messages"].is_null() {
        let msgs = match chat::messages(&v["messages"]) {
            Ok(m) => m,
            Err(e) => return (400, error(400, &e.to_string())),
        };
        match m.chat.render(&msgs) {
            Ok(t) => (t, false),
            Err(e) => return (400, error(400, &e.to_string())),
        }
    } else {
        match v["prompt"].as_str() {
            Some(s) => (s.to_string(), v["add_special_tokens"].as_bool().unwrap_or(true)),
            None => return (400, error(400, "missing prompt")),
        }
    };
    match m.tok.encode(text, add_special) {
        Ok(enc) => {
            let ids = enc.get_ids();
            (200, json!({"model": model, "tokens": ids, "count": ids.len(), "max_model_len": m.max_len}))
        }
        Err(e) => (400, error(400, &e.to_string())),
    }
}

fn detokenize(body: &str, models: &HashMap<String, Model>) -> (u16, Value) {
    let v: Value = match serde_json::from_str(body) {
        Ok(v) => v,
        Err(e) => return (400, error(400, &e.to_string())),
    };
    let Some(model) = v["model"].as_str() else { return (400, error(400, "missing model")) };
    let Some(m) = models.get(model) else { return (404, error(404, &format!("unknown model {model}"))) };
    let Some(arr) = v["tokens"].as_array() else { return (400, error(400, "missing tokens")) };
    let mut ids = Vec::with_capacity(arr.len());
    for x in arr {
        match x.as_u64().and_then(|n| u32::try_from(n).ok()) {
            Some(n) => ids.push(n),
            None => return (400, error(400, "tokens must be non-negative 32-bit integers")),
        }
    }
    let skip = v["skip_special_tokens"].as_bool().unwrap_or(true);
    match m.tok.decode(&ids, skip) {
        Ok(text) => (200, json!({"model": model, "prompt": text})),
        Err(e) => (400, error(400, &e.to_string())),
    }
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
            let (tx, models, model_list, model_map) = (self.tx.clone(), self.models.clone(), self.model_list.clone(), self.model_map.clone());
            std::thread::spawn(move || {
                let mut body = String::new();
                let _ = std::io::Read::read_to_string(req.as_reader(), &mut body);
                let path = req.url().split('?').next().unwrap_or("").to_string();
                let (code, out) = match (req.method(), path.as_str()) {
                    (tiny_http::Method::Post, "/v1/completions") => return completions(req, &body, &tx, &models, false),
                    (tiny_http::Method::Post, "/v1/chat/completions") => return completions(req, &body, &tx, &models, true),
                    (tiny_http::Method::Post, "/tokenize") => tokenize(&body, &models),
                    (tiny_http::Method::Post, "/detokenize") => detokenize(&body, &models),
                    (tiny_http::Method::Get, "/v1/models") => (200, (*model_list).clone()),
                    (tiny_http::Method::Get, "/health") => health(&tx),
                    (tiny_http::Method::Get, "/metrics") => return metrics(req, &tx, true),
                    (tiny_http::Method::Get, "/stats") => return metrics(req, &tx, false),
                    (tiny_http::Method::Get, p) if p.starts_with("/v1/models/") => {
                        let id = &p["/v1/models/".len()..];
                        match model_map.get(id) {
                            Some(m) => (200, m.clone()),
                            None => (404, error(404, &format!("unknown model {id}"))),
                        }
                    }
                    _ => (404, error(404, "not found")),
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
