mod common;
use candle_core::DType;
use common::*;
use lazy_vllm::chat::{ChatTemplate, Message};
use lazy_vllm::scheduler::StepEvent;
use serde_json::Value;
use std::io::{BufRead, BufReader};

const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

#[test]
fn step_events_deliver_every_token_in_order() {
    let dir = tiny::llama("events", None);
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let a = e.add("t", tiny::ids("the cat sat on the mat"), greedy(6)).unwrap();
    let b = e.add("t", tiny::ids("hello world"), greedy(4)).unwrap();
    let mut toks: std::collections::BTreeMap<u64, Vec<u32>> = Default::default();
    let mut fin = std::collections::BTreeMap::new();
    let mut steps_with_tokens = 0;
    while e.has_work() {
        let evs = e.step_events().unwrap();
        steps_with_tokens += evs.iter().any(|x| matches!(x, StepEvent::Token { .. })) as usize;
        for ev in evs {
            match ev {
                StepEvent::Token { id, token } => {
                    assert!(!fin.contains_key(&id), "token after finish");
                    toks.entry(id).or_default().push(token);
                }
                StepEvent::Finished(f) => {
                    fin.insert(f.id, f);
                }
            }
        }
    }
    assert!(steps_with_tokens >= 6);
    assert_eq!(toks[&a], fin[&a].output);
    assert_eq!(toks[&b], fin[&b].output);
    assert_eq!(toks[&a].len(), 6);
}

fn read_chunk(r: &mut impl BufRead) -> Option<String> {
    let mut line = String::new();
    r.read_line(&mut line).unwrap();
    let n = usize::from_str_radix(line.trim(), 16).unwrap();
    let mut buf = vec![0; n + 2];
    r.read_exact(&mut buf).unwrap();
    (n > 0).then(|| String::from_utf8(buf[..n].to_vec()).unwrap())
}

fn sse(addr: std::net::SocketAddr, path: &str, body: &str) -> (Vec<Value>, bool) {
    let mut r = BufReader::new(http::send(addr, "POST", path, body));
    let mut head = String::new();
    loop {
        let mut l = String::new();
        r.read_line(&mut l).unwrap();
        if l == "\r\n" {
            break;
        }
        head += &l;
    }
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    assert!(head.to_lowercase().contains("text/event-stream"), "{head}");
    let mut frames = vec![];
    let mut done = false;
    while let Some(c) = read_chunk(&mut r) {
        let data: Vec<&str> = c.split("\n\n").filter(|x| !x.is_empty()).collect();
        for d in &data {
            let d = d.strip_prefix("data: ").unwrap();
            if d == "[DONE]" {
                done = true;
            } else {
                frames.push(serde_json::from_str(d).unwrap());
            }
        }
        if frames.last().is_some_and(|f: &Value| f["choices"][0]["finish_reason"].is_null()) {
            assert_eq!(data.len(), 1, "a token frame must be its own chunk: {c:?}");
        }
    }
    (frames, done)
}

#[test]
fn completions_stream_tokens_incrementally() {
    let dir = tiny::llama("sse", None);
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let req = r#"{"model":"t","prompt":"the cat sat on the mat","max_tokens":8,"ignore_eos":true}"#;
    let (code, whole) = http::json(addr, "POST", "/v1/completions", req);
    assert_eq!(code, 200, "{whole}");
    let want: Vec<u32> = whole["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    let (frames, done) = sse(addr, "/v1/completions", &req.replace("\"ignore_eos\"", "\"stream\":true,\"ignore_eos\""));
    assert!(done, "missing [DONE]");
    let (last, toks) = frames.split_last().unwrap();
    assert_eq!(toks.len(), 8, "one frame per token");
    let mut got = vec![];
    let mut text = String::new();
    for f in toks {
        let ids = f["choices"][0]["token_ids"].as_array().unwrap();
        assert_eq!(ids.len(), 1);
        got.push(ids[0].as_u64().unwrap() as u32);
        text += f["choices"][0]["text"].as_str().unwrap();
    }
    assert_eq!(got, want, "streamed tokens differ from the non-stream result");
    assert_eq!(text, whole["text"].as_str().unwrap());
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(last["usage"]["completion_tokens"], 8);
}

#[test]
fn chat_template_renders_and_serves() {
    let t = ChatTemplate::from_parts(Some(CHATML), None, None);
    let msgs = vec![Message { role: "system".into(), content: "she is a cat".into() }, Message { role: "user".into(), content: "hello".into() }];
    assert_eq!(t.render(&msgs).unwrap(), "<|im_start|>system\nshe is a cat<|im_end|>\n<|im_start|>user\nhello<|im_end|>\n<|im_start|>assistant\n");
    let l3 = ChatTemplate::from_parts(Some("{{ '<|start_header_id|>' }}"), Some("<|begin_of_text|>".into()), None);
    assert_eq!(
        l3.render(&msgs).unwrap(),
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nshe is a cat<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nhello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    );
    let g = ChatTemplate::from_parts(Some("<start_of_turn>"), Some("<bos>".into()), None);
    assert_eq!(g.render(&msgs).unwrap(), "<bos><start_of_turn>user\nshe is a cat\n\nhello<end_of_turn>\n<start_of_turn>model\n");
    assert!(ChatTemplate::from_parts(Some("{{ odd }}"), None, None).render(&msgs).is_err());
    assert!(ChatTemplate::from_parts(None, None, None).render(&msgs).is_err());
    assert_eq!(ChatTemplate::from_parts(None, Some("<s>".into()), Some("</s>".into())).render(&msgs).unwrap(), "<s>system: she is a cat</s>user: hello</s>assistant:");

    let dir = tiny::llama("chat", Some(CHATML));
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let body = r#"{"model":"t","messages":[{"role":"system","content":"she is a cat"},{"role":"user","content":"hello"}],"max_tokens":5,"ignore_eos":true}"#;
    let (code, v) = http::json(addr, "POST", "/v1/chat/completions", body);
    assert_eq!(code, 200, "{v}");
    let prompt = tiny::ids("<|im_start|> system she is a cat <|im_end|> <|im_start|> user hello <|im_end|> <|im_start|> assistant");
    assert_eq!(v["usage"]["prompt_tokens"], prompt.len());
    assert_eq!(v["choices"][0]["message"]["role"], "assistant");
    assert_eq!(v["usage"]["completion_tokens"], 5);
    let mut e2 = engine(DType::F32, |_| {});
    e2.register("t", &dir).unwrap();
    let id = e2.add("t", prompt, greedy(5)).unwrap();
    let done = by_id(e2.run_until_idle().unwrap());
    assert_eq!(v["token_ids"], serde_json::json!(done[&id].output));
    let (frames, done) = sse(addr, "/v1/chat/completions", &body.replace("\"ignore_eos\"", "\"stream\":true,\"ignore_eos\""));
    assert!(done);
    assert_eq!(frames.len(), 6);
    assert_eq!(frames[0]["object"], "chat.completion.chunk");
    let (code, v) = http::json(addr, "POST", "/v1/chat/completions", r#"{"model":"t","messages":[{"role":"tool","content":"x"}]}"#);
    assert_eq!(code, 400, "{v}");
}

#[test]
fn stream_cuts_stop_string_like_non_stream() {
    let dir = tiny::llama("sse-stop", None);
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let id = e.add("t", tiny::ids("the cat sat on the mat"), greedy(16)).unwrap();
    let out = by_id(e.run_until_idle().unwrap())[&id].output.clone();
    let word = tiny::WORDS[out[out.len() / 2] as usize];
    let addr = http::start(e);
    let req = format!(r#"{{"model":"t","prompt":"the cat sat on the mat","max_tokens":16,"ignore_eos":true,"stop":["{word}"]}}"#);
    let (code, whole) = http::json(addr, "POST", "/v1/completions", &req);
    assert_eq!(code, 200, "{whole}");
    assert_eq!(whole["finish_reason"], "stop");
    assert_eq!(whole["stop_reason"], word);
    let (frames, done) = sse(addr, "/v1/completions", &req.replace("\"ignore_eos\"", "\"stream\":true,\"ignore_eos\""));
    assert!(done);
    let text: String = frames.iter().map(|f| f["choices"][0]["text"].as_str().unwrap()).collect();
    assert_eq!(text, whole["text"].as_str().unwrap());
    assert!(!text.contains(word));
    let last = frames.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "stop");
    assert_eq!(last["choices"][0]["stop_reason"], word);
    assert_eq!(frames.len() - 1, whole["token_ids"].as_array().unwrap().len());
}
