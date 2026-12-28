mod common;
use candle_core::DType;
use common::*;
use lazy_vllm::sampler::{SamplingParams, token_logprobs};
use serde_json::Value;
use std::io::{BufRead, BufReader};

const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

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
    loop {
        let mut l = String::new();
        r.read_line(&mut l).unwrap();
        if l == "\r\n" {
            break;
        }
    }
    let mut frames = vec![];
    let mut done = false;
    while let Some(c) = read_chunk(&mut r) {
        for d in c.split("\n\n").filter(|x| !x.is_empty()) {
            let d = d.strip_prefix("data: ").unwrap();
            if d == "[DONE]" {
                done = true;
            } else {
                frames.push(serde_json::from_str(d).unwrap());
            }
        }
    }
    (frames, done)
}

#[test]
fn sampler_logprobs_are_log_softmax() {
    let _g = gpu();
    let p = SamplingParams::greedy(1);
    let lp = token_logprobs(&[0.0, 0.0, 0.0, 0.0], &p, &[], &[], 2, 2);
    assert_eq!(lp.token, 2);
    assert!((lp.logprob + 4.0f32.ln()).abs() < 1e-5, "{}", lp.logprob);
    assert_eq!(lp.top.len(), 2);
    assert_eq!(lp.top[0].0, 0);
    assert!((lp.top[0].1 + 4.0f32.ln()).abs() < 1e-5);
    let mut bias = SamplingParams { temperature: 1.0, ..Default::default() };
    bias.logit_bias.insert(1, 3.0f32.ln());
    let lp = token_logprobs(&[0.0, 0.0], &bias, &[], &[], 1, 1);
    assert!((lp.logprob - 0.75f32.ln()).abs() < 1e-4, "3/4 -> {}", lp.logprob);
}

#[test]
fn completions_logprobs_and_streaming_match() {
    let _g = gpu();
    let dir = tiny::llama("lp", Some(CHATML));
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let body = r#"{"model":"t","prompt":"the cat sat on the mat","max_tokens":4,"ignore_eos":true,"logprobs":2}"#;
    let (code, v) = http::json(addr, "POST", "/v1/completions", body);
    assert_eq!(code, 200, "{v}");
    let c = &v["choices"][0];
    let ids = c["token_ids"].as_array().unwrap();
    assert_eq!(ids.len(), 4);
    let lp = &c["logprobs"];
    assert_eq!(lp["tokens"].as_array().unwrap().len(), 4);
    let vals = lp["token_logprobs"].as_array().unwrap();
    assert_eq!(vals.len(), 4);
    let tops = lp["top_logprobs"].as_array().unwrap();
    assert_eq!(tops.len(), 4);
    for (i, val) in vals.iter().enumerate() {
        let x = val.as_f64().unwrap();
        assert!(x <= 0.0 && x.is_finite(), "{val}");
        let m = tops[i].as_object().unwrap();
        assert_eq!(m.len(), 2, "{m:?}");
        assert!(m.values().all(|v| v.as_f64().unwrap() <= x + 1e-5));
    }
    let offs: Vec<u64> = lp["text_offset"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap()).collect();
    assert_eq!(offs[0], 0);
    assert!(offs.windows(2).all(|w| w[0] <= w[1]));

    let (code, plain) = http::json(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat sat on the mat","max_tokens":4,"ignore_eos":true}"#);
    assert_eq!(code, 200);
    assert_eq!(plain["choices"][0]["logprobs"], Value::Null);
    assert_eq!(plain["choices"][0]["token_ids"], c["token_ids"]);

    let stream_body = body.replace("\"ignore_eos\"", "\"stream\":true,\"ignore_eos\"");
    let (frames, done) = sse(addr, "/v1/completions", &stream_body);
    assert!(done);
    let (last, toks) = frames.split_last().unwrap();
    assert_eq!(toks.len(), 4);
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    let mut stream_ids = vec![];
    let mut stream_lp = vec![];
    for f in toks {
        stream_ids.push(f["choices"][0]["token_ids"][0].as_u64().unwrap() as u32);
        let l = &f["choices"][0]["logprobs"];
        assert_eq!(l["tokens"].as_array().unwrap().len(), 1);
        assert_eq!(l["top_logprobs"].as_array().unwrap()[0].as_object().unwrap().len(), 2);
        stream_lp.push(l["token_logprobs"][0].as_f64().unwrap());
    }
    let want_ids: Vec<u32> = ids.iter().map(|x| x.as_u64().unwrap() as u32).collect();
    assert_eq!(stream_ids, want_ids);
    for (a, b) in stream_lp.iter().zip(vals.iter()) {
        assert!((a - b.as_f64().unwrap()).abs() < 1e-6);
    }
}

#[test]
fn chat_logprobs_shape_and_validation() {
    let _g = gpu();
    let dir = tiny::llama("lp-chat", Some(CHATML));
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let body = r#"{"model":"t","messages":[{"role":"user","content":"hello"}],"max_tokens":3,"ignore_eos":true,"logprobs":true,"top_logprobs":2}"#;
    let (code, v) = http::json(addr, "POST", "/v1/chat/completions", body);
    assert_eq!(code, 200, "{v}");
    let content = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content.len(), 3);
    for e in content {
        assert!(e["token"].is_string());
        assert!(e["logprob"].as_f64().unwrap() <= 0.0);
        assert!(e["bytes"].is_array());
        assert_eq!(e["top_logprobs"].as_array().unwrap().len(), 2);
        for t in e["top_logprobs"].as_array().unwrap() {
            assert!(t["token"].is_string() && t["logprob"].as_f64().unwrap() <= 0.0 && t["bytes"].is_array());
        }
    }
    let (frames, done) = sse(addr, "/v1/chat/completions", &body.replace("\"ignore_eos\"", "\"stream\":true,\"ignore_eos\""));
    assert!(done);
    let (last, toks) = frames.split_last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length");
    assert_eq!(toks.len(), 3);
    for (f, e) in toks.iter().zip(content) {
        let got = &f["choices"][0]["logprobs"]["content"];
        assert_eq!(got.as_array().unwrap().len(), 1);
        assert!((got[0]["logprob"].as_f64().unwrap() - e["logprob"].as_f64().unwrap()).abs() < 1e-6);
    }
    for (body, code) in [
        (r#"{"model":"t","prompt":"the cat","logprobs":-1}"#, 400),
        (r#"{"model":"t","prompt":"the cat","logprobs":21}"#, 400),
        (r#"{"model":"t","prompt":"the cat","logprobs":"yes"}"#, 400),
        (r#"{"model":"t","messages":[{"role":"user","content":"hi"}],"top_logprobs":2}"#, 400),
        (r#"{"model":"t","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21}"#, 400),
        (r#"{"model":"t","messages":[{"role":"user","content":"hi"}],"logprobs":1}"#, 400),
    ] {
        let path = if body.contains("prompt") { "/v1/completions" } else { "/v1/chat/completions" };
        let (got, v) = http::json(addr, "POST", path, body);
        assert_eq!(got, code, "{body}: {v}");
    }
}
