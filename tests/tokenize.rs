mod common;
use candle_core::DType;
use common::*;

const CHATML: &str = "{% for message in messages %}{{'<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>' + '\\n'}}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}";

#[test]
fn tokenize_detokenize_and_model_retrieve() {
    let _g = gpu();
    let dir = tiny::llama("tok", Some(CHATML));
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);

    let prompt = "the cat sat on the mat";
    let want = tiny::ids(prompt);
    let want_json = serde_json::to_string(&want).unwrap();
    let (code, v) = http::json(addr, "POST", "/tokenize", &format!(r#"{{"model":"t","prompt":"{prompt}"}}"#));
    assert_eq!(code, 200, "{v}");
    assert_eq!(serde_json::to_string(&v["tokens"]).unwrap(), want_json);
    assert_eq!(v["count"], want.len());
    assert_eq!(v["max_model_len"], 512);
    let (code, v) = http::json(addr, "POST", "/tokenize", &format!(r#"{{"model":"t","prompt":"{prompt}","add_special_tokens":false}}"#));
    assert_eq!(code, 200, "{v}");
    assert_eq!(serde_json::to_string(&v["tokens"]).unwrap(), want_json);

    let (code, v) = http::json(addr, "POST", "/detokenize", &format!(r#"{{"model":"t","tokens":{want_json}}}"#));
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["prompt"], prompt);
    let (code, v) = http::json(addr, "POST", "/detokenize", r#"{"model":"t","tokens":[1,8,2],"skip_special_tokens":true}"#);
    assert_eq!(code, 200, "{v}");
    assert!(!v["prompt"].as_str().unwrap().contains("<s>"));
    let (_, v) = http::json(addr, "POST", "/detokenize", r#"{"model":"t","tokens":[1,8,2],"skip_special_tokens":false}"#);
    assert!(v["prompt"].as_str().unwrap().contains("<s>"), "{v}");

    let body = r#"{"model":"t","messages":[{"role":"system","content":"she is a cat"},{"role":"user","content":"hello"}]}"#;
    let (code, tok) = http::json(addr, "POST", "/tokenize", body);
    assert_eq!(code, 200, "{tok}");
    let (code, chat) = http::json(addr, "POST", "/v1/chat/completions", &body.replace("}", r#","max_tokens":1,"ignore_eos":true}"#));
    assert_eq!(code, 200, "{chat}");
    assert_eq!(tok["count"], chat["usage"]["prompt_tokens"]);

    let (code, m) = http::json(addr, "GET", "/v1/models/t", "");
    assert_eq!(code, 200, "{m}");
    assert_eq!(m["id"], "t");
    assert_eq!(m["object"], "model");
    assert_eq!(m["max_model_len"], 512);
    let (code, list) = http::json(addr, "GET", "/v1/models", "");
    assert_eq!(code, 200, "{list}");
    assert_eq!(list["data"][0], m);

    for (method, path, body, code) in [
        ("POST", "/tokenize", r#"{"model":"t"}"#, 400),
        ("POST", "/tokenize", r#"{"model":"nope","prompt":"x"}"#, 404),
        ("POST", "/tokenize", r#"{"prompt":"x"}"#, 400),
        ("POST", "/tokenize", r#"{"model":"t","prompt":1}"#, 400),
        ("POST", "/tokenize", r#"{"model":"t","messages":[{"role":"tool","content":"x"}]}"#, 400),
        ("POST", "/tokenize", r#"{"prompt":"# , 400),
        ("POST", "/detokenize", r#"{"model":"t"}"#, 400),
        ("POST", "/detokenize", r#"{"model":"t","tokens":[-1]}"#, 400),
        ("POST", "/detokenize", r#"{"model":"t","tokens":[4294967296]}"#, 400),
        ("POST", "/detokenize", r#"{"model":"t","tokens":["8"]}"#, 400),
        ("POST", "/detokenize", r#"{"model":"nope","tokens":[8]}"#, 404),
        ("GET", "/v1/models/nope", "", 404),
        ("POST", "/v1/models/t", "", 404),
    ] {
        let (got, v) = http::json(addr, method, path, body);
        assert_eq!(got, code, "{method} {path} {body}: {v}");
        if got != 200 {
            assert!(v["error"]["message"].is_string() && v["error"]["type"].is_string(), "{v}");
        }
    }
}
