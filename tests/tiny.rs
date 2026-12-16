mod common;
use candle_core::DType;
use common::*;

#[test]
fn tiny_model_is_deterministic_and_served() {
    let _g = gpu();
    let dir = tiny::llama("smoke", None);
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let a = e.add("t", tiny::ids("the cat sat on the mat"), greedy(8)).unwrap();
    let b = e.add("t", tiny::ids("the cat sat on the mat"), greedy(8)).unwrap();
    let done = by_id(e.run_until_idle().unwrap());
    assert_eq!(done[&a].output.len(), 8);
    assert_eq!(done[&a].output, done[&b].output);
    let want = done[&a].output.clone();
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let (code, v) = http::json(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat sat on the mat","max_tokens":8,"ignore_eos":true}"#);
    assert_eq!(code, 200, "{v}");
    let got: Vec<u32> = v["choices"][0]["token_ids"].as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as u32).collect();
    assert_eq!(got, want);
}
