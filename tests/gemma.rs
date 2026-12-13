//! Gemma 2 / Gemma 3 against the Python reference.
mod common;
use candle_core::DType;
use common::*;

/// Sliding window overridden to 8 on both sides: prompts of 7/8/9/17 tokens decoding past the window.
fn window8(model: &str) {
    let Some(g) = golden(model, "f32-win8") else { return };
    let _g = gpu();
    let mut e = engine(DType::F32, |_| {});
    e.register_with(model, models_dir().join(model), serde_json::json!({"sliding_window": 8})).unwrap();
    let ids: Vec<u64> = g.reqs.iter().map(|(p, n, _, _)| e.add(model, p.clone(), greedy(*n)).unwrap()).collect();
    let done = by_id(e.run_until_idle().unwrap());
    assert_matches(&format!("{model} window=8"), &g, &ids, &done);
}

#[test]
fn gemma2_batched() {
    batched("gemma-2-2b")
}
#[test]
fn gemma2_prefix() {
    prefix("gemma-2-2b")
}
#[test]
fn gemma2_window8() {
    window8("gemma-2-2b")
}
#[test]
fn gemma3_batched() {
    batched("gemma-3-1b-it")
}
#[test]
fn gemma3_prefix() {
    prefix("gemma-3-1b-it")
}
#[test]
fn gemma3_tiny_pool() {
    tiny_pool("gemma-3-1b-it")
}
#[test]
fn gemma3_window8() {
    window8("gemma-3-1b-it")
}
