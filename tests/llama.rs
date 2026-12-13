//! End-to-end checks against the Python reference for llama-family checkpoints.
mod common;
use candle_core::DType;
use common::*;

fn batched(model: &str) {
    let Some(g) = golden(model, "f32") else { return };
    let _g = gpu();
    let mut e = engine(DType::F32, |_| {});
    e.register(model, models_dir().join(model)).unwrap();
    let ids: Vec<u64> = g.reqs.iter().map(|(p, n, _, _)| e.add(model, p.clone(), greedy(*n)).unwrap()).collect();
    let done = by_id(e.run_until_idle().unwrap());
    assert_matches(&format!("{model} batched"), &g, &ids, &done);
    let pool = &e.entries[0].loaded.as_ref().unwrap().pool;
    assert_eq!(pool.num_free(), pool.num_blocks(), "blocks leaked");
}

/// Requests one at a time: later ones must hit the prefix cache and still match.
fn prefix(model: &str) {
    let Some(g) = golden(model, "f32") else { return };
    let _g = gpu();
    let mut e = engine(DType::F32, |_| {});
    e.register(model, models_dir().join(model)).unwrap();
    let mut ids = vec![];
    let mut done = std::collections::BTreeMap::new();
    for (p, n, _, _) in &g.reqs {
        ids.push(e.add(model, p.clone(), greedy(*n)).unwrap());
        done.extend(by_id(e.run_until_idle().unwrap()));
    }
    assert_matches(&format!("{model} sequential+prefix"), &g, &ids, &done);
    // 32-token duplicate: cap at floor(31/16) = 1 block. Shared 40-token prefix: 2 blocks.
    assert_eq!(done[&ids[1]].cached_tokens, 16);
    assert_eq!(done[&ids[3]].cached_tokens, 32);
}

/// Pool far smaller than the working set: preemption + recompute must not change outputs,
/// and an impossible request is rejected rather than hanging.
fn tiny_pool(model: &str) {
    let Some(g) = golden(model, "f32") else { return };
    let _g = gpu();
    let mut e = engine(DType::F32, |c| c.kv_blocks = Some(12));
    e.register(model, models_dir().join(model)).unwrap();
    let ids: Vec<u64> = g.reqs.iter().map(|(p, n, _, _)| e.add(model, p.clone(), greedy(*n)).unwrap()).collect();
    let done = by_id(e.run_until_idle().unwrap());
    let big = done[&ids[7]].error.clone();
    assert!(big.is_some(), "600-token request must be rejected by a 12-block pool");
    let g7 = Golden { reqs: g.reqs[..7].to_vec() };
    assert_matches(&format!("{model} tiny-pool"), &g7, &ids[..7], &done);
    let pre: u32 = done.values().map(|f| f.preemptions).sum();
    eprintln!("{model} tiny-pool: {pre} preemptions");
    assert!(pre > 0, "expected preemptions with a 12-block pool");
    let pool = &e.entries[0].loaded.as_ref().unwrap().pool;
    assert_eq!(pool.num_free(), 12);
}

#[test]
fn smollm2_batched() {
    batched("SmolLM2-135M")
}
#[test]
fn smollm2_prefix() {
    prefix("SmolLM2-135M")
}
#[test]
fn smollm2_tiny_pool() {
    tiny_pool("SmolLM2-135M")
}
#[test]
fn llama32_batched() {
    batched("Llama-3.2-1B")
}
#[test]
fn llama32_prefix() {
    prefix("Llama-3.2-1B")
}
#[test]
fn llama32_tiny_pool() {
    tiny_pool("Llama-3.2-1B")
}
