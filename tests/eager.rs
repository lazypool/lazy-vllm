//! CUDA-graph decode is the default; keep the eager decode path (padded
//! gather + matmul attention) verified for every architecture too.
mod common;
use common::*;

fn eager(model: &str) {
    batched_with(model, " eager decode", |c| c.cuda_graph = false);
}

#[test]
fn smollm2() {
    eager("SmolLM2-135M")
}
#[test]
fn llama32() {
    eager("Llama-3.2-1B")
}
#[test]
fn qwen25() {
    eager("Qwen2.5-0.5B")
}
#[test]
fn qwen3() {
    eager("Qwen3-0.6B")
}
#[test]
fn gemma2() {
    eager("gemma-2-2b")
}
#[test]
fn gemma3() {
    eager("gemma-3-1b-it")
}
#[test]
fn gpt2() {
    eager("gpt2")
}
