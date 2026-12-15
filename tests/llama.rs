//! End-to-end checks against the Python reference for llama-family checkpoints.
mod common;
use common::*;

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

/// GPU argmax is the default; keep the CPU sampling path covered too.
#[test]
fn llama32_batched_cpu_sampling() {
    batched_with("Llama-3.2-1B", " (cpu sampling)", |c| c.gpu_argmax = false);
}
#[test]
fn qwen25_batched() {
    batched("Qwen2.5-0.5B")
}
#[test]
fn qwen25_prefix() {
    prefix("Qwen2.5-0.5B")
}
#[test]
fn qwen3_batched() {
    batched("Qwen3-0.6B")
}
#[test]
fn qwen3_prefix() {
    prefix("Qwen3-0.6B")
}
#[test]
fn qwen3_tiny_pool() {
    tiny_pool("Qwen3-0.6B")
}
