//! GPT-2 (learned positions, LayerNorm, Conv1D) against the Python reference.
mod common;
use common::*;

#[test]
fn gpt2_batched() {
    batched("gpt2")
}
#[test]
fn gpt2_prefix() {
    prefix("gpt2")
}
#[test]
fn gpt2_tiny_pool() {
    tiny_pool("gpt2")
}
