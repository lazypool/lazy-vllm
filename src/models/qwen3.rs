//! Qwen3 (vllm/model_executor/models/qwen3.py): the Llama layer plus per-head
//! q/k RMSNorm before RoPE, explicit `head_dim`, QKV bias only if
//! `attention_bias`, never an o_proj bias. Everything else is `llama.rs`.
use super::llama::Llama;
use crate::config::RawConfig;
use crate::weights::Weights;
use anyhow::Result;

pub fn load(cfg: &RawConfig, w: &Weights) -> Result<Llama> {
    Llama::load_with(cfg, w, cfg.bool_or("qk_norm", true))
}
