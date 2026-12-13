//! Model adapters. Each adapter only expresses what differs between
//! architectures; everything else lives in `layers`.
use crate::batch::BatchInput;
use crate::config::RawConfig;
use crate::kv::KvCache;
use crate::weights::Weights;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
use std::path::Path;

pub mod gemma;
pub mod gpt2;
pub mod llama;
pub mod qwen3;

/// What the engine needs to know to size and drive the KV cache.
#[derive(Clone, Debug)]
pub struct ModelSpec {
    pub arch: String,
    pub n_layers: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Sliding window per layer (None = global attention).
    pub windows: Vec<Option<usize>>,
    pub vocab: usize,
    pub max_pos: usize,
    pub eos: Vec<u32>,
}

impl ModelSpec {
    pub fn kv_width(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

pub trait ModelAdapter: Send {
    fn spec(&self) -> &ModelSpec;
    /// Run the batch, writing K/V into `kv`; returns f32 logits `[b.n_logits, vocab]`.
    fn forward(&self, b: &BatchInput, kv: &KvCache) -> Result<Tensor>;
}

pub fn load(dir: &Path, overrides: &serde_json::Value, dtype: DType, dev: &Device) -> Result<Box<dyn ModelAdapter>> {
    let cfg = RawConfig::load(dir, overrides)?;
    let wts = Weights::load(dir, dtype, dev)?;
    Ok(match cfg.architecture() {
        "LlamaForCausalLM" | "Qwen2ForCausalLM" | "MistralForCausalLM" => Box::new(llama::Llama::load(&cfg, &wts)?),
        "Gemma2ForCausalLM" | "Gemma3ForCausalLM" => Box::new(gemma::Gemma::load(&cfg, &wts)?),
        "GPT2LMHeadModel" => Box::new(gpt2::Gpt2::load(&cfg, &wts)?),
        "Qwen3ForCausalLM" => Box::new(qwen3::load(&cfg, &wts)?),
        a => bail!("unsupported architecture {a:?}"),
    })
}

/// KV shape and limits from config.json alone (used to size pools before loading).
pub fn peek_spec(dir: &Path, overrides: &serde_json::Value) -> Result<ModelSpec> {
    let cfg = RawConfig::load(dir, overrides)?;
    match cfg.architecture() {
        "LlamaForCausalLM" | "Qwen2ForCausalLM" | "MistralForCausalLM" => llama::spec(&cfg),
        "Gemma2ForCausalLM" | "Gemma3ForCausalLM" => gemma::spec(&cfg),
        "GPT2LMHeadModel" => gpt2::spec(&cfg),
        "Qwen3ForCausalLM" => llama::spec(&cfg),
        a => bail!("unsupported architecture {a:?}"),
    }
}

/// Embedding rows for this batch.
pub fn embed(table: &Tensor, b: &BatchInput) -> Result<Tensor> {
    Ok(table.index_select(&b.tokens, 0)?)
}
