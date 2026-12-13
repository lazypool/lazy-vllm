//! Llama family (vllm/model_executor/models/llama.py): pre-norm RMSNorm,
//! fused QKV with optional bias, RoPE (neox style), SwiGLU, optional tied head.
//! Also covers Qwen2 (QKV bias, no o_proj bias); `qwen3.rs` adds q/k norm.
use super::{ModelAdapter, ModelSpec, embed};
use crate::batch::BatchInput;
use crate::config::{RawConfig, RopeSpec};
use crate::kv::KvCache;
use crate::layers::*;
use crate::weights::Weights;
use anyhow::{Result, bail};
use candle_core::Tensor;

/// Per-layer sliding windows from `layer_types` (Llama-style configs).
pub fn layer_windows(cfg: &RawConfig, n_layers: usize) -> Vec<Option<usize>> {
    match cfg.get("layer_types").and_then(|v| v.as_array()) {
        Some(lt) => lt.iter().map(|t| (t.as_str() == Some("sliding_attention")).then(|| cfg.usize_or("sliding_window", 0))).collect(),
        None => vec![None; n_layers],
    }
}

pub fn spec(cfg: &RawConfig) -> Result<ModelSpec> {
    let hidden = cfg.usize("hidden_size")?;
    let n_heads = cfg.usize("num_attention_heads")?;
    let n_layers = cfg.usize("num_hidden_layers")?;
    Ok(ModelSpec {
        arch: cfg.architecture().to_string(),
        n_layers,
        n_kv_heads: cfg.usize_or("num_key_value_heads", n_heads),
        head_dim: cfg.usize_or("head_dim", hidden / n_heads),
        windows: layer_windows(cfg, n_layers),
        vocab: cfg.usize("vocab_size")?,
        max_pos: cfg.usize_or("max_position_embeddings", 8192),
        eos: cfg.eos(),
    })
}

pub struct Layer {
    in_norm: RmsNorm,
    qkv: Linear,
    /// Per-head q/k RMSNorm (Qwen3); None for Llama/Qwen2.
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    o: Linear,
    post_norm: RmsNorm,
    mlp: GatedMlp,
    attn: AttnCfg,
}

pub struct Llama {
    spec: ModelSpec,
    embed: Tensor,
    layers: Vec<Layer>,
    norm: RmsNorm,
    lm_head: Tensor,
    rope: Rope,
}

impl Llama {
    pub fn load(cfg: &RawConfig, w: &Weights) -> Result<Self> {
        Self::load_with(cfg, w, false)
    }

    pub fn load_with(cfg: &RawConfig, w: &Weights, qk_norm: bool) -> Result<Self> {
        let hidden = cfg.usize("hidden_size")?;
        let n_heads = cfg.usize("num_attention_heads")?;
        let n_kv = cfg.usize_or("num_key_value_heads", n_heads);
        let head_dim = cfg.usize_or("head_dim", hidden / n_heads);
        let n_layers = cfg.usize("num_hidden_layers")?;
        let eps = cfg.f64_or("rms_norm_eps", 1e-6);
        let max_pos = cfg.usize_or("max_position_embeddings", 8192);
        // Bias rules from llama.py: attention_bias (or `bias`) -> qkv and o_proj;
        // `qkv_bias` overrides qkv only. Qwen2 hard-codes qkv bias without o_proj bias.
        let attn_bias = cfg.bool_or("attention_bias", cfg.bool_or("bias", false));
        let (qkv_bias, o_bias) = match cfg.model_type() {
            "qwen2" => (true, false),
            "qwen3" => (attn_bias, false),
            _ => (cfg.bool_or("qkv_bias", attn_bias), attn_bias),
        };
        if cfg.bool_or("use_sliding_window", false) {
            bail!("sliding window on llama-family checkpoints is out of scope");
        }
        let windows = layer_windows(cfg, n_layers);
        let act = Act::parse(cfg.str_or("hidden_act", "silu"))?;
        let inter = cfg.usize("intermediate_size")?;
        let mlp_bias = cfg.bool_or("mlp_bias", false);
        let rope = RopeSpec::parse(&cfg.rope_parameters(10000.0), head_dim, max_pos)?;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            layers.push(Layer {
                in_norm: RmsNorm::load(w, &format!("{p}.input_layernorm"), eps, false)?,
                qkv: Linear::fused(w, &[format!("{a}.q_proj"), format!("{a}.k_proj"), format!("{a}.v_proj")], qkv_bias)?,
                qk_norm: if qk_norm {
                    Some((RmsNorm::load(w, &format!("{a}.q_norm"), eps, false)?, RmsNorm::load(w, &format!("{a}.k_norm"), eps, false)?))
                } else {
                    None
                },
                o: Linear::load(w, &format!("{a}.o_proj"), o_bias)?,
                post_norm: RmsNorm::load(w, &format!("{p}.post_attention_layernorm"), eps, false)?,
                mlp: GatedMlp::load(w, &format!("{p}.mlp"), inter, act, mlp_bias)?,
                attn: AttnCfg { n_heads, n_kv, head_dim, scale: (head_dim as f64).powf(-0.5), softcap: None, window: windows[i] },
            });
        }
        let embed = w.get("model.embed_tokens.weight")?;
        let lm_head = if cfg.bool_or("tie_word_embeddings", false) || !w.has("lm_head.weight") { embed.clone() } else { w.get("lm_head.weight")? };
        let spec = spec(cfg)?;
        Ok(Self {
            spec,
            embed,
            layers,
            norm: RmsNorm::load(w, "model.norm", eps, false)?,
            lm_head,
            rope: Rope::new(&rope, w.dtype, &w.device)?,
        })
    }
}

impl ModelAdapter for Llama {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn forward(&self, b: &BatchInput, kv: &KvCache) -> Result<Tensor> {
        let t = b.n_tokens;
        let rope = self.rope.rows(b)?;
        let widx = b.write_index(self.spec.kv_width())?;
        let mut x = embed(&self.embed, b)?;
        for (l, cache) in self.layers.iter().zip(&kv.layers) {
            let c = &l.attn;
            let (qs, ks) = (c.n_heads * c.head_dim, c.n_kv * c.head_dim);
            let qkv = l.qkv.forward(&l.in_norm.forward(&x)?)?;
            let mut q = qkv.narrow(1, 0, qs)?.reshape((t, c.n_heads, c.head_dim))?;
            let mut k = qkv.narrow(1, qs, ks)?.reshape((t, c.n_kv, c.head_dim))?;
            let v = qkv.narrow(1, qs + ks, ks)?.reshape((t, c.n_kv, c.head_dim))?;
            if let Some((qn, kn)) = &l.qk_norm {
                q = qn.forward(&q)?;
                k = kn.forward(&k)?;
            }
            let (q, k) = (rope.apply(&q)?, rope.apply(&k)?);
            let a = paged_attention(&q, &k, &v, cache, &widx, b, c)?;
            x = (x + l.o.forward(&a)?)?;
            x = (&x + l.mlp.forward(&l.post_norm.forward(&x)?)?)?;
        }
        if b.n_logits == 0 {
            return Ok(Tensor::zeros((0, self.spec.vocab), candle_core::DType::F32, &b.device)?);
        }
        let h = self.norm.forward(&x.index_select(&b.logits_rows, 0)?)?;
        lm_head(&h, &self.lm_head)
    }
}
