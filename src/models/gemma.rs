//! Gemma 2 / Gemma 3 text (vllm/model_executor/models/gemma2.py, gemma3.py).
//! Differences from Llama: (1+w) RMSNorm in f32, sandwich norms (post-attn and
//! pre/post-FFN), GeGLU-tanh, embeddings scaled by sqrt(hidden) cast to the
//! model dtype, `query_pre_attn_scalar`, attention + final logit softcap (G2),
//! per-layer sliding windows, q/k norm and per-layer-type RoPE (G3).
use super::{ModelAdapter, ModelSpec, embed};
use crate::batch::BatchInput;
use crate::config::{RawConfig, RopeSpec};
use crate::kv::KvCache;
use crate::layers::*;
use crate::weights::Weights;
use anyhow::Result;
use candle_core::{DType, Tensor};
use serde_json::{Value, json};

fn is_gemma3(cfg: &RawConfig) -> bool {
    cfg.model_type().starts_with("gemma3")
}

/// Sliding layers: `layer_types` when present, else the legacy layout
/// (Gemma2: even layers; Gemma3: all but every `sliding_window_pattern`-th).
fn sliding_layers(cfg: &RawConfig, n: usize) -> Vec<bool> {
    if let Some(lt) = cfg.get("layer_types").and_then(Value::as_array) {
        return lt.iter().map(|t| t.as_str() == Some("sliding_attention")).collect();
    }
    if is_gemma3(cfg) {
        let p = cfg.usize_or("sliding_window_pattern", 6);
        (0..n).map(|i| (i + 1) % p != 0).collect()
    } else {
        (0..n).map(|i| i % 2 == 0).collect()
    }
}

/// RoPE parameters for (global, sliding) layers. Gemma3 uses a separate local
/// base frequency; newer configs nest rope_parameters by layer type.
fn rope_params(cfg: &RawConfig) -> (Value, Value) {
    if let Some(rp) = cfg.get("rope_parameters").filter(|v| v.get("full_attention").is_some()) {
        let fix = |v: &Value| {
            let mut v = v.clone();
            v.as_object_mut().unwrap().entry("rope_type").or_insert("default".into());
            v
        };
        let full = fix(&rp["full_attention"]);
        let slide = rp.get("sliding_attention").map(fix).unwrap_or_else(|| full.clone());
        return (full, slide);
    }
    let full = cfg.rope_parameters(10000.0);
    let slide = match cfg.get("rope_local_base_freq") {
        Some(b) => json!({"rope_type": "default", "rope_theta": b}),
        None => full.clone(),
    };
    (full, slide)
}

pub fn spec(cfg: &RawConfig) -> Result<ModelSpec> {
    let n_layers = cfg.usize("num_hidden_layers")?;
    let win = cfg.usize("sliding_window")?;
    Ok(ModelSpec {
        arch: cfg.architecture().to_string(),
        n_layers,
        n_kv_heads: cfg.usize("num_key_value_heads")?,
        head_dim: cfg.usize("head_dim")?,
        windows: sliding_layers(cfg, n_layers).into_iter().map(|s| s.then_some(win)).collect(),
        vocab: cfg.usize("vocab_size")?,
        max_pos: cfg.usize_or("max_position_embeddings", 8192),
        eos: cfg.eos(),
    })
}

struct Layer {
    in_norm: RmsNorm,
    qkv: Linear,
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    o: Linear,
    post_attn_norm: RmsNorm,
    pre_ff_norm: RmsNorm,
    post_ff_norm: RmsNorm,
    mlp: GatedMlp,
    attn: AttnCfg,
    local_rope: bool,
}

pub struct Gemma {
    spec: ModelSpec,
    embed: Tensor,
    normalizer: Tensor,
    layers: Vec<Layer>,
    norm: RmsNorm,
    rope_global: Rope,
    rope_local: Rope,
    final_softcap: Option<f64>,
}

impl Gemma {
    pub fn load(cfg: &RawConfig, w: &Weights) -> Result<Self> {
        let spec = spec(cfg)?;
        let g3 = is_gemma3(cfg);
        let hidden = cfg.usize("hidden_size")?;
        let n_heads = cfg.usize("num_attention_heads")?;
        let eps = cfg.f64_or("rms_norm_eps", 1e-6);
        let bias = cfg.bool_or("attention_bias", false);
        let act = Act::parse(cfg.str_or("hidden_activation", cfg.str_or("hidden_act", "gelu_pytorch_tanh")))?;
        let inter = cfg.usize("intermediate_size")?;
        let scale = cfg.f64_or("query_pre_attn_scalar", spec.head_dim as f64).powf(-0.5);
        let softcap = cfg.get("attn_logit_softcapping").and_then(Value::as_f64);
        let (rg, rl) = rope_params(cfg);
        let norm = |n: &str| RmsNorm::load(w, n, eps, true);
        let mut layers = Vec::with_capacity(spec.n_layers);
        for i in 0..spec.n_layers {
            let p = format!("model.layers.{i}");
            let a = format!("{p}.self_attn");
            layers.push(Layer {
                in_norm: norm(&format!("{p}.input_layernorm"))?,
                qkv: Linear::fused(w, &[format!("{a}.q_proj"), format!("{a}.k_proj"), format!("{a}.v_proj")], bias)?,
                qk_norm: if g3 { Some((norm(&format!("{a}.q_norm"))?, norm(&format!("{a}.k_norm"))?)) } else { None },
                o: Linear::load(w, &format!("{a}.o_proj"), bias)?,
                post_attn_norm: norm(&format!("{p}.post_attention_layernorm"))?,
                pre_ff_norm: norm(&format!("{p}.pre_feedforward_layernorm"))?,
                post_ff_norm: norm(&format!("{p}.post_feedforward_layernorm"))?,
                mlp: GatedMlp::load(w, &format!("{p}.mlp"), inter, act, false)?,
                attn: AttnCfg { n_heads, n_kv: spec.n_kv_heads, head_dim: spec.head_dim, scale, softcap, window: spec.windows[i] },
                local_rope: g3 && spec.windows[i].is_some(),
            });
        }
        let (dt, dev) = (w.dtype, &w.device);
        // vLLM/HF: normalizer is materialised in the model dtype before the multiply.
        let normalizer = Tensor::new(&[(hidden as f32).sqrt()], dev)?.to_dtype(dt)?;
        Ok(Self {
            embed: w.get("model.embed_tokens.weight")?,
            normalizer,
            layers,
            norm: norm("model.norm")?,
            rope_global: Rope::new(&RopeSpec::parse(&rg, spec.head_dim, spec.max_pos)?, dt, dev)?,
            rope_local: Rope::new(&RopeSpec::parse(&rl, spec.head_dim, spec.max_pos)?, dt, dev)?,
            final_softcap: cfg.get("final_logit_softcapping").and_then(Value::as_f64),
            spec,
        })
    }
}

impl ModelAdapter for Gemma {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn forward(&self, b: &BatchInput, kv: &KvCache) -> Result<Tensor> {
        let t = b.n_tokens;
        let (rg, rl) = (self.rope_global.rows(b)?, self.rope_local.rows(b)?);
        let widx = b.write_index(self.spec.kv_width())?;
        let mut x = embed(&self.embed, b)?.broadcast_mul(&self.normalizer)?;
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
            let rope = if l.local_rope { &rl } else { &rg };
            let (q, k) = (rope.apply(&q)?, rope.apply(&k)?);
            let a = paged_attention(&q, &k, &v, cache, &widx, b, c)?;
            x = (x + l.post_attn_norm.forward(&l.o.forward(&a)?)?)?;
            let m = l.mlp.forward(&l.pre_ff_norm.forward(&x)?)?;
            x = (&x + l.post_ff_norm.forward(&m)?)?;
        }
        if b.n_logits == 0 {
            return Ok(Tensor::zeros((0, self.spec.vocab), DType::F32, &b.device)?);
        }
        let h = self.norm.forward(&x.index_select(&b.logits_rows, 0)?)?;
        let logits = lm_head(&h, &self.embed)?;
        Ok(match self.final_softcap {
            Some(cap) => ((logits / cap)?.tanh()? * cap)?,
            None => logits,
        })
    }
}
