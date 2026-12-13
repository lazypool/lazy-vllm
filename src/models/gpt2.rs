//! GPT-2 (vllm/model_executor/models/gpt2.py): learned absolute position
//! embeddings instead of RoPE, LayerNorm with bias, fused Conv1D `c_attn`
//! (weights stored transposed), MHA, gelu_new MLP, tied head.
use super::{ModelAdapter, ModelSpec, embed};
use crate::batch::BatchInput;
use crate::config::RawConfig;
use crate::kv::KvCache;
use crate::layers::*;
use crate::weights::Weights;
use anyhow::Result;
use candle_core::{DType, Tensor};

pub fn spec(cfg: &RawConfig) -> Result<ModelSpec> {
    let hidden = cfg.usize("n_embd")?;
    let heads = cfg.usize("n_head")?;
    let n_layers = cfg.usize("n_layer")?;
    Ok(ModelSpec {
        arch: cfg.architecture().to_string(),
        n_layers,
        n_kv_heads: heads,
        head_dim: hidden / heads,
        windows: vec![None; n_layers],
        vocab: cfg.usize("vocab_size")?,
        max_pos: cfg.usize("n_positions")?,
        eos: cfg.eos(),
    })
}

struct Layer {
    ln1: LayerNorm,
    c_attn: Linear,
    c_proj: Linear,
    ln2: LayerNorm,
    fc: Linear,
    proj: Linear,
    attn: AttnCfg,
}

pub struct Gpt2 {
    spec: ModelSpec,
    wte: Tensor,
    wpe: Tensor,
    layers: Vec<Layer>,
    ln_f: LayerNorm,
    act: Act,
}

/// HF Conv1D stores `[in, out]`; transpose to the `[out, in]` Linear layout.
fn conv1d(w: &Weights, name: &str) -> Result<Linear> {
    Ok(Linear::new(w.get(&format!("{name}.weight"))?.t()?.contiguous()?, Some(w.get(&format!("{name}.bias"))?)))
}

impl Gpt2 {
    pub fn load(cfg: &RawConfig, w: &Weights) -> Result<Self> {
        let spec = spec(cfg)?;
        // Original checkpoints have no `transformer.` prefix; later exports do.
        let pre = if w.has("transformer.wte.weight") { "transformer." } else { "" };
        let eps = cfg.f64_or("layer_norm_epsilon", 1e-5);
        let d = spec.head_dim;
        let mut layers = Vec::with_capacity(spec.n_layers);
        for i in 0..spec.n_layers {
            let p = format!("{pre}h.{i}");
            layers.push(Layer {
                ln1: LayerNorm::load(w, &format!("{p}.ln_1"), eps)?,
                c_attn: conv1d(w, &format!("{p}.attn.c_attn"))?,
                c_proj: conv1d(w, &format!("{p}.attn.c_proj"))?,
                ln2: LayerNorm::load(w, &format!("{p}.ln_2"), eps)?,
                fc: conv1d(w, &format!("{p}.mlp.c_fc"))?,
                proj: conv1d(w, &format!("{p}.mlp.c_proj"))?,
                attn: AttnCfg { n_heads: spec.n_kv_heads, n_kv: spec.n_kv_heads, head_dim: d, scale: (d as f64).powf(-0.5), softcap: None, window: None },
            });
        }
        Ok(Self {
            wte: w.get(&format!("{pre}wte.weight"))?,
            wpe: w.get(&format!("{pre}wpe.weight"))?,
            ln_f: LayerNorm::load(w, &format!("{pre}ln_f"), eps)?,
            act: Act::parse(cfg.str_or("activation_function", "gelu_new"))?,
            layers,
            spec,
        })
    }
}

impl ModelAdapter for Gpt2 {
    fn spec(&self) -> &ModelSpec {
        &self.spec
    }

    fn forward(&self, b: &BatchInput, kv: &KvCache) -> Result<Tensor> {
        let t = b.n_tokens;
        let widx = b.write_index(self.spec.kv_width())?;
        let mut x = (embed(&self.wte, b)? + self.wpe.index_select(&b.positions, 0)?)?;
        for (l, cache) in self.layers.iter().zip(&kv.layers) {
            let c = &l.attn;
            let hd = c.n_heads * c.head_dim;
            let qkv = l.c_attn.forward(&l.ln1.forward(&x)?)?;
            let q = qkv.narrow(1, 0, hd)?.reshape((t, c.n_heads, c.head_dim))?;
            let k = qkv.narrow(1, hd, hd)?.reshape((t, c.n_heads, c.head_dim))?;
            let v = qkv.narrow(1, 2 * hd, hd)?.reshape((t, c.n_heads, c.head_dim))?;
            let a = paged_attention(&q, &k, &v, cache, &widx, b, c)?;
            x = (x + l.c_proj.forward(&a)?)?;
            let m = l.proj.forward(&self.act.apply(&l.fc.forward(&l.ln2.forward(&x)?)?)?)?;
            x = (x + m)?;
        }
        if b.n_logits == 0 {
            return Ok(Tensor::zeros((0, self.spec.vocab), DType::F32, &b.device)?);
        }
        let h = self.ln_f.forward(&x.index_select(&b.logits_rows, 0)?)?;
        lm_head(&h, &self.wte)
    }
}
