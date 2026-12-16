//! Architecture-independent primitives. Numerics follow vLLM's
//! `forward_native` paths (layernorm.py, rotary_embedding/base.py) and HF eager
//! attention (scores in model dtype, softmax in f32).
use crate::batch::BatchInput;
use crate::config::RopeSpec;
use crate::weights::Weights;
use anyhow::Result;
use candle_core::{D, DType, Device, Tensor};

pub struct Linear {
    w: Tensor,
    b: Option<Tensor>,
}

impl Linear {
    pub fn new(w: Tensor, b: Option<Tensor>) -> Self {
        Self { w, b }
    }
    /// Load and concatenate several projections along the output dim (fused QKV / gate_up).
    pub fn fused(wts: &Weights, names: &[String], bias: bool) -> Result<Self> {
        let ws = names.iter().map(|n| wts.get(&format!("{n}.weight"))).collect::<Result<Vec<_>>>()?;
        let w = if ws.len() == 1 { ws[0].clone() } else { Tensor::cat(&ws, 0)? };
        let b = if bias {
            let bs = names.iter().map(|n| wts.get(&format!("{n}.bias"))).collect::<Result<Vec<_>>>()?;
            Some(if bs.len() == 1 { bs[0].clone() } else { Tensor::cat(&bs, 0)? })
        } else {
            None
        };
        Ok(Self { w, b })
    }
    pub fn load(wts: &Weights, name: &str, bias: bool) -> Result<Self> {
        Self::fused(wts, &[name.to_string()], bias)
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.matmul(&self.w.t()?)?;
        Ok(match &self.b {
            Some(b) => y.broadcast_add(b)?,
            None => y,
        })
    }
}

/// RMSNorm. `offset` = Gemma style: `(1 + w)` in f32, multiply in f32.
/// Otherwise vLLM's `ir.ops.rms_norm`: normalise in f32, cast to weight dtype, multiply.
pub struct RmsNorm {
    w: Tensor,
    eps: f64,
    offset: bool,
}

impl RmsNorm {
    pub fn load(wts: &Weights, name: &str, eps: f64, offset: bool) -> Result<Self> {
        let w = if offset { (wts.get_as(&format!("{name}.weight"), DType::F32)? + 1.0)? } else { wts.get(&format!("{name}.weight"))? };
        Ok(Self { w, eps, offset })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        if crate::kernels::fused(x) {
            return crate::kernels::rms_norm(x, &self.w, self.eps);
        }
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let var = xf.sqr()?.mean_keepdim(D::Minus1)?;
        let xn = xf.broadcast_mul(&(var + self.eps)?.sqrt()?.recip()?)?;
        let y = if self.offset { xn.broadcast_mul(&self.w)? } else { xn.to_dtype(self.w.dtype())?.broadcast_mul(&self.w)? };
        Ok(y.to_dtype(dt)?)
    }
}

/// LayerNorm with bias, statistics in f32 (as torch does for half types).
pub struct LayerNorm {
    w: Tensor,
    b: Tensor,
    eps: f64,
}

impl LayerNorm {
    pub fn load(wts: &Weights, name: &str, eps: f64) -> Result<Self> {
        Ok(Self { w: wts.get_as(&format!("{name}.weight"), DType::F32)?, b: wts.get_as(&format!("{name}.bias"), DType::F32)?, eps })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let dt = x.dtype();
        let xf = x.to_dtype(DType::F32)?;
        let xc = xf.broadcast_sub(&xf.mean_keepdim(D::Minus1)?)?;
        let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
        let y = xc.broadcast_mul(&(var + self.eps)?.sqrt()?.recip()?)?;
        Ok(y.broadcast_mul(&self.w)?.broadcast_add(&self.b)?.to_dtype(dt)?)
    }
}

/// Precomputed cos/sin tables (f32 -> model dtype, as vLLM's cos_sin_cache).
pub struct Rope {
    cos: Tensor,
    sin: Tensor,
}

/// cos/sin rows gathered for this batch's positions: `[T, 1, rot/2]`; with
/// fused kernels, the whole tables plus the positions they are indexed by.
pub struct RopeRows {
    cos: Tensor,
    sin: Tensor,
    pos: Option<Tensor>,
}

impl Rope {
    pub fn new(spec: &RopeSpec, dtype: DType, dev: &Device) -> Result<Self> {
        let (c, s) = spec.tables();
        let half = spec.rotary_dim / 2;
        let mk = |v: Vec<f32>| -> Result<Tensor> { Ok(Tensor::from_vec(v, (spec.max_pos, half), dev)?.to_dtype(dtype)?) };
        Ok(Self { cos: mk(c)?, sin: mk(s)? })
    }
    pub fn rows(&self, b: &BatchInput) -> Result<RopeRows> {
        if crate::kernels::fused_rope_silu(&self.cos) {
            return Ok(RopeRows { cos: self.cos.clone(), sin: self.sin.clone(), pos: Some(b.positions.clone()) });
        }
        Ok(RopeRows { cos: self.cos.index_select(&b.positions, 0)?.unsqueeze(1)?, sin: self.sin.index_select(&b.positions, 0)?.unsqueeze(1)?, pos: None })
    }
}

impl RopeRows {
    /// NeoX-style rotation of `x: [T, H, D]` (rotary_dim == D).
    pub fn apply(&self, x: &Tensor) -> Result<Tensor> {
        if let Some(pos) = &self.pos {
            return crate::kernels::rope(x, &self.cos, &self.sin, pos);
        }
        let half = x.dim(2)? / 2;
        let x1 = x.narrow(2, 0, half)?;
        let x2 = x.narrow(2, half, half)?;
        let o1 = (x1.broadcast_mul(&self.cos)? - x2.broadcast_mul(&self.sin)?)?;
        let o2 = (x2.broadcast_mul(&self.cos)? + x1.broadcast_mul(&self.sin)?)?;
        Ok(Tensor::cat(&[o1, o2], 2)?)
    }
}

fn softmax_f32(x: &Tensor) -> Result<Tensor> {
    let m = x.max_keepdim(D::Minus1)?;
    let e = x.broadcast_sub(&m)?.exp()?;
    Ok(e.broadcast_div(&e.sum_keepdim(D::Minus1)?)?)
}

pub struct AttnCfg {
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub scale: f64,
    pub softcap: Option<f64>,
    pub window: Option<usize>,
}

/// scores -> (softcap) -> + mask (f32) -> softmax f32 -> back to dtype.
fn probs(scores: Tensor, mask: &Tensor, c: &AttnCfg) -> Result<Tensor> {
    let dt = scores.dtype();
    let mut s = (scores * c.scale)?;
    if let Some(cap) = c.softcap {
        s = ((s / cap)?.tanh()? * cap)?;
    }
    let s = s.to_dtype(DType::F32)?.broadcast_add(mask)?;
    Ok(softmax_f32(&s)?.to_dtype(dt)?)
}

/// Paged attention over the flattened batch. `q: [T, H, D]`, `k, v: [T, KVH, D]`.
/// Writes this step's K/V into the cache, then attends each query to its
/// sequence's cached context. Returns `[T, H*D]`.
pub fn paged_attention(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    cache: &(Tensor, Tensor),
    write_idx: &Tensor,
    b: &BatchInput,
    c: &AttnCfg,
) -> Result<Tensor> {
    let (t, kvh, d) = (b.n_tokens, c.n_kv, c.head_dim);
    let g = c.n_heads / kvh;
    if b.kv_kernel {
        crate::kernels::kv_write(&cache.0, k, write_idx)?;
        crate::kernels::kv_write(&cache.1, v, write_idx)?;
    } else {
        cache.0.scatter_set(write_idx, &k.reshape((t, kvh * d))?.contiguous()?, 0)?;
        cache.1.scatter_set(write_idx, &v.reshape((t, kvh * d))?.contiguous()?, 0)?;
    }
    if let Some(p) = &b.paged {
        return crate::kernels::paged_decode(q, &cache.0, &cache.1, p, c);
    }
    let masks = b.masks_for(c.window);
    let mut outs = Vec::with_capacity(1 + b.prefill.len());
    if let Some(dg) = &b.decode {
        let (n, m) = (dg.n, dg.max_ctx);
        let qd = q.index_select(&dg.rows, 0)?.reshape((n, kvh, g, d))?;
        let kd = cache.0.index_select(&dg.slots, 0)?.reshape((n, m, kvh, d))?.transpose(1, 2)?.contiguous()?;
        let vd = cache.1.index_select(&dg.slots, 0)?.reshape((n, m, kvh, d))?.transpose(1, 2)?.contiguous()?;
        let s = qd.matmul(&kd.transpose(2, 3)?)?; // [n, kvh, g, m]
        let p = probs(s, masks.decode.as_ref().unwrap(), c)?;
        outs.push(p.matmul(&vd)?.reshape((n, c.n_heads * d))?);
    }
    for (ps, mask) in b.prefill.iter().zip(&masks.prefill) {
        let (l, ctx) = (ps.q_len, ps.ctx);
        let qi = q.narrow(0, ps.q_start, l)?.reshape((l, kvh, g, d))?.permute((1, 0, 2, 3))?.reshape((kvh, l * g, d))?;
        let ki = cache.0.index_select(&ps.slots, 0)?.reshape((ctx, kvh, d))?.transpose(0, 1)?.contiguous()?;
        let vi = cache.1.index_select(&ps.slots, 0)?.reshape((ctx, kvh, d))?.transpose(0, 1)?.contiguous()?;
        let s = qi.matmul(&ki.transpose(1, 2)?)?.reshape((kvh, l, g, ctx))?;
        let p = probs(s, mask, c)?.reshape((kvh, l * g, ctx))?;
        let o = p.matmul(&vi)?.reshape((kvh, l, g, d))?.permute((1, 0, 2, 3))?.reshape((l, c.n_heads * d))?;
        outs.push(o);
    }
    let out = if outs.len() == 1 { outs.pop().unwrap() } else { Tensor::cat(&outs, 0)? };
    Ok(match &b.perm {
        Some(p) => out.index_select(p, 0)?,
        None => out,
    })
}

#[derive(Clone, Copy, Debug)]
pub enum Act {
    Silu,
    GeluTanh,
}

impl Act {
    pub fn parse(s: &str) -> Result<Self> {
        Ok(match s {
            "silu" | "swish" => Act::Silu,
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" => Act::GeluTanh,
            o => anyhow::bail!("activation {o} not supported"),
        })
    }
    pub fn apply(self, x: &Tensor) -> Result<Tensor> {
        Ok(match self {
            Act::Silu => x.silu()?,
            Act::GeluTanh => x.gelu()?,
        })
    }
}

/// Gated MLP (`down(act(gate) * up)`), gate and up fused into one matmul.
pub struct GatedMlp {
    gate_up: Linear,
    down: Linear,
    inter: usize,
    act: Act,
}

impl GatedMlp {
    pub fn load(wts: &Weights, prefix: &str, inter: usize, act: Act, bias: bool) -> Result<Self> {
        Ok(Self {
            gate_up: Linear::fused(wts, &[format!("{prefix}.gate_proj"), format!("{prefix}.up_proj")], bias)?,
            down: Linear::load(wts, &format!("{prefix}.down_proj"), bias)?,
            inter,
            act,
        })
    }
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gu = self.gate_up.forward(x)?;
        if matches!(self.act, Act::Silu) && crate::kernels::fused_rope_silu(&gu) {
            return self.down.forward(&crate::kernels::silu_mul(&gu)?);
        }
        let g = self.act.apply(&gu.narrow(1, 0, self.inter)?)?;
        let u = gu.narrow(1, self.inter, self.inter)?;
        self.down.forward(&(g * u)?)
    }
}

/// Final projection on the rows that need logits; returns f32 `[n, vocab]`.
pub fn lm_head(h: &Tensor, w: &Tensor) -> Result<Tensor> {
    Ok(h.matmul(&w.t()?)?.to_dtype(DType::F32)?)
}
