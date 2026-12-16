//! Flattened varlen batch: token ids, per-token position ids, KV write slots,
//! and attention metadata (per-sequence context slots + masks per window size).
use anyhow::Result;
use candle_core::{Device, Tensor};

/// One sequence's share of a step, produced by the scheduler.
pub struct SeqWork<'a> {
    /// Tokens to compute this step (positions `start .. start + len`).
    pub tokens: &'a [u32],
    pub start: usize,
    pub blocks: &'a [u32],
    /// Whether this chunk ends at the sequence tail (logits are needed).
    pub need_logits: bool,
}

pub struct DecodeGroup {
    /// Row of each decode sequence in the flattened token stream.
    pub rows: Tensor,
    /// Padded context slots `[n * max_ctx]`.
    pub slots: Tensor,
    pub n: usize,
    pub max_ctx: usize,
    ctx: Vec<usize>,
}

pub struct PrefillSeq {
    pub q_start: usize,
    pub q_len: usize,
    pub slots: Tensor,
    pub ctx: usize,
}

pub struct Masks {
    pub window: Option<usize>,
    /// `[n, 1, 1, max_ctx]` additive f32.
    pub decode: Option<Tensor>,
    /// `[q_len, 1, ctx]` additive f32 per prefill sequence.
    pub prefill: Vec<Tensor>,
}

pub struct BatchInput {
    pub device: Device,
    pub n_tokens: usize,
    pub tokens: Tensor,
    pub positions: Tensor,
    /// KV write slot per token `[T]` u32.
    pub write_slots: Tensor,
    pub logits_rows: Tensor,
    pub n_logits: usize,
    pub decode: Option<DecodeGroup>,
    pub prefill: Vec<PrefillSeq>,
    /// Permutation mapping `cat(decode rows, prefill rows)` back to token order.
    pub perm: Option<Tensor>,
    pub masks: Vec<Masks>,
    /// All rows are single-token decodes attended by the paged kernel
    /// (CUDA-graph path); `decode`, `prefill` and `masks` are then empty.
    pub paged: Option<crate::kernels::PagedDecode>,
    /// Write K/V with the kv-write kernel instead of `scatter_set` (CUDA only).
    pub kv_kernel: bool,
}

fn slots_of(blocks: &[u32], bs: usize, upto: usize) -> Vec<u32> {
    (0..upto).map(|p| blocks[p / bs] * bs as u32 + (p % bs) as u32).collect()
}

/// Additive mask row for a query at position `p` over keys `0..len`.
fn mask_row(out: &mut Vec<f32>, p: usize, len: usize, window: Option<usize>) {
    for j in 0..len {
        let ok = j <= p && window.is_none_or(|w| p - j < w);
        out.push(if ok { 0.0 } else { f32::NEG_INFINITY });
    }
}

impl BatchInput {
    pub fn build(work: &[SeqWork], block_size: usize, windows: &[Option<usize>], dev: &Device) -> Result<Self> {
        let mut toks = Vec::new();
        let mut pos = Vec::new();
        let mut slots = Vec::new();
        let mut logit_rows = Vec::new();
        let (mut d_rows, mut d_ctx, mut d_blocks) = (Vec::new(), Vec::new(), Vec::new());
        let mut pre = Vec::new();
        for w in work {
            let q0 = toks.len();
            let ctx = w.start + w.tokens.len();
            toks.extend_from_slice(w.tokens);
            pos.extend((w.start..ctx).map(|p| p as u32));
            slots.extend_from_slice(&slots_of(w.blocks, block_size, ctx)[w.start..]);
            if w.need_logits {
                logit_rows.push((toks.len() - 1) as u32);
            }
            if w.tokens.len() == 1 {
                d_rows.push(q0 as u32);
                d_ctx.push(ctx);
                d_blocks.push(w.blocks);
            } else {
                pre.push((q0, w.tokens.len(), ctx, slots_of(w.blocks, block_size, ctx)));
            }
        }
        let t = |v: &[u32]| Tensor::from_slice(v, v.len(), dev);
        let n = toks.len();
        let decode = if d_rows.is_empty() {
            None
        } else {
            let max_ctx = *d_ctx.iter().max().unwrap();
            let mut s = Vec::with_capacity(d_rows.len() * max_ctx);
            for (b, &c) in d_blocks.iter().zip(&d_ctx) {
                let mut v = slots_of(b, block_size, c);
                v.resize(max_ctx, v[0]); // padded keys are masked out
                s.extend(v);
            }
            Some(DecodeGroup { rows: t(&d_rows)?, slots: t(&s)?, n: d_rows.len(), max_ctx, ctx: d_ctx })
        };
        let prefill = pre
            .iter()
            .map(|(q0, ql, ctx, s)| Ok(PrefillSeq { q_start: *q0, q_len: *ql, slots: t(s)?, ctx: *ctx }))
            .collect::<Result<Vec<_>>>()?;
        // Rows in cat(decode, prefill...) order -> original token row.
        let mut order: Vec<u32> = d_rows.clone();
        for (q0, ql, _, _) in &pre {
            order.extend((*q0..q0 + ql).map(|x| x as u32));
        }
        let perm = if order.iter().enumerate().all(|(i, &r)| i as u32 == r) {
            None
        } else {
            let mut inv = vec![0u32; n];
            for (i, &r) in order.iter().enumerate() {
                inv[r as usize] = i as u32;
            }
            Some(t(&inv)?)
        };
        let mut wins: Vec<Option<usize>> = windows.to_vec();
        wins.sort();
        wins.dedup();
        let masks = wins
            .into_iter()
            .map(|win| {
                let decode = match &decode {
                    Some(d) => {
                        let mut m = Vec::with_capacity(d.n * d.max_ctx);
                        for &c in &d.ctx {
                            let before = m.len();
                            mask_row(&mut m, c - 1, c, win);
                            m.resize(before + d.max_ctx, f32::NEG_INFINITY);
                        }
                        Some(Tensor::from_vec(m, (d.n, 1, 1, d.max_ctx), dev)?)
                    }
                    None => None,
                };
                let prefill = pre
                    .iter()
                    .map(|(_, ql, ctx, _)| {
                        let mut m = Vec::with_capacity(ql * ctx);
                        for p in ctx - ql..*ctx {
                            mask_row(&mut m, p, *ctx, win);
                        }
                        Ok(Tensor::from_vec(m, (*ql, 1, *ctx), dev)?)
                    })
                    .collect::<Result<Vec<_>>>()?;
                Ok(Masks { window: win, decode, prefill })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            device: dev.clone(),
            n_tokens: n,
            tokens: t(&toks)?,
            positions: t(&pos)?,
            write_slots: t(&slots)?,
            n_logits: logit_rows.len(),
            logits_rows: t(&logit_rows)?,
            decode,
            prefill,
            perm,
            masks,
            paged: None,
            kv_kernel: false,
        })
    }

    /// Decode-only batch over caller-owned device tensors (fixed addresses for
    /// CUDA-graph capture/replay). Every row needs logits.
    pub fn paged_decode(tokens: Tensor, positions: Tensor, write_slots: Tensor, logits_rows: Tensor, paged: crate::kernels::PagedDecode) -> Result<Self> {
        let n = tokens.dim(0)?;
        Ok(Self {
            device: tokens.device().clone(),
            n_tokens: n,
            tokens,
            positions,
            write_slots,
            logits_rows,
            n_logits: n,
            decode: None,
            prefill: vec![],
            perm: None,
            masks: vec![],
            paged: Some(paged),
            kv_kernel: false,
        })
    }

    /// Scatter indices `[T, width]` for writing this step's K/V rows.
    pub fn write_index(&self, width: usize) -> Result<Tensor> {
        if self.kv_kernel {
            return Ok(self.write_slots.clone());
        }
        Ok(self.write_slots.reshape((self.n_tokens, 1))?.broadcast_as((self.n_tokens, width))?.contiguous()?)
    }

    pub fn masks_for(&self, window: Option<usize>) -> &Masks {
        self.masks.iter().find(|m| m.window == window).expect("mask for window not built")
    }
}
