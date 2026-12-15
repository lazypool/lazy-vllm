//! Paged decode attention (kernels/paged_decode.cu) as a candle op. Block
//! tables, context lengths and the table stride live in device tensors, so the
//! launch has the same arguments every step and can be captured in a CUDA graph.
use crate::layers::AttnCfg;
use anyhow::Result;
use candle_core::Tensor;

pub struct PagedDecode {
    /// `[n, stride]` u32 block ids (row stride read from `stride`).
    pub block_tables: Tensor,
    /// `[n]` u32 context length per sequence (query is the last position).
    pub ctx_lens: Tensor,
    /// `[1]` u32 row stride of `block_tables`.
    pub stride: Tensor,
    pub block_size: usize,
}

/// `q: [T, H, D]`, caches `[slots, KVH*D]` -> `[T, H*D]`.
pub fn paged_decode(q: &Tensor, kc: &Tensor, vc: &Tensor, p: &PagedDecode, c: &AttnCfg) -> Result<Tensor> {
    let op = Op { p, h: c.n_heads, kvh: c.n_kv, d: c.head_dim, scale: c.scale as f32, softcap: c.softcap.unwrap_or(0.0) as f32, window: c.window.map_or(0, |w| w as i32) };
    Ok(q.contiguous()?.apply_op3_no_bwd(kc, vc, &op)?)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct Op<'a> {
    p: &'a PagedDecode,
    h: usize,
    kvh: usize,
    d: usize,
    scale: f32,
    softcap: f32,
    window: i32,
}

impl candle_core::CustomOp3 for Op<'_> {
    fn name(&self) -> &'static str {
        "paged-decode"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("paged-decode is CUDA-only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        q: &candle_core::CudaStorage,
        ql: &candle_core::Layout,
        k: &candle_core::CudaStorage,
        kl: &candle_core::Layout,
        v: &candle_core::CudaStorage,
        vl: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        use candle_core::{CudaStorage, DType, Storage};
        const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/paged_decode.ptx"));
        if !(ql.is_contiguous() && kl.is_contiguous() && vl.is_contiguous()) {
            candle_core::bail!("paged-decode: inputs must be contiguous");
        }
        if self.d > 256 || self.h % self.kvh != 0 {
            candle_core::bail!("paged-decode: head_dim {} / heads {}:{} unsupported", self.d, self.h, self.kvh);
        }
        let (t, _, _) = ql.shape().dims3()?;
        let dev = q.device().clone();
        let guards = [&self.p.block_tables, &self.p.ctx_lens, &self.p.stride].map(|x| x.storage_and_layout());
        let mut views = vec![];
        for (s, l) in &guards {
            let Storage::Cuda(s) = &**s else { candle_core::bail!("paged-decode: metadata not on cuda") };
            if !l.is_contiguous() {
                candle_core::bail!("paged-decode: metadata must be contiguous");
            }
            views.push(s.as_cuda_slice::<u32>()?.slice(l.start_offset()..));
        }
        let (bt, ctx, stride) = (&views[0], &views[1], &views[2]);
        let cfg = LaunchConfig { grid_dim: (self.h as u32, t as u32, 1), block_dim: (128, 1, 1), shared_mem_bytes: 0 };
        let (h, kvh, d, bs) = (self.h as i32, self.kvh as i32, self.d as i32, self.p.block_size as i32);
        let n = t * self.h * self.d;
        let func = |name| dev.get_or_load_custom_func(name, "lv_paged_decode", PTX);
        let stream = dev.cuda_stream();
        macro_rules! go {
            ($ty:ty, $name:literal) => {{
                let qs = q.as_cuda_slice::<$ty>()?.slice(ql.start_offset()..);
                let ks = k.as_cuda_slice::<$ty>()?.slice(kl.start_offset()..);
                let vs = v.as_cuda_slice::<$ty>()?.slice(vl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$ty>(n) }?;
                let f = func($name)?;
                let mut b = stream.launch_builder(&f);
                b.arg(&mut out).arg(&qs).arg(&ks).arg(&vs).arg(bt).arg(ctx).arg(stride);
                b.arg(&h).arg(&kvh).arg(&d).arg(&bs).arg(&self.scale).arg(&self.softcap).arg(&self.window);
                unsafe { b.launch(cfg) }.w()?;
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let out = match q.dtype() {
            DType::F32 => go!(f32, "paged_decode_f32"),
            DType::BF16 => go!(half::bf16, "paged_decode_bf16"),
            dt => candle_core::bail!("paged-decode: dtype {dt:?} unsupported"),
        };
        Ok((out, (t, self.h * self.d).into()))
    }
}
