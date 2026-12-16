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

/// Use the fused kernels in `kernels/ops.cu` where a layer has one (CUDA only).
/// Process-wide; set from `EngineConfig::fused_ops` when an engine is created.
pub static FUSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn fused(t: &Tensor) -> bool {
    t.device().is_cuda() && FUSED.load(std::sync::atomic::Ordering::Relaxed)
}

/// RoPE and SiLU-mul kernels; set from `EngineConfig::fused_rope_silu`.
pub static FUSED_ROPE_SILU: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);

pub fn fused_rope_silu(t: &Tensor) -> bool {
    t.device().is_cuda() && FUSED_ROPE_SILU.load(std::sync::atomic::Ordering::Relaxed)
}

/// RMSNorm over the last dim: f32 statistics, `w` either in `x`'s dtype
/// (normalised value rounded to it before the multiply) or f32.
pub fn rms_norm(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    Ok(x.contiguous()?.apply_op2_no_bwd(w, &RmsNorm { eps: eps as f32 })?)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct RmsNorm {
    eps: f32,
}

impl candle_core::CustomOp2 for RmsNorm {
    fn name(&self) -> &'static str {
        "rms-norm"
    }

    fn cpu_fwd(
        &self,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("rms-norm is CUDA-only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &candle_core::Layout,
        w: &candle_core::CudaStorage,
        wl: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::{CudaStorage, DType};
        const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ops.ptx"));
        let n = *xl.dims().last().unwrap();
        if !xl.is_contiguous() || !wl.is_contiguous() || wl.shape().elem_count() != n {
            candle_core::bail!("rms-norm: bad layouts {xl:?} {wl:?}");
        }
        let rows = xl.shape().elem_count() / n.max(1);
        let dev = x.device().clone();
        let stream = dev.cuda_stream();
        let cfg = LaunchConfig { grid_dim: (rows.max(1) as u32, 1, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        let (ni, inv_n) = (n as i32, (1.0 / n as f64) as f32);
        macro_rules! go {
            ($t:ty, $w:ty, $name:literal) => {{
                let xs = x.as_cuda_slice::<$t>()?.slice(xl.start_offset()..);
                let ws = w.as_cuda_slice::<$w>()?.slice(wl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$t>(rows * n) }?;
                if rows > 0 {
                    let f = dev.get_or_load_custom_func($name, "lv_ops", PTX)?;
                    let mut b = stream.launch_builder(&f);
                    b.arg(&mut out).arg(&xs).arg(&ws).arg(&ni).arg(&inv_n).arg(&self.eps);
                    unsafe { b.launch(cfg) }.w()?;
                }
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let out = match (x.dtype(), w.dtype()) {
            (DType::F32, DType::F32) => go!(f32, f32, "rms_norm_f32"),
            (DType::BF16, DType::BF16) => go!(half::bf16, half::bf16, "rms_norm_bf16"),
            (DType::BF16, DType::F32) => go!(half::bf16, f32, "rms_norm_bf16_f32w"),
            (a, b) => candle_core::bail!("rms-norm: dtypes {a:?}/{b:?} unsupported"),
        };
        Ok((out, xl.shape().clone()))
    }
}

/// NeoX RoPE of `x: [T, H, D]` with cos/sin tables `[max_pos, D/2]` indexed by `pos: [T]`.
pub fn rope(x: &Tensor, cos: &Tensor, sin: &Tensor, pos: &Tensor) -> Result<Tensor> {
    Ok(x.contiguous()?.apply_op3_no_bwd(cos, sin, &Rope { pos })?)
}

/// `silu(gu[:, :n]) * gu[:, n:]` for `gu: [T, 2n]`.
pub fn silu_mul(gu: &Tensor) -> Result<Tensor> {
    Ok(gu.contiguous()?.apply_op1_no_bwd(&SiluMul)?)
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
struct Rope<'a> {
    pos: &'a Tensor,
}

struct SiluMul;

impl candle_core::CustomOp3 for Rope<'_> {
    fn name(&self) -> &'static str {
        "rope"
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
        candle_core::bail!("rope is CUDA-only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        x: &candle_core::CudaStorage,
        xl: &candle_core::Layout,
        c: &candle_core::CudaStorage,
        cl: &candle_core::Layout,
        s: &candle_core::CudaStorage,
        sl: &candle_core::Layout,
    ) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::{CudaStorage, DType, Storage};
        const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ops.ptx"));
        let (t, h, d) = xl.shape().dims3()?;
        if !(xl.is_contiguous() && cl.is_contiguous() && sl.is_contiguous()) || cl.dims()[1] * 2 != d || d / 2 > 1024 {
            candle_core::bail!("rope: bad layouts {xl:?} {cl:?} {sl:?}");
        }
        let (pg, pl) = self.pos.storage_and_layout();
        let Storage::Cuda(ps) = &*pg else { candle_core::bail!("rope: positions not on cuda") };
        let pos = ps.as_cuda_slice::<u32>()?.slice(pl.start_offset()..);
        let dev = x.device().clone();
        let stream = dev.cuda_stream();
        let (hi, di) = (h as i32, d as i32);
        let cfg = LaunchConfig { grid_dim: (t.max(1) as u32, h as u32, 1), block_dim: (d as u32 / 2, 1, 1), shared_mem_bytes: 0 };
        macro_rules! go {
            ($ty:ty, $name:literal) => {{
                let xs = x.as_cuda_slice::<$ty>()?.slice(xl.start_offset()..);
                let cs = c.as_cuda_slice::<$ty>()?.slice(cl.start_offset()..);
                let ss = s.as_cuda_slice::<$ty>()?.slice(sl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$ty>(t * h * d) }?;
                if t > 0 {
                    let f = dev.get_or_load_custom_func($name, "lv_ops", PTX)?;
                    let mut b = stream.launch_builder(&f);
                    b.arg(&mut out).arg(&xs).arg(&cs).arg(&ss).arg(&pos).arg(&hi).arg(&di);
                    unsafe { b.launch(cfg) }.w()?;
                }
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let out = match x.dtype() {
            DType::F32 => go!(f32, "rope_f32"),
            DType::BF16 => go!(half::bf16, "rope_bf16"),
            dt => candle_core::bail!("rope: dtype {dt:?} unsupported"),
        };
        Ok((out, xl.shape().clone()))
    }
}

impl candle_core::CustomOp1 for SiluMul {
    fn name(&self) -> &'static str {
        "silu-mul"
    }

    fn cpu_fwd(&self, _: &candle_core::CpuStorage, _: &candle_core::Layout) -> candle_core::Result<(candle_core::CpuStorage, candle_core::Shape)> {
        candle_core::bail!("silu-mul is CUDA-only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(&self, g: &candle_core::CudaStorage, gl: &candle_core::Layout) -> candle_core::Result<(candle_core::CudaStorage, candle_core::Shape)> {
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::WrapErr;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::{CudaStorage, DType};
        const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ops.ptx"));
        let (t, n2) = gl.shape().dims2()?;
        if !gl.is_contiguous() || n2 % 2 != 0 {
            candle_core::bail!("silu-mul: bad layout {gl:?}");
        }
        let n = n2 / 2;
        let dev = g.device().clone();
        let stream = dev.cuda_stream();
        let ni = n as i32;
        let cfg = LaunchConfig { grid_dim: (n.div_ceil(256) as u32, t.max(1) as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        macro_rules! go {
            ($ty:ty, $name:literal) => {{
                let gs = g.as_cuda_slice::<$ty>()?.slice(gl.start_offset()..);
                let mut out = unsafe { dev.alloc::<$ty>(t * n) }?;
                if t > 0 {
                    let f = dev.get_or_load_custom_func($name, "lv_ops", PTX)?;
                    let mut b = stream.launch_builder(&f);
                    b.arg(&mut out).arg(&gs).arg(&ni);
                    unsafe { b.launch(cfg) }.w()?;
                }
                CudaStorage::wrap_cuda_slice(out, dev.clone())
            }};
        }
        let out = match g.dtype() {
            DType::F32 => go!(f32, "silu_mul_f32"),
            DType::BF16 => go!(half::bf16, "silu_mul_bf16"),
            dt => candle_core::bail!("silu-mul: dtype {dt:?} unsupported"),
        };
        Ok((out, (t, n).into()))
    }
}

/// `cache[slots[t]] = src[t]` in place. `cache: [n_slots, W]`, `src: [T, ..]` with
/// `W` contiguous elements per row, `slots: [T]` u32.
pub fn kv_write(cache: &Tensor, src: &Tensor, slots: &Tensor) -> Result<()> {
    let t = src.dim(0)?;
    let src = src.reshape((t, ()))?;
    Ok(cache.inplace_op3(&src, slots, &KvWrite)?)
}

struct KvWrite;

impl candle_core::InplaceOp3 for KvWrite {
    fn name(&self) -> &'static str {
        "kv-write"
    }

    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> candle_core::Result<()> {
        candle_core::bail!("kv-write is CUDA-only")
    }

    #[cfg(feature = "cuda")]
    fn cuda_fwd(
        &self,
        c: &mut candle_core::CudaStorage,
        cl: &candle_core::Layout,
        s: &candle_core::CudaStorage,
        sl: &candle_core::Layout,
        i: &candle_core::CudaStorage,
        il: &candle_core::Layout,
    ) -> candle_core::Result<()> {
        use candle_core::DType;
        use candle_core::backend::BackendStorage;
        use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
        use candle_core::cuda_backend::WrapErr;
        const PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/ops.ptx"));
        let (t, w) = sl.shape().dims2()?;
        let (_, cw) = cl.shape().dims2()?;
        if !cl.is_contiguous() || !il.is_contiguous() || sl.stride()[1] != 1 || cw != w {
            candle_core::bail!("kv-write: bad layouts {cl:?} {sl:?} {il:?}");
        }
        if t == 0 {
            return Ok(());
        }
        let ld = sl.stride()[0] as i64;
        let wi = w as i32;
        let dev = s.device().clone();
        let stream = dev.cuda_stream();
        let slots = i.as_cuda_slice::<u32>()?.slice(il.start_offset()..);
        let cfg = LaunchConfig { grid_dim: (w.div_ceil(256) as u32, t as u32, 1), block_dim: (256, 1, 1), shared_mem_bytes: 0 };
        macro_rules! go {
            ($ty:ty, $name:literal) => {{
                let src = s.as_cuda_slice::<$ty>()?.slice(sl.start_offset()..);
                let dst = c.as_cuda_slice_mut::<$ty>()?;
                let mut dst = dst.slice_mut(cl.start_offset()..);
                let f = dev.get_or_load_custom_func($name, "lv_ops", PTX)?;
                let mut b = stream.launch_builder(&f);
                b.arg(&mut dst).arg(&src).arg(&slots).arg(&wi).arg(&ld);
                unsafe { b.launch(cfg) }.w()?;
            }};
        }
        match s.dtype() {
            DType::F32 => go!(f32, "kv_write_f32"),
            DType::BF16 => go!(half::bf16, "kv_write_bf16"),
            dt => candle_core::bail!("kv-write: dtype {dt:?} unsupported"),
        }
        Ok(())
    }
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
