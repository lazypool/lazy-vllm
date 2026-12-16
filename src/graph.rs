//! CUDA-graph decode, after nano-vllm's `capture_cudagraph` / `run_model`:
//! for each batch-size bucket the decode forward (embedding .. lm_head) is
//! captured once over fixed-address input tensors and replayed every step.
//! Rows past the live batch are padding: they write to a reserved trash KV
//! block and attend only to it; their logits are dropped.
use crate::batch::BatchInput;
use crate::kernels::PagedDecode;
use crate::kv::KvCache;
use crate::models::ModelAdapter;
use anyhow::{Result, bail};
use candle_core::{DType, Device, Tensor};
#[cfg(feature = "cuda")]
use std::collections::BTreeMap;

/// One decode row: input token at position `pos`, with the sequence's KV blocks.
pub struct Row<'a> {
    pub token: u32,
    pub pos: usize,
    pub blocks: &'a [u32],
}

#[cfg(feature = "cuda")]
struct Captured {
    /// Graph-owned `[bucket, vocab]` f32 logits; declared first so it drops before the graph.
    logits: Tensor,
    graph: candle_core::cuda_backend::cudarc::driver::CudaGraph,
}

// The engine (and its graphs) moves to the server's engine thread once and is
// only used there; cudarc binds the context on every launch.
#[cfg(feature = "cuda")]
unsafe impl Send for Captured {}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub struct DecodeGraphs {
    buckets: Vec<usize>,
    block_size: usize,
    trash_block: u32,
    /// Block-table capacity per row.
    cap_blocks: usize,
    tokens: Tensor,
    positions: Tensor,
    slots: Tensor,
    rows: Tensor,
    block_tables: Tensor,
    ctx_lens: Tensor,
    stride: Tensor,
    #[cfg(feature = "cuda")]
    graphs: BTreeMap<usize, Captured>,
    pub captures: usize,
    pub replays: usize,
    pub kv_kernel: bool,
}

#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
impl DecodeGraphs {
    /// `trash_block` must be a KV block outside the allocator's range.
    pub fn new(max_seqs: usize, max_pos: usize, block_size: usize, trash_block: u32, pool_blocks: usize, dev: &Device) -> Result<Self> {
        let buckets: Vec<usize> = [1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64].into_iter().filter(|&b| b <= max_seqs).collect();
        let max_bs = *buckets.last().unwrap();
        let cap_blocks = max_pos.div_ceil(block_size).min(pool_blocks).max(1);
        let z = |n: usize| Tensor::zeros(n, DType::U32, dev);
        Ok(Self {
            buckets,
            block_size,
            trash_block,
            cap_blocks,
            tokens: z(max_bs)?,
            positions: z(max_bs)?,
            slots: z(max_bs)?,
            rows: Tensor::arange(0u32, max_bs as u32, dev)?,
            block_tables: z(max_bs * cap_blocks)?,
            ctx_lens: z(max_bs)?,
            stride: z(1)?,
            #[cfg(feature = "cuda")]
            graphs: BTreeMap::new(),
            captures: 0,
            replays: 0,
            kv_kernel: false,
        })
    }

    pub fn max_batch(&self) -> usize {
        *self.buckets.last().unwrap()
    }

    fn input(&self, b: usize) -> Result<BatchInput> {
        let paged = PagedDecode { block_tables: self.block_tables.clone(), ctx_lens: self.ctx_lens.narrow(0, 0, b)?, stride: self.stride.clone(), block_size: self.block_size };
        let mut x = BatchInput::paged_decode(self.tokens.narrow(0, 0, b)?, self.positions.narrow(0, 0, b)?, self.slots.narrow(0, 0, b)?, self.rows.narrow(0, 0, b)?, paged)?;
        x.kv_kernel = self.kv_kernel;
        Ok(x)
    }

    /// Write `rows` (padded to bucket `b`) into the static input tensors.
    fn upload(&self, rows: &[Row], b: usize) -> Result<()> {
        let bs = self.block_size;
        let trash_slot = self.trash_block * bs as u32;
        let w = rows.iter().map(|r| (r.pos + 1).div_ceil(bs)).max().unwrap_or(1).max(1);
        if w > self.cap_blocks {
            bail!("block table row of {w} exceeds capacity {}", self.cap_blocks);
        }
        let (mut tok, mut pos, mut slot, mut ctx) = (vec![0u32; b], vec![0u32; b], vec![trash_slot; b], vec![1u32; b]);
        let mut bt = vec![self.trash_block; b * w];
        for (i, r) in rows.iter().enumerate() {
            tok[i] = r.token;
            pos[i] = r.pos as u32;
            slot[i] = r.blocks[r.pos / bs] * bs as u32 + (r.pos % bs) as u32;
            ctx[i] = r.pos as u32 + 1;
            let nb = (r.pos + 1).div_ceil(bs);
            bt[i * w..i * w + nb].copy_from_slice(&r.blocks[..nb]);
        }
        for (t, h) in [(&self.tokens, &tok), (&self.positions, &pos), (&self.slots, &slot), (&self.ctx_lens, &ctx), (&self.block_tables, &bt), (&self.stride, &vec![w as u32])] {
            htod(t, h)?;
        }
        Ok(())
    }

    /// Run one decode step for `rows` through the captured graph of the
    /// smallest fitting bucket (capturing it first if needed). Returns f32
    /// logits `[rows.len(), vocab]`, valid until the next call.
    #[cfg(feature = "cuda")]
    pub fn run(&mut self, model: &dyn ModelAdapter, kv: &KvCache, rows: &[Row]) -> Result<Tensor> {
        let n = rows.len();
        let Some(&b) = self.buckets.iter().find(|&&b| b >= n) else { bail!("decode batch {n} exceeds graph buckets") };
        if !self.graphs.contains_key(&b) {
            self.capture(model, kv, b)?;
        }
        self.upload(rows, b)?;
        self.replays += 1;
        let c = &self.graphs[&b];
        c.graph.launch()?;
        Ok(c.logits.narrow(0, 0, n)?)
    }

    /// Capture every bucket now, so no decode step stalls on a first capture.
    #[cfg(feature = "cuda")]
    pub fn capture_all(&mut self, model: &dyn ModelAdapter, kv: &KvCache) -> Result<()> {
        for b in self.buckets.clone() {
            if !self.graphs.contains_key(&b) {
                self.capture(model, kv, b)?;
            }
        }
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn capture_all(&mut self, _: &dyn ModelAdapter, _: &KvCache) -> Result<()> {
        bail!("CUDA graphs need the cuda feature")
    }

    #[cfg(feature = "cuda")]
    fn capture(&mut self, model: &dyn ModelAdapter, kv: &KvCache, b: usize) -> Result<()> {
        use candle_core::cuda_backend::cudarc::driver::sys;
        let Device::Cuda(dev) = self.tokens.device() else { bail!("CUDA graphs need a CUDA device") };
        // Padding-only inputs: every row writes and reads the trash block.
        self.upload(&[], b)?;
        let input = self.input(b)?;
        // Kernel-parameter uploads must be served from candle's cache while
        // capturing; one eager pass with the cache on fills it (and loads modules).
        let _cache = dev.enable_cuda_graph_htod_cache();
        drop(model.forward(&input, kv)?);
        self.tokens.device().synchronize()?;
        let stream = dev.cuda_stream();
        stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
        let logits = model.forward(&input, kv);
        let graph = stream.end_capture(sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH);
        let (logits, graph) = (logits?, graph?);
        let Some(graph) = graph else { bail!("empty CUDA graph") };
        graph.upload()?;
        self.graphs.insert(b, Captured { logits, graph });
        self.captures += 1;
        Ok(())
    }

    #[cfg(not(feature = "cuda"))]
    pub fn run(&mut self, _: &dyn ModelAdapter, _: &KvCache, _: &[Row]) -> Result<Tensor> {
        bail!("CUDA graphs need the cuda feature")
    }
}

/// Copy host `u32`s into the start of a device tensor without reallocating it.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn htod(t: &Tensor, h: &[u32]) -> Result<()> {
    if h.len() > t.elem_count() {
        bail!("htod: {} values into a tensor of {}", h.len(), t.elem_count());
    }
    #[cfg(feature = "cuda")]
    {
        use candle_core::Storage;
        use candle_core::cuda_backend::cudarc::driver::{DevicePtr, result};
        let (s, l) = t.storage_and_layout();
        let Storage::Cuda(cs) = &*s else { bail!("htod: not a CUDA tensor") };
        let stream = cs.device.cuda_stream();
        let sl = cs.as_cuda_slice::<u32>()?;
        let (ptr, _sync) = sl.device_ptr(&stream);
        // Pageable source: the driver stages it before returning, so `h` may be dropped.
        unsafe { result::memcpy_htod_async(ptr + (l.start_offset() * 4) as u64, h, stream.cu_stream()) }?;
        Ok(())
    }
    #[cfg(not(feature = "cuda"))]
    bail!("htod needs the cuda feature")
}
