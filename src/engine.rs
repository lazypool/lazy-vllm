//! Engine: model registry (lazy load, LRU eviction under a byte budget) and
//! the step loop (schedule -> build batch -> forward -> sample -> commit).
use crate::batch::{BatchInput, SeqWork};
use crate::kv::{BlockPool, KvCache};
use crate::models::{self, ModelAdapter};
use crate::sampler::SamplingParams;
use crate::scheduler::{Finished, Request, SchedConfig, Scheduler, StepEvent, StepOut};
use anyhow::{Result, bail};
use candle_core::{DType, Device};
use std::path::PathBuf;

#[derive(Clone, Debug)]
pub struct EngineConfig {
    pub device: Device,
    pub dtype: DType,
    pub block_size: usize,
    pub max_batch_tokens: usize,
    pub max_seqs: usize,
    /// Total bytes for weights + KV across all loaded models.
    pub mem_budget: usize,
    /// Upper bound on one model's KV pool.
    pub max_kv_bytes: usize,
    /// Smallest KV pool a model may be loaded with.
    pub min_kv_blocks: usize,
    /// Force an exact pool size (tests).
    pub kv_blocks: Option<usize>,
    pub prefix_caching: bool,
    /// Argmax on the device for all-greedy steps (transfers n ids instead of
    /// n x vocab logits). Kept after an A/B test.
    pub gpu_argmax: bool,
    /// Replay pure-decode steps from captured CUDA graphs (nano-vllm style).
    /// Kept after an A/B test (decode step 0.654x Llama-3.2-1B, 0.450x Gemma3).
    pub cuda_graph: bool,
    /// Write K/V with one indexed-copy kernel per cache instead of candle's
    /// `scatter_set` (which loops over tokens inside each thread). CUDA only.
    pub kv_kernel: bool,
    /// Capture every decode-graph bucket when a model loads instead of on first use.
    pub capture_at_load: bool,
    /// Fused CUDA RMSNorm (process-wide, see `kernels::FUSED`).
    pub fused_ops: bool,
    /// Fused CUDA RoPE and SiLU-mul (process-wide, see `kernels::FUSED_ROPE_SILU`).
    pub fused_rope_silu: bool,
    pub max_waiting: usize,
}

impl EngineConfig {
    pub fn new(device: Device, dtype: DType) -> Self {
        Self {
            device,
            dtype,
            block_size: 16,
            max_batch_tokens: 512,
            max_seqs: 64,
            mem_budget: 20 << 30,
            max_kv_bytes: 4 << 30,
            min_kv_blocks: 64,
            kv_blocks: None,
            prefix_caching: true,
            gpu_argmax: true,
            cuda_graph: true,
            kv_kernel: true,
            capture_at_load: true,
            fused_ops: true,
            fused_rope_silu: true,
            max_waiting: 256,
        }
    }
}

pub struct Loaded {
    pub model: Box<dyn ModelAdapter>,
    pub kv: KvCache,
    pub pool: BlockPool,
    pub bytes: usize,
    pub last_used: u64,
    /// Captured lazily on the first graph-eligible step.
    pub graphs: Option<crate::graph::DecodeGraphs>,
}

pub struct Entry {
    pub name: String,
    pub path: PathBuf,
    pub weight_bytes: usize,
    /// config.json keys replaced at load (tests: window / rope overrides).
    pub overrides: serde_json::Value,
    pub sched: Scheduler,
    pub loaded: Option<Loaded>,
    pub tokenizer: Option<tokenizers::Tokenizer>,
}

#[derive(Debug, Clone)]
pub struct QueueFull {
    pub model: String,
    pub limit: usize,
}

impl std::fmt::Display for QueueFull {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        write!(f, "queue for model {} is full ({} waiting)", self.model, self.limit)
    }
}

impl std::error::Error for QueueFull {}

#[derive(Default, Debug, Clone, Copy)]
pub struct EngineStats {
    pub steps: u64,
    pub loads: u64,
    pub evictions: u64,
}

pub struct Engine {
    pub cfg: EngineConfig,
    pub entries: Vec<Entry>,
    next_id: u64,
    clock: u64,
    rr: usize,
    /// A model that has work but could not be loaded; others stop admitting until it loads.
    want_load: Option<usize>,
    pub stats: EngineStats,
}

impl Engine {
    pub fn new(cfg: EngineConfig) -> Self {
        crate::kernels::FUSED.store(cfg.fused_ops, std::sync::atomic::Ordering::Relaxed);
        crate::kernels::FUSED_ROPE_SILU.store(cfg.fused_rope_silu, std::sync::atomic::Ordering::Relaxed);
        Self { cfg, entries: vec![], next_id: 0, clock: 0, rr: 0, want_load: None, stats: EngineStats::default() }
    }

    /// Register a model directory under `name`; weights load lazily on first use.
    pub fn register(&mut self, name: &str, path: impl Into<PathBuf>) -> Result<()> {
        self.register_with(name, path, serde_json::Value::Null)
    }

    pub fn register_with(&mut self, name: &str, path: impl Into<PathBuf>, overrides: serde_json::Value) -> Result<()> {
        let path = path.into();
        models::peek_spec(&path, &overrides)?; // fail fast on unsupported configs
        let weight_bytes = crate::weights::estimate_bytes(&path, self.cfg.dtype)?;
        if weight_bytes > self.cfg.mem_budget {
            bail!("model {name} ({weight_bytes} B) exceeds the memory budget");
        }
        let sc = SchedConfig { block_size: self.cfg.block_size, max_batch_tokens: self.cfg.max_batch_tokens, max_seqs: self.cfg.max_seqs, prefix_caching: self.cfg.prefix_caching };
        self.entries.push(Entry { name: name.into(), path, weight_bytes, overrides, sched: Scheduler::new(sc), loaded: None, tokenizer: None });
        Ok(())
    }

    fn entry_idx(&self, name: &str) -> Result<usize> {
        self.entries.iter().position(|e| e.name == name).ok_or_else(|| anyhow::anyhow!("unknown model {name}"))
    }

    pub fn add(&mut self, model: &str, prompt: Vec<u32>, params: SamplingParams) -> Result<u64> {
        let idx = self.entry_idx(model)?;
        if prompt.is_empty() || params.max_new_tokens == 0 {
            bail!("empty prompt or max_new_tokens == 0");
        }
        if self.entries[idx].sched.waiting.len() >= self.cfg.max_waiting {
            return Err(QueueFull { model: model.to_string(), limit: self.cfg.max_waiting }.into());
        }
        if !params.stop_strings.is_empty() && self.entries[idx].tokenizer.is_none() {
            let p = self.entries[idx].path.join("tokenizer.json");
            let t = tokenizers::Tokenizer::from_file(&p).map_err(|e| anyhow::anyhow!("stop strings need {}: {e}", p.display()))?;
            self.entries[idx].tokenizer = Some(t);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.entries[idx].sched.waiting.push_back(Request::new(id, prompt, params));
        Ok(id)
    }

    pub fn cancel(&mut self, id: u64) -> bool {
        self.entries.iter_mut().any(|e| e.sched.cancel(id))
    }

    pub fn has_work(&self) -> bool {
        self.entries.iter().any(|e| e.sched.has_work() || !e.sched.aborted.is_empty())
    }

    pub fn num_waiting(&self) -> usize {
        self.entries.iter().map(|e| e.sched.waiting.len()).sum()
    }

    pub fn num_running(&self) -> usize {
        self.entries.iter().map(|e| e.sched.running.len()).sum()
    }

    pub fn loaded_bytes(&self) -> usize {
        self.entries.iter().filter_map(|e| e.loaded.as_ref().map(|l| l.bytes)).sum()
    }

    pub fn is_loaded(&self, name: &str) -> bool {
        self.entry_idx(name).is_ok_and(|i| self.entries[i].loaded.is_some())
    }

    /// Load model `idx`, evicting least-recently-used idle models if needed.
    fn ensure_loaded(&mut self, idx: usize) -> Result<bool> {
        if self.entries[idx].loaded.is_some() {
            return Ok(true);
        }
        let dt = self.cfg.dtype;
        let wb = self.entries[idx].weight_bytes;
        // Block bytes need the model's KV shape; read it from config without loading weights.
        let spec = models::peek_spec(&self.entries[idx].path, &self.entries[idx].overrides)?;
        let block_bytes = KvCache::bytes(spec.n_layers, self.cfg.block_size, spec.kv_width(), dt);
        // +1: a reserved trash block (padding rows of CUDA-graph decode write there).
        let min_need = wb + block_bytes * (self.cfg.kv_blocks.unwrap_or(self.cfg.min_kv_blocks) + 1);
        while self.loaded_bytes() + min_need > self.cfg.mem_budget {
            let victim = self
                .entries
                .iter()
                .enumerate()
                .filter(|(i, e)| *i != idx && e.sched.running.is_empty())
                .filter_map(|(i, e)| e.loaded.as_ref().map(|l| (l.last_used, i)))
                .min();
            let Some((_, v)) = victim else { return Ok(false) };
            self.entries[v].loaded = None;
            self.entries[v].sched.stats.evictions += 1;
            self.stats.evictions += 1;
        }
        let free = self.cfg.mem_budget - self.loaded_bytes() - wb;
        let n_blocks = self.cfg.kv_blocks.unwrap_or_else(|| (free.min(self.cfg.max_kv_bytes) / block_bytes).saturating_sub(1).max(self.cfg.min_kv_blocks));
        let e = &mut self.entries[idx];
        let model = models::load(&e.path, &e.overrides, dt, &self.cfg.device)?;
        let s = model.spec();
        let kv = KvCache::new(s.n_layers, (n_blocks + 1) * self.cfg.block_size, s.kv_width(), dt, &self.cfg.device)?;
        let graphs = if self.cfg.cuda_graph && self.cfg.capture_at_load && self.cfg.device.is_cuda() {
            let mut g = crate::graph::DecodeGraphs::new(self.cfg.max_seqs, s.max_pos, self.cfg.block_size, n_blocks as u32, n_blocks, &self.cfg.device)?;
            g.kv_kernel = self.cfg.kv_kernel;
            g.capture_all(model.as_ref(), &kv)?;
            Some(g)
        } else {
            None
        };
        e.loaded = Some(Loaded { model, kv, pool: BlockPool::new(n_blocks, self.cfg.block_size), bytes: wb + (n_blocks + 1) * block_bytes, last_used: self.clock, graphs });
        e.sched.stats.loads += 1;
        self.stats.loads += 1;
        Ok(true)
    }

    /// Run one engine step for one model. Returns requests that finished.
    pub fn step(&mut self) -> Result<Vec<Finished>> {
        Ok(self
            .step_events()?
            .into_iter()
            .filter_map(|ev| match ev {
                StepEvent::Finished(f) => Some(f),
                StepEvent::Token { .. } => None,
            })
            .collect())
    }

    pub fn step_events(&mut self) -> Result<Vec<StepEvent>> {
        let mut out: Vec<StepEvent> = self.entries.iter_mut().flat_map(|e| e.sched.aborted.drain(..)).map(StepEvent::Finished).collect();
        let n = self.entries.len();
        for k in 0..n {
            let idx = (self.rr + k) % n;
            if !self.entries[idx].sched.has_work() {
                continue;
            }
            if !self.ensure_loaded(idx)? {
                self.want_load.get_or_insert(idx);
                continue;
            }
            if self.want_load == Some(idx) {
                self.want_load = None;
            }
            self.rr = idx + 1;
            out.extend(self.step_model(idx)?);
            return Ok(out);
        }
        if self.entries.iter().any(|e| e.sched.has_work()) {
            bail!("no model with pending work can be loaded within the memory budget");
        }
        Ok(out)
    }

    fn step_model(&mut self, idx: usize) -> Result<Vec<StepEvent>> {
        self.clock += 1;
        self.stats.steps += 1;
        let admit = self.want_load.is_none_or(|w| w == idx);
        let bs = self.cfg.block_size;
        let e = &mut self.entries[idx];
        let l = e.loaded.as_mut().unwrap();
        l.last_used = self.clock;
        let (plan, rejected) = e.sched.schedule(&mut l.pool, admit);
        let mut done: Vec<StepEvent> = rejected.into_iter().map(StepEvent::Finished).collect();
        if plan.is_empty() {
            return Ok(done);
        }
        let spec = l.model.spec().clone();
        let need_logprobs = plan.iter().any(|&(i, _)| e.sched.running[i].params.logprobs.is_some());
        let greedy = self.cfg.gpu_argmax && !need_logprobs && e.sched.all_greedy(&plan);
        let graph_ok = self.cfg.cuda_graph
            && self.cfg.device.is_cuda()
            && plan.len() <= self.cfg.max_seqs.min(64)
            && plan.iter().all(|&(i, q)| q == 1 && e.sched.needs_logits(i, q));
        let logits = if graph_ok {
            if l.graphs.is_none() {
                let n = l.pool.num_blocks();
                let mut g = crate::graph::DecodeGraphs::new(self.cfg.max_seqs, spec.max_pos, bs, n as u32, n, &self.cfg.device)?;
                g.kv_kernel = self.cfg.kv_kernel;
                l.graphs = Some(g);
            }
            let rows: Vec<crate::graph::Row> = plan
                .iter()
                .map(|&(i, _)| {
                    let r = &e.sched.running[i];
                    crate::graph::Row { token: r.tokens[r.num_computed], pos: r.num_computed, blocks: &r.blocks }
                })
                .collect();
            let out = l.graphs.as_mut().unwrap().run(l.model.as_ref(), &l.kv, &rows)?;
            if greedy { StepOut::Tokens(out.argmax(1)?.to_vec1::<u32>()?) } else { StepOut::Logits(out.to_vec2::<f32>()?) }
        } else {
            let work: Vec<SeqWork> = plan
                .iter()
                .map(|&(i, q)| {
                    let r = &e.sched.running[i];
                    SeqWork { tokens: &r.tokens[r.num_computed..r.num_computed + q], start: r.num_computed, blocks: &r.blocks, need_logits: e.sched.needs_logits(i, q) }
                })
                .collect();
            let mut b = BatchInput::build(&work, bs, &spec.windows, &self.cfg.device)?;
            b.kv_kernel = self.cfg.kv_kernel && self.cfg.device.is_cuda();
            let out = l.model.forward(&b, &l.kv)?;
            if b.n_logits == 0 {
                StepOut::Tokens(vec![])
            } else if greedy {
                StepOut::Tokens(out.argmax(1)?.to_vec1::<u32>()?)
            } else {
                StepOut::Logits(out.to_vec2::<f32>()?)
            }
        };
        done.extend(e.sched.commit(&plan, &logits, &mut l.pool, &spec.eos, spec.max_pos, e.tokenizer.as_ref()));
        Ok(done)
    }

    /// Step until every queued request has finished.
    pub fn run_until_idle(&mut self) -> Result<Vec<Finished>> {
        let mut all = vec![];
        while self.has_work() {
            all.extend(self.step()?);
        }
        Ok(all)
    }
}
