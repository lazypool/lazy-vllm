//! Per-model continuous-batching scheduler: FCFS admission with prefix-cache
//! lookup, chunked prefill under a token budget, newest-first preemption
//! (recompute), and block commit/free after each step.
use crate::kv::BlockPool;
use crate::sampler::{SamplingParams, TokenLogprob, new_rng, sample, token_logprobs};
use rand_chacha::ChaCha8Rng;
use crate::metrics::Histogram;
use std::collections::VecDeque;
use tokenizers::Tokenizer;
use std::time::Instant;

pub struct Request {
    pub id: u64,
    /// Prompt followed by generated tokens.
    pub tokens: Vec<u32>,
    pub prompt_len: usize,
    pub params: SamplingParams,
    rng: ChaCha8Rng,
    pub num_computed: usize,
    pub blocks: Vec<u32>,
    /// Chain hashes of the leading full blocks already registered.
    hashes: Vec<u128>,
    pub preemptions: u32,
    pub cached_tokens: usize,
    pub cancelled: bool,
    stop_scan: usize,
    pub logprobs: Vec<TokenLogprob>,
    pub arrival: Instant,
    pub scheduled: Option<Instant>,
    pub first_token: Option<Instant>,
}

impl Request {
    pub fn new(id: u64, prompt: Vec<u32>, params: SamplingParams) -> Self {
        let rng = new_rng(params.seed);
        Self { id, prompt_len: prompt.len(), tokens: prompt, params, rng, num_computed: 0, blocks: vec![], hashes: vec![], preemptions: 0, cached_tokens: 0, cancelled: false, stop_scan: 0, logprobs: vec![], arrival: Instant::now(), scheduled: None, first_token: None }
    }
    pub fn output(&self) -> &[u32] {
        &self.tokens[self.prompt_len..]
    }
    /// Max KV slots this request can ever occupy (the last sampled token is never computed).
    fn max_kv_tokens(&self) -> usize {
        self.prompt_len + self.params.max_new_tokens - 1
    }
    fn match_stop(&mut self, tok: &Tokenizer) -> Option<String> {
        let text = tok.decode(self.output(), true).ok()?;
        let longest = self.params.stop_strings.iter().map(String::len).max()?;
        let mut from = self.stop_scan.saturating_sub(longest.saturating_sub(1)).min(text.len());
        while !text.is_char_boundary(from) {
            from -= 1;
        }
        self.stop_scan = text.len();
        let tail = &text[from..];
        self.params.stop_strings.iter().filter(|s| !s.is_empty()).filter_map(|s| tail.find(s.as_str()).map(|i| (i, s))).min_by_key(|x| x.0).map(|x| x.1.clone())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum FinishReason {
    Eos,
    Length,
    Stop(String),
    Cancelled,
}

impl FinishReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            FinishReason::Eos => "eos",
            FinishReason::Length => "length",
            FinishReason::Stop(_) => "stop_string",
            FinishReason::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Finished {
    pub id: u64,
    pub output: Vec<u32>,
    pub error: Option<String>,
    pub prompt_len: usize,
    pub cached_tokens: usize,
    pub preemptions: u32,
    pub finish_reason: Option<FinishReason>,
    pub logprobs: Vec<TokenLogprob>,
    pub times: Times,
}

impl Finished {
    fn of(r: &Request, error: Option<String>, finish_reason: Option<FinishReason>) -> Self {
        Finished { id: r.id, output: r.output().to_vec(), error, prompt_len: r.prompt_len, cached_tokens: r.cached_tokens, preemptions: r.preemptions, finish_reason, logprobs: r.logprobs.clone(), times: Times::of(r, Instant::now()) }
    }
}

#[derive(Debug, Clone)]
pub enum StepEvent {
    Token { id: u64, token: u32, logprob: Option<TokenLogprob> },
    Finished(Finished),
}

#[derive(Debug, Clone, Copy)]
pub struct Times {
    pub arrival: Instant,
    pub scheduled: Option<Instant>,
    pub first_token: Option<Instant>,
    pub finished: Instant,
}

impl Times {
    fn of(r: &Request, now: Instant) -> Self {
        Self { arrival: r.arrival, scheduled: r.scheduled, first_token: r.first_token, finished: now }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SchedConfig {
    pub block_size: usize,
    /// Token budget per step; prompts longer than this are prefilled in chunks.
    pub max_batch_tokens: usize,
    pub max_seqs: usize,
    pub prefix_caching: bool,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct SchedStats {
    pub preemptions: u64,
    pub steps: u64,
    pub computed_tokens: u64,
    pub generated_tokens: u64,
    pub cached_tokens: u64,
    pub admitted: u64,
    pub finished: u64,
    pub loads: u64,
    pub evictions: u64,
    pub queue_time: Histogram,
    pub ttft: Histogram,
    pub e2e: Histogram,
}

pub struct Scheduler {
    pub cfg: SchedConfig,
    pub waiting: VecDeque<Request>,
    pub running: Vec<Request>,
    pub stats: SchedStats,
    pub aborted: Vec<Finished>,
}

/// Model output for the rows that needed logits: full logits (CPU sampling) or
/// tokens already chosen on the device (greedy-only steps, A/B candidate).
pub enum StepOut {
    Logits(Vec<Vec<f32>>),
    Tokens(Vec<u32>),
}

/// (index into `running`, number of tokens to compute this step).
pub type Plan = Vec<(usize, usize)>;

fn release_all(pool: &mut BlockPool, blocks: &mut Vec<u32>) {
    // Reverse order: later blocks are freed first, so prefix blocks stay cached longer.
    for &b in blocks.iter().rev() {
        pool.release(b);
    }
    blocks.clear();
}

impl Scheduler {
    pub fn new(cfg: SchedConfig) -> Self {
        Self { cfg, waiting: VecDeque::new(), running: Vec::new(), stats: SchedStats::default(), aborted: Vec::new() }
    }
    pub fn has_work(&self) -> bool {
        !self.waiting.is_empty() || !self.running.is_empty()
    }

    pub fn cancel(&mut self, id: u64) -> bool {
        if let Some(i) = self.waiting.iter().position(|r| r.id == id) {
            let mut r = self.waiting.remove(i).unwrap();
            r.cancelled = true;
            self.aborted.push(Finished::of(&r, None, Some(FinishReason::Cancelled)));
            return true;
        }
        match self.running.iter_mut().find(|r| r.id == id) {
            Some(r) => {
                r.cancelled = true;
                true
            }
            None => false,
        }
    }

    fn preempt(&mut self, idx: usize, pool: &mut BlockPool) {
        let mut r = self.running.remove(idx);
        release_all(pool, &mut r.blocks);
        r.hashes.clear();
        r.num_computed = 0;
        r.preemptions += 1;
        self.stats.preemptions += 1;
        self.waiting.push_front(r);
    }

    fn blocks_for(&self, tokens: usize) -> usize {
        tokens.div_ceil(self.cfg.block_size)
    }

    /// Decide this step's work. Returns the plan and requests rejected outright.
    pub fn schedule(&mut self, pool: &mut BlockPool, admit: bool) -> (Plan, Vec<Finished>) {
        let mut rejected = Vec::new();
        let mut j = 0;
        while j < self.running.len() {
            if self.running[j].cancelled {
                let mut r = self.running.remove(j);
                release_all(pool, &mut r.blocks);
                rejected.push(Finished::of(&r, None, Some(FinishReason::Cancelled)));
            } else {
                j += 1;
            }
        }
        let bs = self.cfg.block_size;
        let mut budget = self.cfg.max_batch_tokens;
        let mut plan = Plan::new();
        let mut preempted = false;
        let mut i = 0;
        while i < self.running.len() && budget > 0 {
            let r = &self.running[i];
            let q = (r.tokens.len() - r.num_computed).min(budget);
            let need = self.blocks_for(r.num_computed + q).saturating_sub(r.blocks.len());
            while pool.num_free() < need && self.running.len() - 1 > i {
                let last = self.running.len() - 1;
                self.preempt(last, pool);
                preempted = true;
            }
            if pool.num_free() < need {
                self.preempt(i, pool);
                preempted = true;
                continue;
            }
            let r = &mut self.running[i];
            for _ in 0..need {
                r.blocks.push(pool.alloc().unwrap());
            }
            plan.push((i, q));
            budget -= q;
            i += 1;
        }
        while admit && !preempted && budget > 0 && self.running.len() < self.cfg.max_seqs {
            let Some(r) = self.waiting.front() else { break };
            if self.blocks_for(r.max_kv_tokens()) > pool.num_blocks() {
                let r = self.waiting.pop_front().unwrap();
                let need = self.blocks_for(r.max_kv_tokens());
                rejected.push(Finished { output: vec![], cached_tokens: 0, ..Finished::of(&r, Some(format!("request needs {need} KV blocks, pool has {}", pool.num_blocks())), None) });
                continue;
            }
            let mut r = self.waiting.pop_front().unwrap();
            // Prefix lookup over full blocks, never covering the last token (its logits are needed).
            let n_full = if self.cfg.prefix_caching { (r.tokens.len() - 1) / bs } else { 0 };
            let mut parent = 0u128;
            for j in 0..n_full {
                let toks = &r.tokens[j * bs..(j + 1) * bs];
                let h = pool.hash(parent, toks);
                let Some(b) = pool.lookup(h, toks) else { break };
                pool.acquire(b);
                r.blocks.push(b);
                r.hashes.push(h);
                parent = h;
            }
            r.num_computed = r.blocks.len() * bs;
            let q = (r.tokens.len() - r.num_computed).min(budget);
            let need = self.blocks_for(r.num_computed + q) - r.blocks.len();
            if pool.num_free() < need {
                release_all(pool, &mut r.blocks);
                r.hashes.clear();
                r.num_computed = 0;
                self.waiting.push_front(r);
                break;
            }
            for _ in 0..need {
                r.blocks.push(pool.alloc().unwrap());
            }
            r.cached_tokens = r.cached_tokens.max(r.num_computed);
            self.stats.admitted += 1;
            self.stats.cached_tokens += r.num_computed as u64;
            if r.scheduled.is_none() {
                let now = Instant::now();
                r.scheduled = Some(now);
                self.stats.queue_time.observe(now - r.arrival);
            }
            self.running.push(r);
            plan.push((self.running.len() - 1, q));
            budget -= q;
        }
        (plan, rejected)
    }

    /// Whether plan entry `(idx, q)` completes the sequence (so it needs logits).
    pub fn needs_logits(&self, idx: usize, q: usize) -> bool {
        let r = &self.running[idx];
        r.num_computed + q == r.tokens.len()
    }

    /// True when every sequence completing this step samples greedily.
    pub fn all_greedy(&self, plan: &Plan) -> bool {
        plan.iter().all(|&(i, _)| self.running[i].params.temperature <= 0.0)
    }

    /// Apply a finished step. `out` holds one entry per plan entry that needed logits, in plan order.
    pub fn commit(&mut self, plan: &Plan, out: &StepOut, pool: &mut BlockPool, eos: &[u32], max_pos: usize, detok: Option<&Tokenizer>) -> Vec<StepEvent> {
        let bs = self.cfg.block_size;
        let mut k = 0;
        let mut done = Vec::new();
        let mut events = Vec::new();
        self.stats.steps += 1;
        for &(idx, q) in plan {
            let r = &mut self.running[idx];
            r.num_computed += q;
            self.stats.computed_tokens += q as u64;
            while r.hashes.len() < r.num_computed / bs {
                let j = r.hashes.len();
                let parent = r.hashes.last().copied().unwrap_or(0);
                let toks = &r.tokens[j * bs..(j + 1) * bs];
                let h = pool.hash(parent, toks);
                pool.commit(r.blocks[j], h, toks);
                r.hashes.push(h);
            }
            if r.num_computed == r.tokens.len() {
                let (tok, lp) = match out {
                    StepOut::Logits(rows) => {
                        let row = &rows[k];
                        let tok = sample(row, &r.params, &mut r.rng, &r.tokens[..r.prompt_len], &r.tokens[r.prompt_len..]);
                        let lp = r.params.logprobs.map(|n| token_logprobs(row, &r.params, &r.tokens[..r.prompt_len], &r.tokens[r.prompt_len..], tok, n));
                        (tok, lp)
                    }
                    StepOut::Tokens(t) => (t[k], None),
                };
                k += 1;
                if let Some(lp) = lp.clone() {
                    r.logprobs.push(lp);
                }
                r.tokens.push(tok);
                events.push(StepEvent::Token { id: r.id, token: tok, logprob: lp });
                self.stats.generated_tokens += 1;
                if r.first_token.is_none() {
                    let now = Instant::now();
                    r.first_token = Some(now);
                    self.stats.ttft.observe(now - r.arrival);
                }
                let n_out = r.tokens.len() - r.prompt_len;
                let stop = match detok {
                    Some(t) if !r.params.stop_strings.is_empty() => r.match_stop(t),
                    _ => None,
                };
                let reason = if let Some(s) = stop {
                    Some(FinishReason::Stop(s))
                } else if !r.params.ignore_eos && eos.contains(&tok) {
                    Some(FinishReason::Eos)
                } else if n_out >= r.params.max_new_tokens || r.tokens.len() >= max_pos {
                    Some(FinishReason::Length)
                } else {
                    None
                };
                if let Some(why) = reason {
                    done.push((idx, why));
                }
            }
        }
        done.sort_unstable_by_key(|x| x.0);
        events.extend(done.into_iter().rev().map(|(i, why)| {
            let mut r = self.running.remove(i);
            release_all(pool, &mut r.blocks);
            let f = Finished::of(&r, None, Some(why));
            self.stats.finished += 1;
            self.stats.e2e.observe(f.times.finished - r.arrival);
            StepEvent::Finished(f)
        }));
        events
    }
}
