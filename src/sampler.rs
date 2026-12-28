//! CPU sampling over f32 last-token logits. Each request owns a seeded
//! ChaCha8 stream, so its tokens do not depend on batch composition.
use rand_chacha::ChaCha8Rng;
use rand_chacha::rand_core::{Rng, SeedableRng};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub max_new_tokens: usize,
    /// 0.0 = greedy.
    pub temperature: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub seed: u64,
    pub ignore_eos: bool,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub min_p: f32,
    pub logit_bias: HashMap<u32, f32>,
    pub stop_strings: Vec<String>,
    /// Number of top tokens to return per generated token (None = no logprobs).
    pub logprobs: Option<usize>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_new_tokens: 16,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            seed: 0,
            ignore_eos: false,
            repeat_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            min_p: 0.0,
            logit_bias: HashMap::new(),
            stop_strings: vec![],
            logprobs: None,
        }
    }
}

impl SamplingParams {
    pub fn greedy(max_new_tokens: usize) -> Self {
        Self { max_new_tokens, ignore_eos: true, ..Default::default() }
    }
}

pub fn new_rng(seed: u64) -> ChaCha8Rng {
    ChaCha8Rng::seed_from_u64(seed)
}

/// First index of the maximum (matches torch.argmax tie-breaking).
pub fn argmax(x: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in x.iter().enumerate() {
        if v > x[best] {
            best = i;
        }
    }
    best as u32
}

pub fn apply_penalties(logits: &mut [f32], p: &SamplingParams, prompt: &[u32], output: &[u32]) {
    for (&t, &b) in &p.logit_bias {
        if let Some(x) = logits.get_mut(t as usize) {
            *x += b;
        }
    }
    if p.repeat_penalty != 1.0 {
        let seen: HashSet<u32> = prompt.iter().chain(output).copied().collect();
        for t in seen {
            if let Some(x) = logits.get_mut(t as usize) {
                *x = if *x > 0.0 { *x / p.repeat_penalty } else { *x * p.repeat_penalty };
            }
        }
    }
    if p.frequency_penalty != 0.0 || p.presence_penalty != 0.0 {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in output {
            *counts.entry(t).or_default() += 1;
        }
        for (t, c) in counts {
            if let Some(x) = logits.get_mut(t as usize) {
                *x -= p.frequency_penalty * c as f32 + p.presence_penalty;
            }
        }
    }
}

#[derive(Clone, Debug)]
pub struct TokenLogprob {
    pub token: u32,
    pub logprob: f32,
    pub top: Vec<(u32, f32)>,
}

/// Chosen token log probability and the `top_n` most likely tokens from the
/// distribution the sampler used (penalties and temperature applied for
/// non-greedy requests, raw logits for greedy).
pub fn token_logprobs(logits: &[f32], p: &SamplingParams, prompt: &[u32], output: &[u32], chosen: u32, top_n: usize) -> TokenLogprob {
    let mut owned;
    let logits = if p.temperature <= 0.0 || (p.logit_bias.is_empty() && p.repeat_penalty == 1.0 && p.frequency_penalty == 0.0 && p.presence_penalty == 0.0) {
        logits
    } else {
        owned = logits.to_vec();
        apply_penalties(&mut owned, p, prompt, output);
        &owned[..]
    };
    let inv_t = if p.temperature > 0.0 { 1.0 / p.temperature } else { 1.0 };
    let scaled: Vec<f32> = logits.iter().map(|&x| x * inv_t).collect();
    let m = scaled.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut z = 0.0f64;
    for &x in &scaled {
        z += ((x - m) as f64).exp();
    }
    let lse = m as f64 + z.ln();
    let lp = |t: u32| (scaled[t as usize] as f64 - lse) as f32;
    let mut idx: Vec<u32> = (0..scaled.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| scaled[b as usize].total_cmp(&scaled[a as usize]).then(a.cmp(&b)));
    idx.truncate(top_n);
    TokenLogprob { token: chosen, logprob: lp(chosen), top: idx.into_iter().map(|t| (t, lp(t))).collect() }
}

pub fn sample(logits: &[f32], p: &SamplingParams, rng: &mut ChaCha8Rng, prompt: &[u32], output: &[u32]) -> u32 {
    if p.temperature <= 0.0 {
        return argmax(logits);
    }
    let mut owned;
    let logits = if p.logit_bias.is_empty() && p.repeat_penalty == 1.0 && p.frequency_penalty == 0.0 && p.presence_penalty == 0.0 {
        logits
    } else {
        owned = logits.to_vec();
        apply_penalties(&mut owned, p, prompt, output);
        &owned[..]
    };
    let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
    idx.sort_unstable_by(|&a, &b| logits[b as usize].total_cmp(&logits[a as usize]).then(a.cmp(&b)));
    let m = logits[idx[0] as usize];
    if p.min_p > 0.0 {
        let floor = p.min_p.ln() * p.temperature;
        let keep = idx.partition_point(|&i| logits[i as usize] - m >= floor).max(1);
        idx.truncate(keep);
    }
    if p.top_k > 0 {
        idx.truncate(p.top_k);
    }
    let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - m) / p.temperature).exp()).collect();
    let z: f32 = probs.iter().sum();
    probs.iter_mut().for_each(|x| *x /= z);
    if p.top_p < 1.0 {
        let mut c = 0.0;
        let keep = probs.iter().position(|&x| { c += x; c >= p.top_p }).map_or(probs.len(), |i| i + 1);
        probs.truncate(keep);
        let z: f32 = probs.iter().sum();
        probs.iter_mut().for_each(|x| *x /= z);
    }
    let u = (rng.next_u32() >> 8) as f32 / (1u32 << 24) as f32;
    let mut c = 0.0;
    for (i, &x) in probs.iter().enumerate() {
        c += x;
        if u < c {
            return idx[i];
        }
    }
    idx[probs.len() - 1]
}
