//! Benchmarks. Each scenario runs 1 warm-up + N timed repeats and prints raw numbers.
//! usage: bench <scenario> <model_dir> [--dtype bf16|f32] [--reps 5]
//! scenarios: batching | prefix | chunked (baselines, informational)
//!            gpu-argmax, cuda-graph (A/B with a keep threshold; both kept)
use anyhow::{Result, bail};
use candle_core::{DType, Device};
use lazy_vllm::engine::{Engine, EngineConfig};
use lazy_vllm::sampler::SamplingParams;
use std::time::Instant;

fn rand_prompt(seed: u64, len: usize, vocab: u32) -> Vec<u32> {
    let mut x = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..len)
        .map(|_| {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((x >> 33) as u32) % (vocab - 1000) + 500
        })
        .collect()
}

fn stats(name: &str, unit: &str, mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let med = v[v.len() / 2];
    println!("{name:<44} median {med:>10.3} {unit}   min {:>10.3}  max {:>10.3}  raw {:?}", v[0], v[v.len() - 1], v.iter().map(|x| (x * 1000.0).round() / 1000.0).collect::<Vec<_>>());
    med
}

struct Ctx {
    dir: String,
    dtype: DType,
    dev: Device,
    vocab: u32,
}

impl Ctx {
    fn engine(&self, f: impl FnOnce(&mut EngineConfig)) -> Result<Engine> {
        let mut c = EngineConfig::new(self.dev.clone(), self.dtype);
        c.max_kv_bytes = 4 << 30;
        f(&mut c);
        let mut e = Engine::new(c);
        e.register("m", &self.dir)?;
        Ok(e)
    }
}

/// 8 requests x 128-token prompts x 128 new tokens: all at once vs one at a time.
fn batching(cx: &Ctx, reps: usize) -> Result<()> {
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| rand_prompt(i, 128, cx.vocab)).collect();
    let p = SamplingParams::greedy(128);
    let total = (8 * 128) as f64;
    let mut e = cx.engine(|c| c.prefix_caching = false)?;
    let (mut b, mut s) = (vec![], vec![]);
    for rep in 0..=reps {
        let t = Instant::now();
        for pr in &prompts {
            e.add("m", pr.clone(), p.clone())?;
        }
        e.run_until_idle()?;
        let tb = total / t.elapsed().as_secs_f64();
        let t = Instant::now();
        for pr in &prompts {
            e.add("m", pr.clone(), p.clone())?;
            e.run_until_idle()?;
        }
        let ts = total / t.elapsed().as_secs_f64();
        if rep > 0 {
            b.push(tb);
            s.push(ts);
        }
    }
    let mb = stats("continuous batching (8 concurrent)", "tok/s", b);
    let ms = stats("no batching (sequential)", "tok/s", s);
    println!("batching speedup (median): {:.2}x", mb / ms);
    Ok(())
}

/// 8 requests sharing a 512-token prefix (+32 unique, 32 new): prefix cache on vs off.
fn prefix(cx: &Ctx, reps: usize) -> Result<()> {
    let shared = rand_prompt(99, 512, cx.vocab);
    let prompts: Vec<Vec<u32>> = (0..8).map(|i| [shared.clone(), rand_prompt(1000 + i, 32, cx.vocab)].concat()).collect();
    let p = SamplingParams::greedy(32);
    for on in [true, false] {
        let mut v = vec![];
        for rep in 0..=reps {
            // Fresh engine per rep so every rep starts with a cold cache; the first
            // request warms it and the other seven can hit.
            let mut e = cx.engine(|c| c.prefix_caching = on)?;
            e.add("m", prompts[0].clone(), p.clone())?;
            e.run_until_idle()?;
            let t = Instant::now();
            for pr in &prompts[1..] {
                e.add("m", pr.clone(), p.clone())?;
            }
            e.run_until_idle()?;
            if rep > 0 {
                v.push(t.elapsed().as_secs_f64() * 1000.0);
            }
        }
        stats(&format!("7 shared-prefix requests, prefix cache {}", if on { "ON" } else { "OFF" }), "ms", v);
    }
    Ok(())
}

/// 8 decoding requests, then a 2048-token prompt arrives: step-latency tail for the
/// decoders with chunked prefill (512-token budget) vs prefill-first (unbounded budget).
fn chunked(cx: &Ctx, reps: usize) -> Result<()> {
    for budget in [512usize, 1 << 20] {
        let (mut p99s, mut tputs) = (vec![], vec![]);
        for rep in 0..=reps {
            let mut e = cx.engine(|c| {
                c.max_batch_tokens = budget;
                c.prefix_caching = false;
            })?;
            for i in 0..8 {
                e.add("m", rand_prompt(i, 64, cx.vocab), SamplingParams::greedy(96))?;
            }
            for _ in 0..8 {
                e.step()?; // get the decoders going
            }
            e.add("m", rand_prompt(77, 2048, cx.vocab), SamplingParams::greedy(32))?;
            let t0 = Instant::now();
            let mut steps = vec![];
            while e.has_work() {
                let t = Instant::now();
                e.step()?;
                steps.push(t.elapsed().as_secs_f64() * 1000.0);
            }
            let el = t0.elapsed().as_secs_f64();
            steps.sort_by(f64::total_cmp);
            let p99 = steps[((steps.len() as f64 * 0.99) as usize).min(steps.len() - 1)];
            if rep > 0 {
                p99s.push(p99);
                tputs.push((8 * 88 + 32 + 2048) as f64 / el);
            }
        }
        let name = if budget == 512 { "chunked prefill (512)" } else { "prefill-first" };
        stats(&format!("{name}: p99 step latency"), "ms", p99s);
        stats(&format!("{name}: processed tok/s"), "tok/s", tputs);
    }
    Ok(())
}

/// Mean wall time of pure-decode steps for `n` requests with `prompt`-token prompts.
fn decode_step_ms(cx: &Ctx, n: usize, prompt: usize, new_tokens: usize, f: impl Fn(&mut EngineConfig)) -> Result<f64> {
    let mut e = cx.engine(|c| {
        c.prefix_caching = false;
        c.max_batch_tokens = 4096;
        f(c)
    })?;
    for i in 0..n {
        e.add("m", rand_prompt(500 + i as u64, prompt, cx.vocab), SamplingParams::greedy(new_tokens))?;
    }
    let mut steps = vec![];
    let mut first = true;
    while e.has_work() {
        let t = Instant::now();
        e.step()?;
        if !first {
            steps.push(t.elapsed().as_secs_f64() * 1000.0);
        }
        first = false; // drop prefill steps
        if e.entries[0].sched.running.iter().any(|r| r.num_computed < r.prompt_len) {
            first = true;
        }
    }
    // Last step can be partial (requests finishing); keep the steady state.
    steps.truncate(steps.len().saturating_sub(1));
    Ok(steps.iter().sum::<f64>() / steps.len() as f64)
}

/// Offline throughput: `n` requests of `inp` prompt tokens and `out` new tokens, all
/// added at once. Splits wall time into steps that still prefill and pure-decode steps.
fn offline(cx: &Ctx, reps: usize, n: usize, inp: usize, out: usize, budget: usize) -> Result<()> {
    let (tput, pre, dec, nsteps) = offline_run(cx, reps, n, inp, out, budget, |_| {})?;
    println!("# n={n} in={inp} out={out} budget={budget} steps={nsteps}");
    stats("output tok/s", "tok/s", tput);
    stats("steps that prefill: total", "ms", pre);
    stats("pure-decode step: mean", "ms", dec);
    Ok(())
}

type Runs = (Vec<f64>, Vec<f64>, Vec<f64>, usize);

fn offline_run(cx: &Ctx, reps: usize, n: usize, inp: usize, out: usize, budget: usize, f: impl Fn(&mut EngineConfig)) -> Result<Runs> {
    let (mut tput, mut pre, mut dec, mut nsteps) = (vec![], vec![], vec![], 0);
    for rep in 0..=reps {
        let mut e = cx.engine(|c| {
            c.prefix_caching = false;
            c.max_batch_tokens = budget;
            c.max_seqs = c.max_seqs.max(n);
            f(c)
        })?;
        e.add("m", rand_prompt(7, 16, cx.vocab), SamplingParams::greedy(2))?;
        e.run_until_idle()?;
        for i in 0..n {
            e.add("m", rand_prompt(rep as u64 * 1000 + i as u64, inp, cx.vocab), SamplingParams::greedy(out))?;
        }
        let t0 = Instant::now();
        let (mut tp, mut td, mut k) = (0.0, vec![], 0);
        while e.has_work() {
            let prefilling = e.entries[0].sched.waiting.len() + e.entries[0].sched.running.iter().filter(|r| r.num_computed < r.prompt_len).count() > 0;
            let t = Instant::now();
            e.step()?;
            let ms = t.elapsed().as_secs_f64() * 1000.0;
            if prefilling {
                tp += ms;
            } else {
                td.push(ms);
            }
            k += 1;
        }
        let el = t0.elapsed().as_secs_f64();
        if rep > 0 {
            tput.push((n * out) as f64 / el);
            pre.push(tp);
            dec.push(td.iter().sum::<f64>() / td.len().max(1) as f64);
            nsteps = k;
        }
    }
    Ok((tput, pre, dec, nsteps))
}

/// A/B on the offline workload: total time of the steps that prefill, OFF vs ON.
fn ab_prefill(cx: &Ctx, reps: usize, name: &str, (n, inp, out, budget): (usize, usize, usize, usize), f: fn(&mut EngineConfig, bool), threshold: f64) -> Result<()> {
    println!("# n={n} in={inp} out={out} budget={budget}");
    let (t0, p0, d0, _) = offline_run(cx, reps, n, inp, out, budget, |c| f(c, false))?;
    let (t1, p1, d1, _) = offline_run(cx, reps, n, inp, out, budget, |c| f(c, true))?;
    let po = stats(&format!("{name} OFF: prefill steps total"), "ms", p0);
    let pn = stats(&format!("{name} ON:  prefill steps total"), "ms", p1);
    stats(&format!("{name} OFF: pure-decode step"), "ms", d0);
    stats(&format!("{name} ON:  pure-decode step"), "ms", d1);
    stats(&format!("{name} OFF: output tok/s"), "tok/s", t0);
    stats(&format!("{name} ON:  output tok/s"), "tok/s", t1);
    let r = pn / po;
    println!("{name}: ON/OFF = {r:.3} (keep if <= {threshold}) -> {}", if r <= threshold { "KEEP" } else { "DELETE" });
    Ok(())
}

/// A/B: deletion candidates. Same workload with the mechanism off/on.
fn ab(cx: &Ctx, reps: usize, name: &str, n: usize, prompt: usize, f: fn(&mut EngineConfig, bool), threshold: f64) -> Result<()> {
    let (mut off, mut on) = (vec![], vec![]);
    for rep in 0..=reps {
        let a = decode_step_ms(cx, n, prompt, 64, |c| f(c, false))?;
        let b = decode_step_ms(cx, n, prompt, 64, |c| f(c, true))?;
        if rep > 0 {
            off.push(a);
            on.push(b);
        }
    }
    let mo = stats(&format!("{name} OFF: decode step"), "ms", off);
    let mn = stats(&format!("{name} ON:  decode step"), "ms", on);
    let r = mn / mo;
    println!("{name}: ON/OFF = {r:.3} (keep if <= {threshold}) -> {}", if r <= threshold { "KEEP" } else { "DELETE" });
    Ok(())
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    if a.len() < 2 {
        bail!("usage: bench <batching|prefix|chunked|gpu-argmax|cuda-graph> <model_dir> [--dtype bf16|f32] [--reps N]");
    }
    let mut dtype = DType::BF16;
    let mut reps = 5;
    let (mut n, mut inp, mut out, mut budget) = (32, 128, 64, 512);
    let mut i = 2;
    while i < a.len() {
        match a[i].as_str() {
            "--dtype" => dtype = if a[i + 1] == "f32" { DType::F32 } else { DType::BF16 },
            "--reps" => reps = a[i + 1].parse()?,
            "--n" => n = a[i + 1].parse()?,
            "--in" => inp = a[i + 1].parse()?,
            "--out" => out = a[i + 1].parse()?,
            "--budget" => budget = a[i + 1].parse()?,
            o => bail!("unknown flag {o}"),
        }
        i += 2;
    }
    let spec = lazy_vllm::models::peek_spec(std::path::Path::new(&a[1]), &serde_json::Value::Null)?;
    let cx = Ctx { dir: a[1].clone(), dtype, dev: Device::cuda_if_available(0)?, vocab: spec.vocab as u32 };
    println!("# {} on {} {:?}, {reps} reps (+1 warm-up)", a[0], a[1], dtype);
    match a[0].as_str() {
        "batching" => batching(&cx, reps),
        "offline" => offline(&cx, reps, n, inp, out, budget),
        "fused-norm" => ab(&cx, reps, "fused RMSNorm", 32, 128, |c, on| {
            c.fused_ops = on;
            c.fused_rope_silu = false;
        }, 0.85),
        "fused-rope-silu" => ab(&cx, reps, "fused RoPE + SiLU-mul", 32, 128, |c, on| c.fused_rope_silu = on, 0.90),
        "kv-kernel" => ab_prefill(&cx, reps, "kv-write kernel", (n, inp, out, budget), |c, on| c.kv_kernel = on, 0.75),
        "prefix" => prefix(&cx, reps),
        "chunked" => chunked(&cx, reps),
        "gpu-argmax" => ab(&cx, reps, "GPU greedy argmax", 32, 64, |c, on| c.gpu_argmax = on, 0.95),
        "cuda-graph" => ab(&cx, reps, "CUDA-graph decode", 16, 128, |c, on| c.cuda_graph = on, 0.80),
        s => bail!("unknown scenario {s}"),
    }
}
