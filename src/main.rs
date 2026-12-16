//! lazy-vllm serve --model NAME=DIR [--model NAME=DIR ...] [--addr 0.0.0.0:8000]
//!                 [--dtype bf16|f16|f32] [--budget-gb 20] [--max-batch-tokens 512] [--cpu]
use anyhow::{Result, bail};
use candle_core::{DType, Device};
use lazy_vllm::engine::{Engine, EngineConfig};

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) != Some("serve") {
        bail!("usage: lazy-vllm serve --model NAME=DIR [--model NAME=DIR ...] [--addr HOST:PORT] [--dtype bf16] [--budget-gb N] [--max-batch-tokens N] [--cpu]");
    }
    let (mut models, mut addr, mut dtype, mut budget_gb, mut cpu) = (vec![], "127.0.0.1:8000".to_string(), DType::BF16, 20.0f64, false);
    let mut max_batch_tokens = None;
    let mut it = args[1..].iter();
    while let Some(a) = it.next() {
        let mut val = || it.next().cloned().ok_or_else(|| anyhow::anyhow!("{a} needs a value"));
        match a.as_str() {
            "--model" => {
                let v = val()?;
                let (n, p) = v.split_once('=').ok_or_else(|| anyhow::anyhow!("--model expects NAME=DIR"))?;
                models.push((n.to_string(), p.to_string()));
            }
            "--addr" => addr = val()?,
            "--dtype" => {
                dtype = match val()?.as_str() {
                    "bf16" => DType::BF16,
                    "f16" => DType::F16,
                    "f32" => DType::F32,
                    d => bail!("dtype {d}"),
                }
            }
            "--budget-gb" => budget_gb = val()?.parse()?,
            "--max-batch-tokens" => max_batch_tokens = Some(val()?.parse()?),
            "--cpu" => cpu = true,
            o => bail!("unknown flag {o}"),
        }
    }
    let dev = if cpu { Device::Cpu } else { Device::cuda_if_available(0)? };
    let mut cfg = EngineConfig::new(dev, dtype);
    cfg.mem_budget = (budget_gb * (1u64 << 30) as f64) as usize;
    if let Some(n) = max_batch_tokens {
        cfg.max_batch_tokens = n;
    }
    let mut engine = Engine::new(cfg);
    for (n, p) in &models {
        engine.register(n, p)?;
        eprintln!("registered {n} -> {p} (loads on first request)");
    }
    lazy_vllm::server::serve(engine, &addr)
}
