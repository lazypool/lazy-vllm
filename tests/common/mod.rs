#![allow(dead_code)]
use candle_core::{DType, Device};
use lazy_vllm::engine::{Engine, EngineConfig};
use lazy_vllm::sampler::SamplingParams;
use lazy_vllm::scheduler::Finished;
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::PathBuf;

pub struct Golden {
    pub reqs: Vec<(Vec<u32>, usize, Vec<u32>, f64)>,
}

pub fn models_dir() -> PathBuf {
    std::env::var("LV_MODELS").unwrap_or_else(|_| "models".into()).into()
}

/// None when the model or its golden file is not present (test is skipped).
pub fn golden(model: &str, dtype: &str) -> Option<Golden> {
    let p = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("ref/golden/{model}-{dtype}.json"));
    if !models_dir().join(model).exists() || !p.exists() {
        eprintln!("SKIP: {model} or {} missing", p.display());
        return None;
    }
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    let ids = |x: &Value| x.as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect::<Vec<_>>();
    let reqs = v["requests"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| (ids(&r["prompt"]), r["max_new"].as_u64().unwrap() as usize, ids(&r["output"]), r["min_margin"].as_f64().unwrap()))
        .collect();
    Some(Golden { reqs })
}

pub fn device() -> Device {
    #[cfg(feature = "cuda")]
    return Device::new_cuda(0).unwrap();
    #[cfg(not(feature = "cuda"))]
    Device::Cpu
}

static GPU: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Tests share one GPU; hold this guard for the whole test.
pub fn gpu() -> std::sync::MutexGuard<'static, ()> {
    GPU.lock().unwrap_or_else(|e| e.into_inner())
}

pub fn engine(dtype: DType, f: impl FnOnce(&mut EngineConfig)) -> Engine {
    let mut cfg = EngineConfig::new(device(), dtype);
    cfg.max_kv_bytes = 1 << 30;
    f(&mut cfg);
    Engine::new(cfg)
}

pub fn by_id(done: Vec<Finished>) -> BTreeMap<u64, Finished> {
    done.into_iter().map(|f| (f.id, f)).collect()
}

/// Exact token match, printing a diff summary for each mismatch.
pub fn assert_matches(name: &str, g: &Golden, ids: &[u64], done: &BTreeMap<u64, Finished>) {
    let mut bad = 0;
    for (i, (id, (p, _, want, margin))) in ids.iter().zip(&g.reqs).enumerate() {
        let got = &done[id];
        assert!(got.error.is_none(), "{name} req {i}: {:?}", got.error);
        if &got.output != want {
            let at = got.output.iter().zip(want).position(|(a, b)| a != b).unwrap_or(want.len().min(got.output.len()));
            eprintln!("{name} req {i} (len {}) MISMATCH at step {at}: got {:?} want {:?} (ref min margin {margin})", p.len(), &got.output[at..], &want[at..]);
            bad += 1;
        }
    }
    assert_eq!(bad, 0, "{name}: {bad} requests differ from reference");
    eprintln!("{name}: all {} requests match the reference", ids.len());
}

pub fn greedy(n: usize) -> SamplingParams {
    SamplingParams::greedy(n)
}
