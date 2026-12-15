#![allow(dead_code)]
pub mod http;
pub mod tiny;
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
        // On the GPU box a missing model/golden must fail, not pass silently as a skip.
        assert!(std::env::var_os("LV_REQUIRE_GOLDEN").is_none(), "{model} or {} missing (LV_REQUIRE_GOLDEN is set)", p.display());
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

/// All fixture requests submitted at once (continuous batching + chunked prefill).
pub fn batched(model: &str) {
    let Some(e) = batched_with(model, "", |_| {}) else { return };
    if e.cfg.device.is_cuda() {
        let g = e.entries[0].loaded.as_ref().unwrap().graphs.as_ref().expect("CUDA-graph decode never ran");
        assert!(g.replays > 0, "CUDA-graph decode never replayed");
    }
}

/// `batched` with engine options changed (A/B candidates must keep outputs identical).
pub fn batched_with(model: &str, tag: &str, f: impl FnOnce(&mut lazy_vllm::engine::EngineConfig)) -> Option<Engine> {
    let g = golden(model, "f32")?;
    let _g = gpu();
    let mut e = engine(DType::F32, f);
    e.register(model, models_dir().join(model)).unwrap();
    let ids: Vec<u64> = g.reqs.iter().map(|(p, n, _, _)| e.add(model, p.clone(), greedy(*n)).unwrap()).collect();
    let done = by_id(e.run_until_idle().unwrap());
    assert_matches(&format!("{model} batched{tag}"), &g, &ids, &done);
    let pool = &e.entries[0].loaded.as_ref().unwrap().pool;
    assert_eq!(pool.num_free(), pool.num_blocks(), "blocks leaked");
    Some(e)
}

/// Requests one at a time: later ones must hit the prefix cache and still match.
pub fn prefix(model: &str) {
    let Some(g) = golden(model, "f32") else { return };
    let _g = gpu();
    let mut e = engine(DType::F32, |_| {});
    e.register(model, models_dir().join(model)).unwrap();
    let mut ids = vec![];
    let mut done = std::collections::BTreeMap::new();
    for (p, n, _, _) in &g.reqs {
        ids.push(e.add(model, p.clone(), greedy(*n)).unwrap());
        done.extend(by_id(e.run_until_idle().unwrap()));
    }
    assert_matches(&format!("{model} sequential+prefix"), &g, &ids, &done);
    // 32-token duplicate: cap at floor(31/16) = 1 block. Shared 40-token prefix: 2 blocks.
    assert_eq!(done[&ids[1]].cached_tokens, 16);
    assert_eq!(done[&ids[3]].cached_tokens, 32);
}

/// Pool far smaller than the working set: preemption + recompute must not change outputs,
/// and an impossible request is rejected rather than hanging.
pub fn tiny_pool(model: &str) {
    let Some(g) = golden(model, "f32") else { return };
    let _g = gpu();
    let mut e = engine(DType::F32, |c| c.kv_blocks = Some(12));
    e.register(model, models_dir().join(model)).unwrap();
    let ids: Vec<u64> = g.reqs.iter().map(|(p, n, _, _)| e.add(model, p.clone(), greedy(*n)).unwrap()).collect();
    let done = by_id(e.run_until_idle().unwrap());
    let big = done[&ids[7]].error.clone();
    assert!(big.is_some(), "600-token request must be rejected by a 12-block pool");
    let g7 = Golden { reqs: g.reqs[..7].to_vec() };
    assert_matches(&format!("{model} tiny-pool"), &g7, &ids[..7], &done);
    let pre: u32 = done.values().map(|f| f.preemptions).sum();
    eprintln!("{model} tiny-pool: {pre} preemptions");
    assert!(pre > 0, "expected preemptions with a 12-block pool");
    let pool = &e.entries[0].loaded.as_ref().unwrap().pool;
    assert_eq!(pool.num_free(), 12);
}

