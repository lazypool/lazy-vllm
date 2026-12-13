//! Multi-model hosting: lazy load, LRU eviction under a budget that fits one
//! model at a time, interleaved requests, outputs still equal each reference.
mod common;
use candle_core::DType;
use common::*;
use lazy_vllm::weights::estimate_bytes;

fn two_models(a: &str, b: &str) {
    let (Some(ga), Some(gb)) = (golden(a, "f32"), golden(b, "f32")) else { return };
    let _g = gpu();
    let (wa, wb) = (estimate_bytes(&models_dir().join(a), DType::F32).unwrap(), estimate_bytes(&models_dir().join(b), DType::F32).unwrap());
    // Room for the larger model plus a small KV pool, never for both.
    let budget = wa.max(wb) + wa.min(wb) / 2;
    let mut e = engine(DType::F32, |c| {
        c.mem_budget = budget;
        c.kv_blocks = Some(64);
    });
    e.register(a, models_dir().join(a)).unwrap();
    e.register(b, models_dir().join(b)).unwrap();
    let mut ids_a = vec![];
    let mut ids_b = vec![];
    for ((pa, na, _, _), (pb, nb, _, _)) in ga.reqs.iter().zip(&gb.reqs) {
        ids_a.push(e.add(a, pa.clone(), greedy(*na)).unwrap());
        ids_b.push(e.add(b, pb.clone(), greedy(*nb)).unwrap());
    }
    let mut done = std::collections::BTreeMap::new();
    let mut max_loaded = 0;
    while e.has_work() {
        done.extend(by_id(e.step().unwrap()));
        assert!(e.loaded_bytes() <= budget, "budget exceeded");
        max_loaded = max_loaded.max(e.entries.iter().filter(|x| x.loaded.is_some()).count());
        for ent in &e.entries {
            assert!(ent.sched.running.is_empty() || ent.loaded.is_some(), "running requests on an evicted model");
        }
    }
    assert_eq!(max_loaded, 1, "budget should never hold both models");
    eprintln!("{a} + {b}: loads {} evictions {}", e.stats.loads, e.stats.evictions);
    assert!(e.stats.evictions >= 1);
    assert_matches(&format!("{a} (shared engine)"), &ga, &ids_a, &done);
    assert_matches(&format!("{b} (shared engine)"), &gb, &ids_b, &done);
}

#[test]
fn llama_family_pair_with_eviction() {
    two_models("SmolLM2-135M", "Qwen2.5-0.5B")
}

#[test]
fn cross_family_llama_gemma() {
    two_models("Llama-3.2-1B", "gemma-3-1b-it")
}

#[test]
fn cross_family_gemma_gpt2() {
    two_models("gemma-2-2b", "gpt2")
}
