//! bf16 report (not a pass/fail gate; run with `--ignored --nocapture`).
//! Engine in bf16 vs the reference in bf16 on each model's 8-request fixture.
//! A divergence is classified by the reference's top-1/top-2 logit gap at the
//! first differing step (design rule: allowed only where that gap < 1e-2).
mod common;
use candle_core::DType;
use common::*;
use serde_json::Value;

const MODELS: &[&str] = &["SmolLM2-135M", "Llama-3.2-1B", "Qwen2.5-0.5B", "Qwen3-0.6B", "gemma-2-2b", "gemma-3-1b-it", "gpt2"];

fn margins(model: &str) -> Vec<Vec<f64>> {
    let p = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("ref/golden/{model}-bf16.json"));
    let v: Value = serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap();
    v["requests"].as_array().unwrap().iter().map(|r| r["margins"].as_array().unwrap().iter().map(|x| x.as_f64().unwrap()).collect()).collect()
}

#[test]
#[ignore]
fn bf16_report() {
    let _g = gpu();
    println!("| model | exact | diverged | first-divergence steps (ref gap at that step) | rule (gap < 1e-2) |");
    println!("|---|---|---|---|---|");
    for &m in MODELS {
        let Some(g) = golden(m, "bf16") else { continue };
        let gaps = margins(m);
        let mut e = engine(DType::BF16, |_| {});
        e.register(m, models_dir().join(m)).unwrap();
        let ids: Vec<u64> = g.reqs.iter().map(|(p, n, _, _)| e.add(m, p.clone(), greedy(*n)).unwrap()).collect();
        let done = by_id(e.run_until_idle().unwrap());
        let (mut exact, mut div, mut ok) = (0, vec![], true);
        for (i, (id, (_, _, want, _))) in ids.iter().zip(&g.reqs).enumerate() {
            let got = &done[id].output;
            match got.iter().zip(want).position(|(a, b)| a != b) {
                None if got.len() == want.len() => exact += 1,
                pos => {
                    let k = pos.unwrap_or(got.len().min(want.len()));
                    let gap = gaps[i][k];
                    ok &= gap < 1e-2;
                    div.push(format!("req{i}@{k} ({gap:.3e})"));
                }
            }
        }
        println!("| {m} | {exact}/8 | {} | {} | {} |", div.len(), if div.is_empty() { "-".into() } else { div.join(", ") }, if ok { "holds" } else { "VIOLATED" });
    }
}
