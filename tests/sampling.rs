mod common;
use candle_core::DType;
use common::*;
use lazy_vllm::sampler::{SamplingParams, new_rng, sample};
use lazy_vllm::scheduler::FinishReason;
use std::collections::BTreeMap;

fn hot(t: f32) -> SamplingParams {
    SamplingParams { temperature: t, max_new_tokens: 8, ..Default::default() }
}

fn counts(logits: &[f32], p: &SamplingParams, prompt: &[u32], out: &[u32], n: u64) -> BTreeMap<u32, u32> {
    let mut c = BTreeMap::new();
    for seed in 0..n {
        *c.entry(sample(logits, p, &mut new_rng(seed), prompt, out)).or_default() += 1;
    }
    c
}

#[test]
fn greedy_ignores_every_new_param() {
    let _g = gpu();
    let logits = [0.1, 2.0, 1.9, -1.0];
    let mut p = SamplingParams::greedy(4);
    p.repeat_penalty = 5.0;
    p.frequency_penalty = 3.0;
    p.presence_penalty = 3.0;
    p.min_p = 0.9;
    p.logit_bias.insert(3, 100.0);
    assert_eq!(sample(&logits, &p, &mut new_rng(0), &[1], &[1, 1]), 1);
}

#[test]
fn repeat_penalty_moves_mass_off_seen_tokens() {
    let _g = gpu();
    let logits = [0.0, 2.0, 1.9, -1.0];
    let base = counts(&logits, &hot(0.01), &[1], &[], 200);
    assert_eq!(base.get(&1), Some(&200));
    let p = SamplingParams { repeat_penalty: 1.5, ..hot(0.01) };
    assert_eq!(counts(&logits, &p, &[1], &[], 200).get(&2), Some(&200), "prompt token 1 is penalised: 2.0/1.5 < 1.9");
    let neg = [-5.0, -1.0, -1.2, -9.0];
    assert_eq!(counts(&neg, &p, &[], &[1], 200).get(&2), Some(&200), "negative logits are multiplied: -1.5 < -1.2");
}

#[test]
fn frequency_and_presence_penalties_count_output_only() {
    let _g = gpu();
    let logits = [0.0, 2.0, 1.5, -1.0];
    let f = SamplingParams { frequency_penalty: 0.2, ..hot(0.01) };
    assert_eq!(counts(&logits, &f, &[1, 1, 1, 1], &[1, 1], 100).get(&1), Some(&100), "2.0 - 0.4 > 1.5; prompt is not counted");
    assert_eq!(counts(&logits, &f, &[], &[1, 1, 1], 100).get(&2), Some(&100), "2.0 - 0.6 < 1.5");
    let pr = SamplingParams { presence_penalty: 0.6, ..hot(0.01) };
    assert_eq!(counts(&logits, &pr, &[], &[1], 100).get(&2), Some(&100));
}

#[test]
fn min_p_drops_the_tail() {
    let _g = gpu();
    let logits = [3.0, 2.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let base = counts(&logits, &hot(1.0), &[], &[], 2000);
    assert!(base.keys().any(|&t| t >= 2), "without min_p the tail is sampled: {base:?}");
    let p = SamplingParams { min_p: 0.5, ..hot(1.0) };
    let got = counts(&logits, &p, &[], &[], 2000);
    assert!(got.keys().all(|&t| t < 2), "exp(-0.5)=0.61 >= 0.5 keeps token 1, tail exp(-3) is dropped: {got:?}");
    assert!(got.contains_key(&1));
    let p = SamplingParams { min_p: 0.7, ..hot(1.0) };
    assert_eq!(counts(&logits, &p, &[], &[], 500).get(&0), Some(&500));
}

#[test]
fn logit_bias_forces_and_bans() {
    let _g = gpu();
    let logits = [1.0, 1.0, 1.0, 1.0];
    let mut p = hot(1.0);
    p.logit_bias.insert(3, 50.0);
    assert_eq!(counts(&logits, &p, &[], &[], 200).get(&3), Some(&200));
    let mut p = hot(1.0);
    p.logit_bias.insert(0, -100.0);
    p.logit_bias.insert(99, 5.0);
    assert!(!counts(&logits, &p, &[], &[], 500).contains_key(&0));
}

#[test]
fn stop_strings_and_finish_reasons() {
    let _g = gpu();
    let dir = tiny::llama("stop", None);
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let prompt = tiny::ids("the cat sat on the mat");
    let full = e.add("t", prompt.clone(), greedy(16)).unwrap();
    let done = by_id(e.run_until_idle().unwrap());
    let out = done[&full].output.clone();
    assert_eq!(done[&full].finish_reason, Some(FinishReason::Length));
    let k = out.len() / 2;
    let word = tiny::WORDS[out[k] as usize];
    let first = out.iter().position(|&t| t == out[k]).unwrap();
    let mut p = greedy(16);
    p.stop_strings = vec!["zzz".into(), word.into()];
    let id = e.add("t", prompt.clone(), p).unwrap();
    let done = by_id(e.run_until_idle().unwrap());
    assert_eq!(done[&id].finish_reason, Some(FinishReason::Stop(word.into())));
    assert_eq!(done[&id].output, out[..=first].to_vec(), "stops at the first token completing {word:?}");
    let mut p = hot(1.0);
    p.logit_bias.insert(tiny::EOS, 100.0);
    let id = e.add("t", prompt.clone(), p).unwrap();
    let done = by_id(e.run_until_idle().unwrap());
    assert_eq!(done[&id].finish_reason, Some(FinishReason::Eos));
    assert_eq!(done[&id].output, vec![tiny::EOS]);
    let pool = &e.entries[0].loaded.as_ref().unwrap().pool;
    assert_eq!(pool.num_free(), pool.num_blocks());

    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let body = format!(r#"{{"model":"t","prompt":"the cat sat on the mat","max_tokens":16,"ignore_eos":true,"stop":["{word}"]}}"#);
    let (code, v) = http::json(addr, "POST", "/v1/completions", &body);
    assert_eq!(code, 200, "{v}");
    let c = &v["choices"][0];
    assert_eq!(c["finish_reason"], "stop");
    assert_eq!(c["stop_reason"], word);
    assert_eq!(c["token_ids"].as_array().unwrap().len(), first + 1);
    assert!(!c["text"].as_str().unwrap().contains(word), "stop string is not part of the text: {v}");
    let (_, v) = http::json(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat","max_tokens":3,"ignore_eos":true}"#);
    assert_eq!(v["choices"][0]["finish_reason"], "length");
}
