mod common;
use candle_core::DType;
use common::*;
use lazy_vllm::metrics::{prometheus, snapshot, stats_json};
use std::collections::HashMap;

fn check_prometheus(text: &str) -> HashMap<String, f64> {
    let mut types: HashMap<String, String> = HashMap::new();
    let mut samples = HashMap::new();
    let mut last_bucket: HashMap<String, f64> = HashMap::new();
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("# TYPE ") {
            let (n, t) = rest.split_once(' ').unwrap();
            assert!(["counter", "gauge", "histogram"].contains(&t), "{line}");
            assert!(types.insert(n.to_string(), t.to_string()).is_none(), "duplicate TYPE {n}");
            continue;
        }
        if line.starts_with("# HELP ") {
            continue;
        }
        assert!(!line.starts_with('#') && !line.is_empty(), "stray line {line:?}");
        let (key, val) = line.rsplit_once(' ').unwrap();
        let v: f64 = val.parse().unwrap_or_else(|_| panic!("bad value in {line}"));
        let name = key.split('{').next().unwrap();
        assert!(name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_'), "{name}");
        if let Some(l) = key.strip_prefix(name) {
            assert!(l.is_empty() || (l.starts_with('{') && l.ends_with('}')), "{line}");
            for kv in l.trim_matches(|c| c == '{' || c == '}').split(',').filter(|x| !x.is_empty()) {
                let (k, q) = kv.split_once('=').unwrap();
                assert!(k.chars().all(|c| c.is_ascii_lowercase() || c == '_') && q.starts_with('"') && q.ends_with('"'), "{line}");
            }
        }
        let fam = ["_bucket", "_sum", "_count"].iter().find_map(|s| name.strip_suffix(s).filter(|b| types.get(*b).is_some_and(|t| t == "histogram"))).unwrap_or(name);
        let t = types.get(fam).unwrap_or_else(|| panic!("{name} has no TYPE line before it"));
        if t == "counter" {
            assert!(name.ends_with("_total"), "{name}");
        }
        if name.ends_with("_bucket") {
            let series = key.split(",le=").next().unwrap().to_string();
            let prev = last_bucket.insert(series, v).unwrap_or(0.0);
            assert!(v >= prev, "buckets must be cumulative: {line}");
        }
        assert!(samples.insert(key.to_string(), v).is_none(), "duplicate sample {key}");
    }
    samples
}

#[test]
fn counters_advance_and_export() {
    let _g = gpu();
    let dir = tiny::llama("metrics", None);
    let mut e = engine(DType::F32, |c| c.kv_blocks = Some(32));
    e.register("t", &dir).unwrap();
    e.register("idle", &dir).unwrap();
    let s0 = snapshot(&e);
    assert_eq!(s0.models[0].stats.computed_tokens, 0);
    let p = tiny::ids("the cat sat on the mat and the dog sat on the big red mat");
    for n in [4, 6, 8] {
        e.add("t", p.clone(), greedy(n)).unwrap();
    }
    let done = e.run_until_idle().unwrap();
    let s = snapshot(&e);
    let m = &s.models[0];
    let st = &m.stats;
    assert!(st.computed_tokens > 0);
    assert_eq!(st.generated_tokens, 18);
    assert_eq!(st.finished, 3);
    assert_eq!(st.loads, 1);
    assert_eq!(st.ttft.count, 3);
    assert_eq!(st.e2e.count, 3);
    assert_eq!(st.queue_time.count, st.admitted.min(3));
    assert_eq!(st.computed_tokens, done.iter().map(|f| (f.prompt_len + f.output.len() - 1 - f.cached_tokens) as u64).sum::<u64>());
    assert_eq!(st.cached_tokens, done.iter().map(|f| f.cached_tokens as u64).sum::<u64>());
    for f in &done {
        let t = f.times;
        assert!(t.arrival <= t.scheduled.unwrap() && t.scheduled.unwrap() <= t.first_token.unwrap() && t.first_token.unwrap() <= t.finished);
    }
    assert_eq!((m.kv_blocks, m.loaded, m.running, m.waiting), (32, true, 0, 0));
    assert!(m.resident_bytes > 0);

    let text = prometheus(&s);
    let v = check_prometheus(&text);
    assert_eq!(v["lazy_vllm_generated_tokens_total{model=\"t\"}"], 18.0);
    assert_eq!(v["lazy_vllm_requests_finished_total{model=\"idle\"}"], 0.0);
    assert_eq!(v["lazy_vllm_time_to_first_token_seconds_bucket{model=\"t\",le=\"+Inf\"}"], 3.0);
    assert_eq!(v["lazy_vllm_time_to_first_token_seconds_count{model=\"t\"}"], 3.0);
    assert_eq!(v["lazy_vllm_engine_loads_total"], 1.0);
    let j = stats_json(&s);
    assert_eq!(j["models"]["t"]["generated_tokens_total"], 18);
    assert_eq!(j["total"]["generated_tokens_total"], 18);
    assert_eq!(j["total"]["model_loaded"], 1);

    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let (code, r) = http::json(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat sat","max_tokens":5,"ignore_eos":true}"#);
    assert_eq!(code, 200, "{r}");
    let (code, body) = http::call(addr, "GET", "/metrics", "");
    assert_eq!(code, 200);
    let v = check_prometheus(&body);
    assert_eq!(v["lazy_vllm_generated_tokens_total{model=\"t\"}"], 5.0);
    assert!(v["lazy_vllm_computed_tokens_total{model=\"t\"}"] > 0.0);
    let (code, j) = http::json(addr, "GET", "/stats", "");
    assert_eq!(code, 200);
    assert_eq!(j["models"]["t"]["requests_finished_total"], 1);
    assert_eq!(j["models"]["t"]["e2e_request_latency_seconds"]["count"], 1);
}
