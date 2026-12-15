use crate::engine::{Engine, EngineStats};
use crate::scheduler::SchedStats;
use serde_json::{Value, json};
use std::fmt::Write;
use std::time::Duration;

pub const BOUNDS_US: [u64; 15] = [1_000, 2_500, 5_000, 10_000, 25_000, 50_000, 100_000, 250_000, 500_000, 1_000_000, 2_500_000, 5_000_000, 10_000_000, 30_000_000, 60_000_000];

#[derive(Default, Debug, Clone, Copy)]
pub struct Histogram {
    pub counts: [u64; BOUNDS_US.len() + 1],
    pub sum_us: u64,
    pub count: u64,
}

impl Histogram {
    pub fn observe(&mut self, d: Duration) {
        let us = d.as_micros().min(u64::MAX as u128) as u64;
        let i = BOUNDS_US.partition_point(|&b| b < us);
        self.counts[i] += 1;
        self.sum_us += us;
        self.count += 1;
    }
    pub fn merge(&mut self, o: &Histogram) {
        for (a, b) in self.counts.iter_mut().zip(&o.counts) {
            *a += b;
        }
        self.sum_us += o.sum_us;
        self.count += o.count;
    }
    fn json(&self) -> Value {
        let buckets: Vec<Value> = BOUNDS_US.iter().map(|&b| json!(b as f64 / 1e6)).chain([json!("+Inf")]).collect();
        json!({"le_seconds": buckets, "counts": self.counts, "sum_seconds": self.sum_us as f64 / 1e6, "count": self.count})
    }
}

#[derive(Debug, Clone)]
pub struct ModelSnapshot {
    pub name: String,
    pub stats: SchedStats,
    pub waiting: usize,
    pub running: usize,
    pub loaded: bool,
    pub kv_blocks: usize,
    pub kv_free: usize,
    pub resident_bytes: usize,
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub engine: EngineStats,
    pub models: Vec<ModelSnapshot>,
}

pub fn snapshot(e: &Engine) -> Snapshot {
    let models = e
        .entries
        .iter()
        .map(|x| {
            let l = x.loaded.as_ref();
            ModelSnapshot {
                name: x.name.clone(),
                stats: x.sched.stats,
                waiting: x.sched.waiting.len(),
                running: x.sched.running.len(),
                loaded: l.is_some(),
                kv_blocks: l.map_or(0, |l| l.pool.num_blocks()),
                kv_free: l.map_or(0, |l| l.pool.num_free()),
                resident_bytes: l.map_or(0, |l| l.bytes),
            }
        })
        .collect();
    Snapshot { engine: e.stats, models }
}

type Counter = fn(&ModelSnapshot) -> u64;
type Hist = fn(&SchedStats) -> &Histogram;

const GAUGES: [(&str, &str, Counter); 6] = [
    ("num_requests_waiting", "Requests queued for admission.", |m| m.waiting as u64),
    ("num_requests_running", "Requests holding KV blocks.", |m| m.running as u64),
    ("kv_blocks_used", "KV blocks in use (0 when not loaded).", |m| (m.kv_blocks - m.kv_free) as u64),
    ("kv_blocks_free", "Free KV blocks, cached prefix blocks included.", |m| m.kv_free as u64),
    ("resident_bytes", "Weights plus KV pool bytes of a loaded model.", |m| m.resident_bytes as u64),
    ("model_loaded", "1 when the model is resident.", |m| m.loaded as u64),
];

const COUNTERS: [(&str, &str, Counter); 9] = [
    ("computed_tokens_total", "Tokens run through the model (prefill and decode).", |m| m.stats.computed_tokens),
    ("generated_tokens_total", "Tokens sampled.", |m| m.stats.generated_tokens),
    ("cached_tokens_total", "Prompt tokens served from the prefix cache at admission.", |m| m.stats.cached_tokens),
    ("preemptions_total", "Requests preempted for recompute.", |m| m.stats.preemptions),
    ("evictions_total", "Times this model was evicted.", |m| m.stats.evictions),
    ("loads_total", "Times this model was loaded.", |m| m.stats.loads),
    ("requests_admitted_total", "Admissions from the waiting queue (re-admissions after preemption included).", |m| m.stats.admitted),
    ("requests_finished_total", "Requests that finished generating.", |m| m.stats.finished),
    ("steps_total", "Scheduler steps that ran the model.", |m| m.stats.steps),
];

const HISTS: [(&str, &str, Hist); 3] = [
    ("queue_time_seconds", "Arrival to first admission.", |s| &s.queue_time),
    ("time_to_first_token_seconds", "Arrival to first sampled token.", |s| &s.ttft),
    ("e2e_request_latency_seconds", "Arrival to last sampled token.", |s| &s.e2e),
];

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

pub fn prometheus(s: &Snapshot) -> String {
    let mut o = String::new();
    let p = "lazy_vllm_";
    for ((n, help, f), t) in GAUGES.iter().map(|x| (x, "gauge")).chain(COUNTERS.iter().map(|x| (x, "counter"))) {
        let _ = writeln!(o, "# HELP {p}{n} {help}\n# TYPE {p}{n} {t}");
        for m in &s.models {
            let _ = writeln!(o, "{p}{n}{{model=\"{}\"}} {}", esc(&m.name), f(m));
        }
    }
    for (n, help, f) in HISTS {
        let _ = writeln!(o, "# HELP {p}{n} {help}\n# TYPE {p}{n} histogram");
        for m in &s.models {
            let h = f(&m.stats);
            let model = esc(&m.name);
            let mut acc = 0;
            for (i, c) in h.counts.iter().enumerate() {
                acc += c;
                let le = BOUNDS_US.get(i).map_or("+Inf".to_string(), |&b| format!("{}", b as f64 / 1e6));
                let _ = writeln!(o, "{p}{n}_bucket{{model=\"{model}\",le=\"{le}\"}} {acc}");
            }
            let _ = writeln!(o, "{p}{n}_sum{{model=\"{model}\"}} {}", h.sum_us as f64 / 1e6);
            let _ = writeln!(o, "{p}{n}_count{{model=\"{model}\"}} {}", h.count);
        }
    }
    let e = &s.engine;
    let loaded: usize = s.models.iter().map(|m| m.resident_bytes).sum();
    for (n, t, help, v) in [
        ("engine_steps_total", "counter", "Engine steps across all models.", e.steps),
        ("engine_loads_total", "counter", "Model loads across all models.", e.loads),
        ("engine_evictions_total", "counter", "Model evictions across all models.", e.evictions),
        ("loaded_bytes", "gauge", "Bytes resident across all models.", loaded as u64),
    ] {
        let _ = writeln!(o, "# HELP {p}{n} {help}\n# TYPE {p}{n} {t}\n{p}{n} {v}");
    }
    o
}

fn model_json(m: &ModelSnapshot) -> Value {
    let mut v = serde_json::Map::new();
    for (n, _, f) in GAUGES.iter().chain(COUNTERS.iter()) {
        v.insert(n.to_string(), json!(f(m)));
    }
    for (n, _, f) in HISTS {
        v.insert(n.to_string(), f(&m.stats).json());
    }
    Value::Object(v)
}

pub fn stats_json(s: &Snapshot) -> Value {
    let mut total = ModelSnapshot { name: String::new(), stats: SchedStats::default(), waiting: 0, running: 0, loaded: false, kv_blocks: 0, kv_free: 0, resident_bytes: 0 };
    let mut n_loaded = 0;
    for m in &s.models {
        let (a, b) = (&mut total.stats, &m.stats);
        a.preemptions += b.preemptions;
        a.steps += b.steps;
        a.computed_tokens += b.computed_tokens;
        a.generated_tokens += b.generated_tokens;
        a.cached_tokens += b.cached_tokens;
        a.admitted += b.admitted;
        a.finished += b.finished;
        a.loads += b.loads;
        a.evictions += b.evictions;
        a.queue_time.merge(&b.queue_time);
        a.ttft.merge(&b.ttft);
        a.e2e.merge(&b.e2e);
        total.waiting += m.waiting;
        total.running += m.running;
        total.kv_blocks += m.kv_blocks;
        total.kv_free += m.kv_free;
        total.resident_bytes += m.resident_bytes;
        n_loaded += m.loaded as u64;
    }
    let mut t = model_json(&total);
    t["model_loaded"] = json!(n_loaded);
    let models: serde_json::Map<String, Value> = s.models.iter().map(|m| (m.name.clone(), model_json(m))).collect();
    json!({
        "engine": {"steps": s.engine.steps, "loads": s.engine.loads, "evictions": s.engine.evictions},
        "total": t,
        "models": models,
    })
}
