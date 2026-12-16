mod common;
use candle_core::DType;
use common::*;
use lazy_vllm::engine::QueueFull;
use lazy_vllm::scheduler::FinishReason;

#[test]
fn cancel_waiting_never_allocates() {
    let _g = gpu();
    let dir = tiny::llama("cancel-wait", None);
    let mut e = engine(DType::F32, |c| c.kv_blocks = Some(16));
    e.register("t", &dir).unwrap();
    let a = e.add("t", tiny::ids("the cat sat on the mat"), greedy(4)).unwrap();
    assert!(e.cancel(a));
    assert!(!e.cancel(a));
    assert!(!e.cancel(999));
    let done = by_id(e.run_until_idle().unwrap());
    assert!(done[&a].finish_reason == Some(FinishReason::Cancelled) && done[&a].output.is_empty() && done[&a].error.is_none());
    assert_eq!(e.stats.loads, 0, "a cancelled queued request must not even load the model");

    let mut e = engine(DType::F32, |c| {
        c.kv_blocks = Some(16);
        c.max_seqs = 1;
    });
    e.register("t", &dir).unwrap();
    let a = e.add("t", tiny::ids("the cat sat on the mat"), greedy(8)).unwrap();
    let b = e.add("t", tiny::ids("a dog ran to the big red tree and sat on a rock"), greedy(8)).unwrap();
    e.step().unwrap();
    let pool = &e.entries[0].loaded.as_ref().unwrap().pool;
    let free = pool.num_free();
    assert_eq!(e.num_running(), 1);
    assert_eq!(e.num_waiting(), 1);
    assert!(e.cancel(b));
    let done = by_id(e.step().unwrap());
    assert_eq!(done[&b].finish_reason, Some(FinishReason::Cancelled));
    assert_eq!(e.entries[0].loaded.as_ref().unwrap().pool.num_free(), free, "cancelling a queued request must not touch the pool");
    let done = by_id(e.run_until_idle().unwrap());
    assert_eq!(done[&a].output.len(), 8);
    assert_eq!(done[&a].finish_reason, Some(FinishReason::Length));
}

#[test]
fn cancel_running_frees_blocks() {
    let _g = gpu();
    let dir = tiny::llama("cancel-run", None);
    let mut e = engine(DType::F32, |c| c.kv_blocks = Some(16));
    e.register("t", &dir).unwrap();
    let keep = e.add("t", tiny::ids("hello world"), greedy(12)).unwrap();
    let a = e.add("t", tiny::ids("the cat sat on the mat and the dog sat on the big red mat"), greedy(40)).unwrap();
    for _ in 0..4 {
        e.step().unwrap();
    }
    let l = e.entries[0].loaded.as_ref().unwrap();
    let start = l.pool.num_blocks();
    let held = l.pool.num_free();
    assert!(held < start);
    assert_eq!(e.num_running(), 2);
    assert!(e.cancel(a));
    let done = by_id(e.step().unwrap());
    let f = &done[&a];
    assert!(f.finish_reason == Some(FinishReason::Cancelled) && f.error.is_none());
    assert!(!f.output.is_empty() && f.output.len() < 40);
    assert!(e.entries[0].loaded.as_ref().unwrap().pool.num_free() > held, "cancelled blocks are released at the next step");
    let done = by_id(e.run_until_idle().unwrap());
    assert_eq!(done[&keep].output.len(), 12);
    assert_eq!(e.entries[0].loaded.as_ref().unwrap().pool.num_free(), start);
}

#[test]
fn queue_bound_is_a_distinct_error() {
    let _g = gpu();
    let dir = tiny::llama("queue", None);
    let mut e = engine(DType::F32, |c| c.max_waiting = 2);
    e.register("t", &dir).unwrap();
    e.add("t", tiny::ids("the cat"), greedy(2)).unwrap();
    e.add("t", tiny::ids("the dog"), greedy(2)).unwrap();
    let err = e.add("t", tiny::ids("the sun"), greedy(2)).unwrap_err();
    let q = err.downcast_ref::<QueueFull>().expect("QueueFull");
    assert_eq!(q.limit, 2);
    assert!(e.add("nope", tiny::ids("the sun"), greedy(2)).unwrap_err().downcast_ref::<QueueFull>().is_none());
    assert_eq!(e.run_until_idle().unwrap().len(), 2);
    e.add("t", tiny::ids("the sun"), greedy(2)).unwrap();
}

#[test]
fn http_queue_full_health_and_models() {
    let _g = gpu();
    let dir = tiny::llama("health", None);
    let mut e = engine(DType::F32, |c| c.max_waiting = 0);
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let (code, v) = http::json(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat","max_tokens":2}"#);
    assert_eq!(code, 503, "{v}");
    assert!(v["error"]["message"].as_str().unwrap().contains("full"));
    let (code, v) = http::json(addr, "GET", "/health", "");
    assert_eq!(code, 200, "{v}");
    assert_eq!(v["status"], "ok");
    assert_eq!(v["gpu_ok"], true);
    assert_eq!(v["num_waiting"], 0);
    assert_eq!(v["num_running"], 0);
    assert_eq!(v["loaded_bytes"], 0);
    let (code, v) = http::json(addr, "GET", "/v1/models", "");
    assert_eq!(code, 200);
    assert_eq!(v["data"][0]["id"], "t");
    assert_eq!(v["data"][0]["max_model_len"], 512);

    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let (code, v) = http::json(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat","max_tokens":3,"ignore_eos":true}"#);
    assert_eq!(code, 200, "{v}");
    let (_, v) = http::json(addr, "GET", "/health", "");
    assert!(v["loaded_bytes"].as_u64().unwrap() > 0);
    assert_eq!(v["models"][0]["loaded"], true);
}

#[test]
fn stream_disconnect_cancels_the_request() {
    let _g = gpu();
    use std::io::Read;
    let dir = tiny::llama("disconnect", None);
    let mut e = engine(DType::F32, |_| {});
    e.register("t", &dir).unwrap();
    let addr = http::start(e);
    let mut c = http::send(addr, "POST", "/v1/completions", r#"{"model":"t","prompt":"the cat","max_tokens":480,"ignore_eos":true,"stream":true}"#);
    let mut buf = [0u8; 256];
    assert!(c.read(&mut buf).unwrap() > 0);
    drop(c);
    let t0 = std::time::Instant::now();
    let stats = loop {
        let (_, v) = http::json(addr, "GET", "/stats", "");
        if v["total"]["num_requests_running"] == 0 && v["total"]["num_requests_waiting"] == 0 {
            break v;
        }
        assert!(t0.elapsed().as_secs() < 30, "request still running after disconnect: {v}");
        std::thread::sleep(std::time::Duration::from_millis(5));
    };
    let generated = stats["models"]["t"]["generated_tokens_total"].as_u64().unwrap();
    assert!(generated < 480, "disconnect did not cancel: {generated} tokens generated");
    assert_eq!(stats["models"]["t"]["requests_finished_total"], 0);
    assert_eq!(stats["models"]["t"]["kv_blocks_used"], 0);
}
