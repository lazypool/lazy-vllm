# lazy-vllm

A small Rust inference engine: continuous batching, paged KV blocks, prefix
sharing, and several models in one process with lazy loading and LRU eviction.
Model code is ported from vLLM's `model_executor/models` (forward semantics only);
the engine is independent.

## Build

```sh
cargo build --release                  # CPU
CUDA_COMPUTE_CAP=89 cargo build --release --features cuda  # CUDA (nvcc builds kernels/*.cu)
```

## Serve

```sh
target/release/lazy-vllm serve --model llama=/models/Llama-3.2-1B --model gemma=/models/gemma-3-1b-it \
    --dtype bf16 --budget-gb 20 --addr 0.0.0.0:8000
curl -s localhost:8000/v1/completions -d '{"model":"gemma","prompt":"The river","max_tokens":32}'
```

Pure-decode steps replay per-batch-size CUDA graphs (captured on first use);
prefill and mixed steps run eagerly. Models load on their first request. When the byte budget is full, the least
recently used model with no running requests is evicted (its prefix cache goes
with it). Its queued requests wait and reload it later.

## Tests

Golden outputs come from `ref/ref.py`, an independent torch implementation
that uses no KV cache and is checked against HF `transformers`:

```sh
python ref/make_fixture.py $M/<model> ref/golden/fixture-<model>.json
python ref/ref.py golden $M/<model> ref/golden/fixture-<model>.json ref/golden/<model>-f32.json f32
LV_MODELS=$M cargo test --release --features cuda
```

Tests whose model directory or golden file is missing are skipped and print `SKIP`;
set `LV_REQUIRE_GOLDEN=1` to make that a failure instead.
