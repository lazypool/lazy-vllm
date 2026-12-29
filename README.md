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

Pure-decode steps replay per-batch-size CUDA graphs, all captured when the
model loads; prefill and mixed steps run eagerly. `--max-batch-tokens` (default
512) caps the tokens one step computes. Models load on their first request. When the byte budget is full, the least
recently used model with no running requests is evicted (its prefix cache goes
with it). Its queued requests wait and reload it later.

### Endpoints

| Method | Path | |
|---|---|---|
| POST | `/v1/completions` | `prompt` (text or a list of token ids) or `prompt_ids` |
| POST | `/v1/chat/completions` | `messages` with roles `system`, `user`, `assistant` |
| GET | `/v1/models` | `id` and `max_model_len` per model |
| GET | `/v1/models/{id}` | one model object; 404 when unknown |
| POST | `/tokenize` | `prompt` (or `messages`) to `tokens`, `count`, `max_model_len`; `add_special_tokens` defaults to true |
| POST | `/detokenize` | `tokens` to `prompt` text; `skip_special_tokens` defaults to true |
| GET | `/health` | queue depth, running count, loaded bytes, device probe (`gpu_ok`); 503 when the probe fails |
| GET | `/metrics` | Prometheus text: per-model gauges, `*_total` counters, latency histograms |
| GET | `/stats` | the same data as JSON, with a summed `total` |

Request fields for both completion endpoints:

| Field | Default | |
|---|---|---|
| `max_tokens` | 16 | `max_completion_tokens` is accepted too |
| `temperature` | 0 | 0 = greedy (argmax) |
| `top_k`, `top_p`, `min_p` | 0, 1.0, 0 | `min_p` drops tokens below `min_p` x the top probability, before top-k/top-p |
| `repetition_penalty` | 1.0 | counts prompt and output tokens |
| `frequency_penalty`, `presence_penalty` | 0 | count output tokens only |
| `logit_bias` | none | `{"<token id>": bias}` |
| `stop` | none | string or list; the stop string is cut from the returned text |
| `seed` | 0 | per-request sampling stream |
| `ignore_eos` | false | |
| `logprobs` | none | completions: number of top tokens (0-20); chat: boolean |
| `top_logprobs` | 0 | chat only: number of top tokens to return (0-20), needs `logprobs: true` |
| `stream` | false | server-sent events, one frame per token, then `data: [DONE]` |
| `stream_options.include_usage` | false | adds a final frame with empty `choices` and `usage` |
| `n` | 1 | other values are a 400 |

Under greedy decoding (`temperature` 0) the penalties, `min_p` and `logit_bias`
have no effect; stop strings still apply.

Responses follow the OpenAI shape: `id` (`cmpl-N` or `chatcmpl-N`), `object`,
`created`, `model`, one entry in `choices` and `usage` (`prompt_tokens`,
`completion_tokens`, `total_tokens`, `prompt_tokens_details.cached_tokens`).
Each choice carries `token_ids`, `finish_reason` (`stop`, `length`, or `abort`
for a cancelled request) and `stop_reason` (`"eos"` or the matched stop string).
With logprobs enabled, completions return `tokens`, `token_logprobs`,
`top_logprobs` and `text_offset`, and chat returns `content` entries with
`token`, `logprob`, `bytes` and `top_logprobs`; streaming frames carry one
step each. Logprobs are taken from the distribution the sampler used (penalties
and temperature applied, raw logits for greedy).
Errors are `{"error": {"message", "type", "code"}}`. Chat
templates are recognised by family (ChatML, Llama 3, Gemma) and rendered
natively, not evaluated as Jinja; any other template is a 400. A streaming
client that disconnects cancels its request and frees its KV blocks. Each
model's waiting queue holds at most 256 requests; beyond that, requests get 503.

```sh
curl -sN localhost:8000/v1/chat/completions \
    -d '{"model":"gemma","messages":[{"role":"user","content":"Name a river."}],"max_tokens":32,"stream":true}'
```

## Tests

Golden outputs come from `ref/ref.py`, an independent torch implementation
that uses no KV cache and is checked against HF `transformers`:

```sh
python ref/make_fixture.py $M/<model> ref/golden/fixture-<model>.json
python ref/ref.py golden $M/<model> ref/golden/fixture-<model>.json ref/golden/<model>-f32.json f32
LV_MODELS=$M cargo test --release --features cuda
```

Tests whose model directory or golden file is missing are skipped and print `SKIP`;
set `LV_REQUIRE_GOLDEN=1` to make that a failure instead. Server, sampling,
lifecycle and metrics tests run on a small random-weight model the tests
generate themselves, so they need no checkpoint and run on CPU too.
