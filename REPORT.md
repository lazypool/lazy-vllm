# lazy-vllm v1 — final report

All four done criteria are met.
- **Token match:** every request matches my own Python reference exactly in f32, for every model in the matrix (§2).
- **A/B tests:** both deletion candidates were measured with raw numbers. The one that missed its threshold was deleted (§4).
- **Batching vs no batching:** on the 8-request fixture, continuous batching beats the no-batch baseline by 5.74× (§5).
- **Two families in one binary:** a single `lazy-vllm serve` process hosted Llama-3.2-1B and gemma-3-1b-it and served requests to both (§3).

**Is this just a vLLM rewrite?** Partly, and I want to say so plainly.
- **Model layer:** a port. Every adapter re-expresses forward semantics read from vLLM's `llama.py`, `qwen3.py`, `gemma2.py`, `gemma3.py`, `gpt2.py` and their norm and RoPE modules.
- **Engine:** my own code (scheduler, block pool, prefix index, registry), but built from ideas that are standard in vLLM v1: paged blocks, chained block hashes, recompute preemption and chunked prefill.
- **Different from vLLM:**
  - prefix-cache hits compare stored tokens, so a hash collision cannot reuse the wrong KV
  - several models share one byte budget, with LRU eviction of models that have nothing running
  - the code is far smaller: about 2,330 lines of Rust, of which the adapters are 11–179 lines each

## 1. RoPE scaling: what is actually delivered

The design note promised five variants: default, linear, dynamic, llama3 and yarn. Only part of that was delivered.

| Variant | Status |
|---|---|
| default | **Complete.** Tested end to end (SmolLM2, Qwen2.5, Qwen3, Gemma). |
| llama3 | **Complete.** Tested end to end on Llama-3.2-1B, whose config uses it (factor 32). |
| linear | **Partially wired.** Inverse-frequency and position scaling are implemented in `config.rs` and in `ref.py`. It is also reachable through Gemma3's global-layer config path. **No test exercises it.** |
| dynamic | **Not implemented.** The config parser rejects it at load (`rope_type dynamic not supported`). Calling it "partially wired" would overstate it. |
| yarn | **Not implemented.** Rejected at load, as above. |

Partial rotary (`partial_rotary_factor ≠ 1`) is also rejected at load.

## 2. The matrix as actually delivered

| Family / adapter | Checkpoint (pinned commit in `ref/golden/PROVENANCE.json`) | Config dimensions exercised |
|---|---|---|
| Llama: `llama.rs` | SmolLM2-135M | GQA 9:3, tied embeddings, θ = 1e4 |
| | Llama-3.2-1B | GQA 32:8, llama3 RoPE, tied embeddings, θ = 5e5 |
| | Qwen2.5-0.5B | GQA 14:2, QKV bias with no o_proj bias, tied embeddings, θ = 1e6 |
| Llama + `qwen3.rs` (11 lines) | Qwen3-0.6B | GQA 16:8, per-head q/k RMSNorm, `head_dim` 128 ≠ hidden/heads |
| Gemma: `gemma.rs` | gemma-2-2b | GQA 8:4, (1+w) RMSNorm, 4-norm sandwich layers, GeGLU-tanh, embeddings × √d, attention softcap 50, final softcap 30, alternating sliding window of 4096 |
| | gemma-3-1b-it | **MQA 4:1**, `head_dim` 256, q/k norm, 5:1 sliding window of 512, local/global RoPE base 1e4/1e6 |
| GPT-2: `gpt2.rs` | gpt2 | MHA, learned absolute positions (no RoPE), LayerNorm with bias, Conv1D weights, gelu_new |

**dtype:**
- **f32:** the exactness gate. Every model matches exactly.
- **bf16:** the serving dtype. Compared by the spot-check in §6.
- **f16:** untested. The design note said f16 would be rejected for Gemma; **that check was not implemented**, and `serve --dtype f16` is accepted for every model.

**Out of scope:** MoE, quantization, tensor parallelism, ALiBi, multimodal, partial rotary.

## 3. Test coverage per model (27 tests, all passing with `LV_REQUIRE_GOLDEN=1`)

| Test (per model) | SmolLM2 | Llama-3.2 | Qwen2.5 | Qwen3 | Gemma2 | Gemma3 | GPT-2 |
|---|---|---|---|---|---|---|---|
| batched: 8 requests at once, chunked prefill, exact f32 match | ✓ | ✓ (also with CPU sampling) | ✓ | ✓ | ✓ | ✓ | ✓ |
| prefix cache: one request at a time, exact hit counts asserted | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| preemption: 12-block pool, preemptions > 0, oversized request rejected | ✓ | ✓ | – | ✓ | **–** | ✓ | ✓ |
| sliding window forced to 8 on both sides (prompts of 7/8/9/17 tokens) | n/a | n/a | n/a | n/a | ✓ | ✓ | n/a |
| two-model engine, budget fits one, eviction | ✓ (with Qwen2.5) | ✓ (with Gemma3) | ✓ | – | ✓ (with GPT-2) | ✓ | ✓ |

**Gemma2's coverage, stated explicitly:**
- It has its **own** batched, prefix-cache and sliding-window tests (`gemma2_batched`, `gemma2_prefix`, `gemma2_window8`).
- It also appears in the cross-family pair (`cross_family_gemma_gpt2`).
- It does **not** have its own preemption test. Preemption code is shared across adapters and is exercised by five other models, including Gemma3 through the same `gemma.rs`. Still, Gemma2 itself was never run under preemption. Qwen2.5 has the same gap.

**Two families, one binary:** besides the tests, `lazy-vllm serve --model llama=… --model gemma=… --dtype bf16` served HTTP completions for both models from one process. Both answered "The capital of France is" with "Paris", and an unknown model name returned a 400 error.

**Design-note boundary tests not delivered as written:**
- **#8 (per-architecture Rust logit tests):** there is no Rust test that compares logits directly. This is covered indirectly by exact token match and the reference-vs-HF logit checks (§7).
- **#9 (EOS landing on a block boundary, and `max_tokens = 1`):** not tested. Every test uses `ignore_eos` and `max_new ≥ 16`.

## 4. A/B tests (deletion candidates)

Setup: RTX 4090, bf16. Each row is 1 warm-up run followed by 5 timed repeats, and the threshold is applied to the median.

| Mechanism | Workload | OFF, ms per decode step (raw, median in bold) | ON, ms per decode step (raw, median in bold) | ON/OFF | Keep if | Verdict |
|---|---|---|---|---|---|---|
| Custom CUDA paged-decode kernel | Llama-3.2-1B, 8 seqs, 1024-token context | 18.594 18.729 **18.777** 18.806 18.867 | 20.102 20.230 **20.409** 20.545 20.678 | **1.087** | ≤ 0.75 | **Deleted** |
| GPU greedy argmax | Qwen2.5-0.5B (vocab 151,936), 32 seqs | 37.770 38.341 **38.652** 39.063 39.162 | 14.153 14.209 **14.544** 14.584 14.626 | **0.376** | ≤ 0.95 | **Kept**, on by default |

**The deleted kernel.** It was a hand-written CUDA kernel compiled to PTX, launched through a candle custom op, and supported f32 and bf16.
- **Correctness:** with the kernel enabled, the Llama-3.2-1B 8-request fixture stayed token-identical.
- **Speed:** 8.7% slower than the baseline (gather plus batched cuBLAS matmul), against a required 25% speed-up.
- **Likely cause:** each thread block handled one query head and looped serially over keys for the V reduction. As a result, K and V were re-read once per query head in each GQA group, and the reduction had no tiling.
- **Not tuned after measuring,** per the rule.

It was removed before it was ever committed, so **its source is not in git history** and this measurement cannot be reproduced from the repository.

## 5. Baseline mechanisms (kept regardless; numbers for information)

Setup: Llama-3.2-1B, bf16, 1 warm-up run followed by 3 timed repeats.

| Mechanism | Workload | Result (raw, median in bold) |
|---|---|---|
| Continuous batching vs no batching | 8 requests × 128-token prompts × 128 new tokens | batched 690.4 **690.9** 692.4 tok/s vs sequential 120.4 **120.4** 121.0 tok/s → **5.74×** |
| Prefix cache | 7 requests sharing a 512-token prefix (+32 unique tokens, 32 new), cache warmed by one earlier request | ON 365.9 **368.0** 369.3 ms vs OFF 588.8 **594.2** 603.3 ms → **0.62×** |
| Chunked prefill (512-token budget) vs prefill-first | 8 decoding requests, then a 2048-token prompt arrives | p99 step latency 76.3 **78.3** 78.7 ms vs 302.3 **305.4** 312.6 ms. Throughput 2028 **2030** 2076 vs 1892 **1905** 1928 tok/s. The chunk size was not tuned. |

All timings in §4 and §5 come from the `bench` binary. Except for the deleted kernel, they were measured on code identical to the committed code apart from comments.

## 6. bf16 report — spot-check, not a gate

Scope: one run of each model's 8-request fixture in bf16 on the engine, compared with the reference run in bf16 (`cargo test --test bf16 -- --ignored --nocapture`). This is a spot-check; it is not a statistical matrix.

| Model | Exact | Diverged | First divergence: request@step (reference top-1/top-2 gap there) | Design rule (gap < 1e-2) |
|---|---|---|---|---|
| SmolLM2-135M | 1/8 | 7 | req0@7 (0.125), req1@7 (0.125), req2@13 (0.125), req3@3 (0), req4@18 (0), req5@1 (0), req6@12 (0.0625) | violated |
| Llama-3.2-1B | 5/8 | 3 | req3@10 (0), req5@10 (0), req6@10 (0) | holds |
| Qwen2.5-0.5B | 4/8 | 4 | req0@10 (0.125), req1@10 (0.125), req4@12 (0.125), req6@38 (0) | violated |
| Qwen3-0.6B | 5/8 | 3 | req3@1 (0.0625), req5@0 (0.0625), req6@29 (0) | violated |
| gemma-2-2b | 8/8 | 0 | – | holds |
| gemma-3-1b-it | 6/8 | 2 | req4@9 (0.125), req7@10 (0.125) | violated |
| gpt2 | 2/8 | 6 | req0@3 (0), req1@3 (0), req2@2 (0), req4@2 (0), req5@16 (0), req6@19 (0.5) | violated |

**The rule fails for 5 of 7 models as written.** I report it as failed rather than loosening it after the fact.

**My reading, which I have not verified:** every reference gap at a divergence is 0, 0.0625, 0.125 or 0.5. Those are multiples of bf16's spacing at typical logit magnitudes (0.0625 for |x| in [8,16), 0.125 for [16,32), 0.5 for [64,128)). So each divergence is a tie or near-tie of at most about 2 bf16 units, and the 1e-2 threshold is finer than bf16 logits can resolve. I did not record logit magnitudes, so the units-of-spacing reading is inferred from the gap values alone.

The rule should have been stated in units of bf16 spacing. f32 remains the exactness gate.

## 7. Provenance

`ref/golden/PROVENANCE.json` has one entry per golden file:
- model repo and pinned HF commit, taken from the `.source.json` written by the download tool
- torch 2.11.0+cu130 and transformers 5.8.1
- git blob hashes of `ref.py`, `make_fixture.py` and the fixture file
- dtype, config override, device and date

The f32 golden files were regenerated with the provenance-recording `ref.py` and were byte-identical to the previously committed ones. The bf16 files were generated by a later `ref.py` (blob `7124c28`; the f32 files record `175c9cd`) that also stores per-step margins.

| Model | Repo @ commit | Reference vs HF, max abs logit diff (f32, 64 tokens, eager attention) |
|---|---|---|
| SmolLM2-135M | HuggingFaceTB/SmolLM2-135M @ 93efa2f | 3.2e-5 |
| Llama-3.2-1B | unsloth/Llama-3.2-1B @ 9535bd9 | 4.3e-4 |
| Qwen2.5-0.5B | Qwen/Qwen2.5-0.5B @ 060db64 | 3.6e-5 |
| Qwen3-0.6B | Qwen/Qwen3-0.6B @ c1899de | 7.2e-5 |
| gemma-2-2b | unsloth/gemma-2-2b @ 2531994 | 7.7e-5 |
| gemma-3-1b-it | unsloth/gemma-3-1b-it @ 5b11413 | 2.1e-4 |
| gpt2 | openai-community/gpt2 @ 607a30d | 2.0e-4 |

**HF check uses eager attention.** HF's default SDPA attention silently drops Gemma2's attention softcap; it differed by 0.50 from the reference, while eager attention differed by 7.7e-5. vLLM applies the softcap, so the HF check uses eager attention.

## 8. The SKIP-as-PASS bug

**The bug.** If a test's model folder or golden file was missing, the shared helper printed `SKIP` and returned early, so the test was counted as **passed**.

**Tests it invalidated.** One full-suite run was affected: the run I made after moving the weights, to show the move changed nothing. In that run, 6 of the 21 tests reported as passing never ran, because Gemma3's golden files and GPT-2's golden file did not exist yet:
- `gemma3_batched`, `gemma3_prefix`, `gemma3_tiny_pool`, `gemma3_window8`
- `cross_family_llama_gemma`, `cross_family_gemma_gpt2`

So that run confirmed only 15 tests. I found this before reporting the run as evidence, and no earlier run reported a skipped test as passing.

**The fix** (`699b2d3`). With `LV_REQUIRE_GOLDEN=1`, a missing model or golden file fails the test. All later runs on the GPU box set it. All 6 tests have since run for real and pass.

## 9. Remaining risks

- **Speed is far from vLLM.**
  - One sequential decode step of a 1B model takes about 8.3 ms. candle launches each operation separately: there is no kernel fusion and no CUDA graphs.
  - Prefill attention loops over sequences one at a time.
  - A 512-token prefill step takes about 78 ms.
- **Non-greedy sampling is slow and untested against a reference.**
  - The CPU sampling path copies the full logits (about 24 ms for 32 × 152k values).
  - Temperature, top-k and top-p have no golden comparison, only greedy does.
- **Gaps from the design note:** no f16 guard for Gemma, no EOS-on-block-boundary or `max_tokens = 1` test, no Gemma2 or Qwen2.5 preemption test, linear RoPE untested, dynamic and yarn RoPE absent.
- **Sliding-window layers keep every KV block.** Blocks that fall outside the window are never freed, so memory use grows like a full-attention model.
- **Server failure handling is blunt.** If an engine step errors, all queued and running work is dropped and loaded models are unloaded.
- **The test environment does not survive a restart.**
  - The remote toolchain and build directory are on non-persistent storage. Only the model directory persists.
  - Tests need the GPU box: the f32 goldens take about 10 GB of GPU memory for Gemma2.
