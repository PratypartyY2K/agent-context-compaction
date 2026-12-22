# Prefix-cache evaluation

Separate from the frozen GAIA evaluation. Experimental code revision f78c592; final regression reported 156 passed and syntax checks passed. Results below are transcribed from the project experiment discussion and operator reports; raw archives must be retained and independently checked before publication. No raw restricted benchmark data is included.

## Setup and correctness

RTX A4500 (20470 MiB), MiroThinker-v1.0-8B NF4, FP16 KV, Transformers 4.53.3, PyTorch 2.5.1+cu124; SLM resident. Single cache slot, 4096 retained tokens. Verification enabled for diagnostics, intended disabled for timing.

A repeated 38-token prompt reused 37 tokens; the forward hook observed one new input token, correct cache positions and full attention mask. Explicit cache disable reset the slot. All five requests returned Paris. A 7216-token prompt retained 4096 tokens with logical and backing storage both 603979776 bytes (576 MiB). Sampling controls were exercised; thinking-on sampled responses exhausted the 256-token budget, so this is structural validation, not answer accuracy.

Ten multi-turn cases covered identical, appended, shortened, modified and unrelated histories in both thinking modes. Nine matched exactly. The thinking-on shortened history differed reproducibly: six of six targeted comparisons differed, while identical-history comparisons matched six of six. At budget 256 both shortened and baseline paths returned the same final answer in three trials, with 94 versus 95 generated tokens. Direct KV comparison of 26 shared tokens across 36 layers showed differences before cropping; cropping itself was exact. Next-logit max absolute difference 0.130859375, mean absolute 0.0216832, relative L2 0.0072903; argmax equal. This supports a finite-precision prefill-shape explanation but does not establish the cause at the later divergence token.

## Synthetic A/B benchmark

Three trials per combination of thinking on/off and generation budget 1/512, five requests per pass, 60 paired requests. Greedy decoding, fixed histories within pairs. Original harness measured off first; warm turns B1–B4 excluded cold first request.

| Budget | Thinking | Mean all-turn off/on ms | Warm off/on ms | Warm speedup |
|---|---|---|---|---|
| 1 | off | 1763 / 1154 | 1878 / 1112 | 1.69x |
| 1 | on | 1813 / 1182 | 1930 / 1139 | 1.69x |
| 512 | off | 6359 / 5746 | 6385 / 5620 | 1.14x |
| 512 | on | 28980 / 28547 | 29579 / 29043 | 1.02x |

Reported exact output matches 56/60; four mismatches in 512-token thinking-on condition, where all responses reached the length limit. All warm requests reused the 4096-token cap. One-token latency is a prefill-dominated proxy, not measured TTFT. Longer decode workloads dilute the benefit.

Counterbalanced follow-up used the revised harness, seed 598, one-token budget, five turns, both thinking modes and both pass orders (20 paired requests). Reported warm speedups: thinking off 1.696x off-first and 1.721x on-first; thinking on 1.699x and 1.711x. All 20 outputs matched. Do not pool harness versions.

## Frozen compaction replay

Original primary study run 20261130-230823-087020, six histories (three shipment, three laboratory), five blocks each. Use off/k0, sync/k2 and async/k2, each with cache off/on. Sync commits C1/C4 at B0/B3; async commits at B1/B4. Replay effective post-commit contexts at those blocks and ordinary active snapshots otherwise. Validate manifest hashes, continuity, commit hashes and final context. Fixed system prompt and original messages; generated replies not fed back. Greedy thinking-on, one-token budget, alternating cache pass order across histories. 180 measured requests plus 36 reset/warm-up requests. No new SLM calls or GAIA tasks.

Reported aggregate results (latency is mean sum of five requests per history, tokens summed across 30 requests per configuration):

| Mode | Cache | Latency ms | Logical tokens | Reused | New |
|---|---|---:|---:|---:|---:|
| off | off | 3514.06 | 74058 | 0 | 74058 |
| off | on | 1446.23 | 74058 | 52878 | 21180 |
| sync | off | 1515.64 | 26451 | 0 | 26451 |
| sync | on | 1039.85 | 26451 | 12415 | 14036 |
| async | off | 2315.94 | 44871 | 0 | 44871 |
| async | on | 1535.18 | 44871 | 20581 | 24290 |

Sync plus cache reduced latency 70.41% (3.38x) and new prompt tokens 81.05% versus baseline. Cache alone reduced latency 58.84%; async plus cache reduced it 56.31%, but was 6.15% slower than cache alone. Cache improved each mode relative to its own uncached counterpart. Compaction reduces logical context but rewriting early history can invalidate reusable KV entries; delayed async commits also retain longer contexts. This is not a live end-to-end sync/async comparison: SLM computation and overlap are excluded.

Reported 180/180 completed and 90/90 paired output matches, all single-token thinking markers, not evidence of reasoning or task accuracy. First sync commit precedes the first measured request, so its direct invalidation cost is not observed.

## Reproduction

From agent/apps/miroflow-agent, use the existing inference environment and local server. Set MIRO_PREFIX_CACHE=0, MIRO_PREFIX_CACHE_MAX_TOKENS=4096, MIRO_PREFIX_CACHE_VERIFY=0. Synthetic benchmark: python inference/bench_prefix_cache.py --max-tokens 1 --thinking off --turns 5 --first-tokens 2500 --tool-tokens 400 --seed 598 --order off-first --out NEW.json (vary budget, thinking, seed and order as above). Replay: python inference/bench_compaction_prefix_cache.py --source ORIGINAL_STUDY --dry-run, then replace --dry-run with --out NEW.jsonl. Expected 18 sequences, 180 requests, 182 JSONL records. Preserve logs, raw JSON/JSONL, environment and revision metadata separately.

## Limitations and reporting

Single GPU, single slot, serialized requests, six synthetic histories from two families, fixed k2 schedule, one replay per configuration/history. No direct TTFT, peak memory profile, live agent latency or new task accuracy measurement. Retained memory is not peak memory. Exact greedy equivalence is not guaranteed. Timing environment and raw archives need independent verification for publication; reported numbers are not a fresh audit of the archives. Frozen GAIA16 sync 4/16 and async 5/16 remain unchanged and must not be attributed to prefix caching. Keep default disabled pending review.
