# SLM constrained decoding: speed and reliability

Constrained (schema-enforced) decoding of the SLM summary roughly halves SLM generation speed. In return, it removes the malformed-JSON compaction failures seen with instruction-only JSON. This note records the measurements behind that statement.

## Setup

Both runs used the same 8 GAIA validation text tasks, the same machine and the same source, one after the other. They differ only in the SLM output flags.

| Setting | Value |
|---|---|
| Hardware | One NVIDIA RTX A4500 (20 GB), shared by the main model and the SLM |
| Main model | MiroThinker-v1.0-8B, 4-bit NF4, greedy decoding |
| SLM | Qwen2.5-1.5B-Instruct, 4-bit, Transformers server (`async_slm_bundle/slm_server.py`) |
| Compaction mode | `async`, blocking main-model client (`llm.async_client=false`) |
| Context budget | 16,384 tokens; compaction trigger 10,000; hard input limit 16,000 |
| Turns | 10 main-agent turns |
| SLM summary cap | 768 tokens; evidence budget 2,304 characters |
| Final-answer mode | `robust` |

| Condition | SLM output flags |
|---|---|
| **Unconstrained** | `MIRO_SLM_STRUCTURED_JSON=0`, Method B off. The SLM is asked for JSON in the prompt only. |
| **Constrained** | `MIRO_SLM_STRUCTURED_JSON=1` (schema enforced token by token with `lm-format-enforcer`), `MIRO_ASYNC_SLM_METHOD_B_ENABLED=1`, `MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP=1`, `MIRO_ASYNC_SLM_TASK_AWARE_VIEW=1` |

## Results

| Metric | Unconstrained | Constrained |
|---|---|---|
| Compactions launched | 9 | 7 |
| Committed | 7 | 6 |
| Failed | **2** | **0** |
| Discarded at task end (task finished first) | 0 | 1 |
| SLM prompt tokens, median | 9,747 | 8,990 |
| SLM output tokens, median | 224 | 202 |
| SLM latency per compaction, median (range) | **8.7 s** (5.8–14.6) | **16.8 s** (14.4–23.1) |
| SLM throughput, median (range)¹ | **24.1 tok/s** (17.7–28.3) | **11.9 tok/s** (8.5–13.5) |
| Context reduction per commit, median (range) | 57% (52–66%) | 59% (55–63%) |
| Merge wait, median² | 6.6 s | 15.0 s |
| GAIA accuracy (pass@1) | 2/8 | 2/8 |

¹ Output tokens divided by total request latency, which includes prompt processing. Prompt and output sizes are similar in both conditions, so the difference comes from decoding.

² With the blocking main-model client, the SLM request can only progress while the agent awaits a tool call. Merge wait therefore follows SLM latency closely.

### Failures in the unconstrained run

| Failure | Cause | Effect on the task |
|---|---|---|
| `SLM JSON must be an object` | The SLM's free-form output was not a JSON object. | Compaction retried later and committed. |
| `Required evidence exceeds summary budget` (3,081 > 2,304 characters) | Required evidence contained repeated identical quotes. | No compaction; the context reached the hard limit at turn 5 and the task ended **without an answer**. |

Schema enforcement rules out the first failure type: the server rejects any output that does not match the schema. The second failure is not a decoding problem. The constrained condition's exact-evidence deduplication (`MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP`) collapses repeated quotes, which is the more likely reason it did not recur.

## Interpretation

- **Speed:** constrained decoding about doubles SLM latency (median 8.7 s → 16.8 s) and halves throughput (24.1 → 11.9 tokens/s). The likely cost is the per-token token-filtering step that `lm-format-enforcer` runs in Python on every generated token.
- **Reliability:** no compaction failed under the constrained condition (0 of 7, against 2 of 9 unconstrained). One unconstrained failure cost a task its answer.
- **Compression:** context reduction is about the same in both conditions (median 57% and 59%).
- **Accuracy:** 2/8 in both. With 8 tasks and live web search, accuracy cannot separate the two conditions. The two runs got different tasks right.

## Limitations

- **Sample size:** one run per condition on 8 tasks, giving 7 and 6 committed compactions. The medians are indicative only.
- **Combined flags:** the constrained condition also enables Method B, deduplication and the task-aware view. Only the malformed-JSON failure can be attributed to constrained decoding alone.
- **Blocking client:** both runs used it. With a non-blocking client (`async` and `truly_async` in the current source), SLM latency overlaps main-model generation, so the slowdown matters less end to end. The two models then also share the GPU at the same time, which these runs do not measure.
- **Evidence-guard version:** both runs used the earlier evidence guard, which classified any tool result containing words such as "error" as a failure. This affects which quotes were kept, not the timing.

## Source data

| Condition | Benchmark results | Context traces |
|---|---|---|
| Unconstrained | `gaia-validation-text-103_2026-12-17_18-36-46` | `context_traces/reproduction/async/<run>/async_slm/*/compaction_events.jsonl` |
| Constrained | `gaia-validation-text-103_2026-12-17_17-49-34` | same layout |

All figures come from `slm_committed`, `slm_failed` and `slm_launch` events: `slm_latency_ms`, `merge_wait_ms`, `slm_usage`, and `before_tokens`/`after_tokens`.
