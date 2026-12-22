# Completed paired GAIA16 evaluation

**Status:** completed, frozen measurement. This report documents a matched 16-task, text-only GAIA validation comparison of synchronous and asynchronous SLM context compaction. It is a separate study from the earlier ten-task four-mode evaluation, twelve-task Method B evaluation, and synthetic fixed-history replay studies. Do not aggregate their denominators.

## Provenance and protocol

- Both arms used the **same 16 ordered task IDs**, the same subset and independently supplied reference hashes, and the same experimental code revision `9a6ab6de1186d40543ca0eea028c282f553d2756`. The source and reference SHA-256 values were `dabfec35e275055ecd011a07619a8c8405345e0a708c5e459d80397cc433474f` and `4745089ad4c5175b1963d2cbd5d1d8d2c3292555ce476c177ffdb8cff46f4c4f`, respectively. Matching hashes and records do not independently authenticate the provenance of the supplied trusted reference.
- MiroThinker-v1.0-8B was the main agent and Qwen2.5-1.5B the compactor, sharing one RTX A4500. Main context budget: 8192; main generation cap: 2048; maximum main-agent turns: 10; one task at a time. The SLM trigger was 4200 estimated tokens; hard input 6900; output reserve 900; summary cap 512; evidence budget 2500 characters; rendered view max 800 estimated tokens. Source-backed validation, structured JSON, exact-evidence deduplication and task-aware rendering were enabled. The retrieval-intervention flags were disabled.
- `MIRO_FINAL_ANSWER_NONTHINKING` was enabled for selective **post-truncation final-answer recovery**; ordinary agent reasoning remained thinking-enabled. Both arms used identical flags except the compaction mode. The evaluation logs contain a small number of non-thinking finalization requests; the study does **not** isolate their causal contribution.
- Raw GAIA questions, reference answers, and full tool traces are **not included in this document**. Measurements were recalculated from the uploaded completed private `sync/` and `async/` archive: per-task benchmark-results JSONL; main-model request JSONL; and SLM compaction-event JSONL. This document preserves only aggregate observations.

## Paired task correctness

| Metric | Sync | Async |
|---|---:|---:|
| Scored tasks / attempts | 16 / 16 | 16 / 16 |
| Official Pass@1 | **4/16 (25.00%)** | **5/16 (31.25%)** |
| Tasks correct in both arms | 4 | 4 |
| Tasks correct in only this arm | 0 | 1 |
| Tasks incorrect in both arms | 11 | 11 |

The only discordant success favored async. A 6.25-percentage-point difference on sixteen tasks does **not** establish an accuracy improvement, especially with live-search trajectory variation. The raw scorer treated both responses on one unit-sensitive answer as incorrect; this report retains the official score rather than regrading it.

## Recorded request and compaction metrics

| Metric | Sync | Async |
|---|---:|---:|
| Main-model requests | 229 | 161 |
| Sum main-model prompt tokens | 779,229 | 709,139 |
| Sum main-model completion tokens | 201,073 | 62,267 |
| Requests with `finish_reason=length` | 57 | 14 |
| SLM launches | 65 | 68 |
| Successful SLM commits | 59 | 62 |
| SLM failures | 6 | 3 |
| Compactions discarded when task ended | 0 | 3 |
| Mean estimated context tokens before commit | 5,026.3 | 6,166.0 |
| Mean estimated context tokens after commit | 3,130.1 | 4,409.3 |
| Mean per-commit estimated context reduction | 37.3% | 28.6% |
| Mean SLM latency per committed event | 13.89 s | 15.52 s |
| Mean merge wait per committed event | **13.90 s** | **2.53 s** |
| Committed events with post-snapshot delta messages | 0/59 | 62/62 |
| Sum event-level restored tool excerpts | 230 | 93 |

Every sync commit had zero post-snapshot delta messages. Every async commit recorded two delta messages. The 81.8% smaller observed mean merge wait in async measures **agent blocking at the compaction checkpoint**, not overall GPU compute reduction. Async before/after context sizes include post-snapshot messages; thus these context-reduction figures are not a matched constant-input compression comparison. Restored excerpt counts are summed over events and may count evidence repeatedly; they are not distinct task facts or proof of external factual truth.

Summed per-task request-span elapsed times were approximately 185.4 min (sync) and 64.0 min (async). Because agent search trajectories, generated-token counts, and tool calls differed substantially, this must **not** be called a causal end-to-end speedup from scheduling.

## Interpretation and limitations

The paired run demonstrates an operational asynchronous merge path: the SLM works from a frozen snapshot while the agent continues, and successful commits preserve post-snapshot delta messages under the implementation's merge checks. Agent blocking was lower even though SLM service latency was somewhat higher. Main-agent answer accuracy remained modest in both arms. Output truncation, failed SLM requests, evidence-budget limitations, and retrieval/reasoning errors remain important bottlenecks.

The results are **single-run observations** on a small matched set, with no independent off-mode arm under identical GAIA16 settings. They cannot establish that compaction preserves baseline GAIA accuracy, that async raises accuracy, or that two model kernels execute simultaneously. Distinguish these data from the controlled six- and fifteen-history replay studies and the three-trial fixed-request scheduler microbenchmark.

## Reproducibility status

The locked run is anchored to the historical experiment commit, not the later cleanup commit on the PR branch. Its private raw archive should be retained outside any public repository. The experiment protocol and launcher are in `docs/GAIA16_FINAL_PAIRED_PROTOCOL.md` and `agent/apps/miroflow-agent/run_gaia16_final.sh`; they have subsequently received cleanup edits and must not be described as byte-identical to the code used by the frozen run.
