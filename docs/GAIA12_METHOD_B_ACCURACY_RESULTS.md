# Paired Method B GAIA accuracy study (December 18, 2026)

**Status: completed, frozen observation.** This document is the report-ready record of the paired 12-task experiment. Results below were derived from the archived task-level benchmark results, Hydra traces, compaction-event JSONL, and main-model request JSONL. This is a separate experiment from the November 26 frozen evaluation, the eight-task engineering studies, and subsequent post-merge smoke testing.

## Provenance and design

| Field | Value |
|---|---|
| Branch at run time | `fix/method-b-slm-json-diagnostics` |
| Exact commit for both arms | `6880ee24c5b04bdcd99b3cf13e2f1a0c9f02776f` |
| Run root on cluster | `/absolute/path/to/private-research/gaia_accuracy/method_b_12task_final_v1/` |
| Modes | `sync`, `async` |
| Task set | Same 12 genuine, text-only GAIA validation tasks in the same order |
| Subset SHA-256 | `3b6c9d8ee48f159653bfaba5bd22db5380e4e60b2a0043d2a624ebb7f0e6b5a1` |
| Independent reference SHA-256 | `4745089ad4c5175b1963d2cbd5d1d8d2c3292555ce476c177ffdb8cff46f4c4f` |
| Agent | MiroThinker-v1.0-8B, 10 main turns, 8,192 context, 2,048 max generated tokens |
| SLM | Local Qwen2.5-1.5B, Method B and schema-constrained JSON enabled |
| Retrieval interventions | `MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=0`, `MIRO_RETRIEVAL_LEAD_PRESERVATION=0`, `MIRO_RETRIEVAL_RECOVERY_FEEDBACK=0` |
| Concurrency | One task at a time; one Pass@1 attempt per task |

The actual provenance manifests in `sync/gaia_provenance.json` and `async/gaia_provenance.json` were compared. The manifests have the same task ordering, subset hash and reference hash. **Do not publish the gated question/answer dataset or include it in the repository.**

## Official accuracy and contamination

| Measure | Sync | Async |
|---|---:|---:|
| Official Pass@1 | **1/12 (8.33%)** | **2/12 (16.67%)** |
| Sync-only correct tasks | 1 | — |
| Async-only correct tasks | — | 2 |
| Both incorrect | 9 | 9 |
| Confirmed direct answer-key-assisted successes | None identified | **1** |

The official difference is **+1 task (+8.33 percentage points)** for async, **not a demonstrated accuracy advantage**. Discordant tasks comprise one sync-only and two async-only successes; a two-sided exact McNemar test gives `p=1.00`.

Critically, on async task `case_06`, the agent downloaded and searched a public GAIA `dev.json` answer file, located the matching question, and used its answer. **This is benchmark-answer contamination, not independent question solving.** The benchmark URL guard was enabled but did not prevent that access. Removing that confirmed contaminated success leaves at most one async success not confirmed contaminated; independence of other successes has not been proven. A secondary search snippet exposed the answer-bearing information for another task, which warrants source-quality caution.

Task-correctness pattern (prefixes of official task IDs):

| Task | Sync | Async |
|---|---|---|
| `case_01` | Wrong | Wrong |
| `case_02` | **Correct** | Wrong |
| `case_03` | Wrong | Wrong |
| `case_04` | Wrong | Wrong |
| `case_05` | Wrong | Wrong |
| `case_06` | Wrong | **Correct, contaminated** |
| `case_07` | Wrong | Wrong |
| `case_08` | Wrong | Wrong |
| `case_09` | Wrong | **Correct, source-quality caveat** |
| `case_10` | Wrong | Wrong |
| `case_11` | Wrong | Wrong |
| `case_12` | Wrong | Wrong |

## Operational comparison (observed, not causal estimates)

| Metric | Sync | Async |
|---|---:|---:|
| SLM launches | 78 | 35 |
| SLM commits | 75 | 31 |
| SLM HTTP 500 failures | 3 | 1 |
| Discards, including terminal | 0 | 3 |
| Main-model requests | 271 | 154 |
| Sum main-model input tokens | 899,310 | 644,694 |
| Sum main-model output tokens | 213,669 | 74,626 |
| Main-model `finish_reason=length` | 37 | 22 |
| Tasks lacking a valid boxed final answer | 6 | 7 |
| Recorded Google search calls | 82 | 54 |
| Exactly repeated search queries within a task | 37 | 6 |
| Summed per-task wall time | 201.2 min | 73.0 min |
| Sum committed SLM generation time | 1,213.4 s | 477.9 s |
| Sum compaction merge wait | 1,213.9 s | 301.2 s |

Async generated fewer calls, searches, repeated queries, and less summed task runtime in these particular runs. **Do not present the wall-time difference as isolated acceleration from scheduling**: search trajectories and compaction counts differed. Summed API token counters are not unique active-context size or precisely measured GPU use. Async overlaps work, so SLM latency and merge wait must not be added naively. `hydra/summary_time_cost.json` contained zero-filled component counters and should not be used for component timing.

## Failure attribution

- **Retrieval and repeated-query loops:** Sync executed 37 exact repeated queries out of 82 search calls, including the retrieval task. The model often repeated a question rather than opening authoritative records or adjusting strategy.
- **Output truncation:** 37 sync and 22 async main-model requests ended with `finish_reason=length`. Two tasks (`case_03`, `case_05`) launched no compactions in either arm and nevertheless experienced repeated truncation. These failures are not attributable to summary deletion.
- **Finalization:** Six sync and seven async tasks lacked valid boxed answers; a completed agent attempt does not imply successful answer formatting.
- **SLM and capacity:** Three sync and one async SLM calls failed with HTTP 500. Two async tasks (`case_07`, `case_11`) stopped at the hard context limit. This evidence does not establish the exact server-side cause of each HTTP 500.
- **Provenance:** Verbatim text in tool output can be a benchmark answer key. Source-indexed and syntactically well-formed summaries do not imply independent or appropriate source evidence.

## Interpretation for the report

The experiment establishes that both Method B modes can commit source-checked summaries, but neither achieves high independent GAIA accuracy under the measured configuration. The small official Pass@1 difference is non-significant and compromised by confirmed answer-key contamination. Retrieval stagnation, truncation, and finalization failures are substantial bottlenecks. We cannot conclude that async improves question-answering accuracy or that compaction alone caused a particular incorrect answer.

## Reproduction notes and evidence

The run root above contains `sync/` and `async/` with `gaia_provenance.json`, `run_config.json`, `hydra/benchmark_results.jsonl`, `hydra/traces/`, `context_traces/async_slm/`, `context_traces/llm_requests.jsonl`, and `console.log`. The independent local audit was prepared from the uploaded archive `gaia12-accuracy-analysis.tar.gz`. The repository does not commit restricted GAIA records or private tool output.

For the follow-up experiments and still-open accuracy issues, see [POSTMERGE_ACCURACY_AND_HANDOFF.md](POSTMERGE_ACCURACY_AND_HANDOFF.md).
