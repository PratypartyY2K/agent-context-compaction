# Evaluation and Results Index

This page maps the project's **separate experimental studies** to their detailed methods, original result tables, and reproducibility notes. Consult the linked study record for denominators and limitations rather than aggregating scores from different workloads or configurations.

## Controlled context-compaction studies

| Study | Question addressed | Detailed results |
|---|---|---|
| Repeated compaction on six fixed tool-observation histories (54 conditions) | How does 0–4 successive compactions affect context size, literal retention, and task completion? | [Primary study](PRIMARY_STUDY.md) |
| Source-grounded evidence-preserving policy on the same six histories | Can source-backed evidence retention improve task correctness after four compactions? | [Policy comparison, aggregates and conditions](../evaluation/closeout/cse597_final/revised_k4/summary.json) |
| Fifteen additional synthetic histories: document synthesis, financial reconciliation, scheduling | How reliable is evidence retention across distinct workloads? | [Robustness report](../evaluation/closeout/cse597_final/robustness_15/ROBUSTNESS_REPORT.md), [condition records](../evaluation/closeout/cse597_final/robustness_15/robustness_results.jsonl), [manifest](../evaluation/closeout/cse597_final/robustness_15/manifest.json) |
| Follow-up compaction and finalization interventions | Which failures are caused by SLM structure, evidence constraints, or answer generation? | [Intervention study](../evaluation/closeout/cse597_final/intervention/INTERVENTION_REPORT.md), [selected-case finalization study](../evaluation/closeout/cse597_final/finalization/FINALIZATION_REPORT.md) |

These are **fixed-history synthetic evaluations**, not live-agent GAIA accuracy measurements. The revised six-history and robustness studies are follow-ups to the earlier policy; their results must retain the corresponding run conditions and definitions.

## Scheduling and systems measurements

| Study | Question addressed | Detailed results |
|---|---|---|
| Fixed-compute request scheduling, three paired trials | How do sequential and concurrent main-model/SLM requests affect wall time and blocking? | [Trial CSV](../evaluation/closeout/overlap_trials.csv), [summary](../evaluation/closeout/overlap_summary.txt) |
| Historical four-mode live-agent study: off, native, sync, async; ten GAIA text tasks per mode | What happens to agent timing, compaction events, and task accuracy in actual tool-using trajectories? | [Frozen results summary](../evaluation/closeout/RESULTS_SUMMARY.md), [lifecycle report](../evaluation/closeout/lifecycle_report.json), [reproduction notes](REPRODUCIBILITY.md) |
| SLM constrained structured decoding | What are the observed generation-speed and compaction-failure trade-offs? | [Constrained-decoding results](SLM_CONSTRAINED_DECODING_RESULTS.md) |
| Evidence-guard tool-error classification | Does source filtering incorrectly discard successful tool outputs? | [Tool-error audit](TOOL_ERROR_DETECTION_RESULTS.md) |
| Agent turn usage and answer-finalization options | How do retrieval loops and final-answer handling affect task completion? | [Turn-usage analysis](TURN_USAGE_RESULTS.md), [final-answer analysis](FINAL_ANSWER_ROBUSTNESS_RESULTS.md) |

Request-level overlap is not proof of simultaneous GPU-kernel execution. Live-agent modes can follow different search paths and generate different numbers of tokens; end-to-end timing differences cannot automatically be attributed to scheduling alone.

## Live-agent accuracy studies

| Study | Design and role | Detailed results |
|---|---|---|
| Paired 12-task GAIA validation study | Synchronous vs. asynchronous source-grounded compaction on one matched subset; documents low accuracy and a confirmed answer-key-assisted success | [GAIA12 results](GAIA12_METHOD_B_ACCURACY_RESULTS.md) |
| Paired 16-task GAIA validation study | Completed sync/async comparison on one matched 16-task text-only subset; includes accuracy, request counts, compaction commits, merge wait, context reduction, and failure types | [GAIA16 results](GAIA16_FINAL_PAIRED_RESULTS.md), [protocol](GAIA16_FINAL_PAIRED_PROTOCOL.md) |
| Additional eight-task and selected sixteen-task live runs | Configuration-sensitivity and stability observations, including off-mode, sync, async, and nonblocking async variants; **not a single controlled ablation** | [Run inventory and comparison cautions](../remote_logs/README.md) |
| Targeted engineering validations | Search de-duplication, final-answer recovery, and residual errors on selected tasks | [Engineering-validation results](GAIA2_ENGINEERING_FIX_LIVE_RESULTS.md), [recovery analysis](RETRIEVAL_AND_TRUNCATION_RECOVERY.md) |

These experiments use different task sets, model budgets, retrieval settings, and/or code variants. Report each denominator independently. In particular, the sixteen-task off-mode sensitivity runs are **not** a matched baseline for the paired sixteen-task compaction study.

## Prefix-cache studies

| Study | Scope | Record |
|---|---|---|
| Synthetic paired and counterbalanced benchmarks | Cache on/off, thinking on/off, one-token and 512-token budgets | [Prefix-cache evaluation](PREFIX_CACHE_EVALUATION.md) |
| Frozen compaction replay | Six histories, off/k0, sync/k2, async/k2, cache on/off | [Prefix-cache evaluation](PREFIX_CACHE_EVALUATION.md#frozen-compaction-replay) |

These measure inference requests, not live agent accuracy or end-to-end scheduling. See [implementation](PREFIX_CACHE_INTEGRATION.md) for configuration and limits.

## Reproduction and data handling

- [Engineering configuration and execution flow](ENGINEERING.md)
- [Real GAIA task provenance and protocol](REAL_GAIA_STUDY.md)
- [Historical reproducibility notes](REPRODUCIBILITY.md)
- [Architecture and merge safeguards](ARCHITECTURE.md)

The detailed study files retain experimental provenance, including commit references where needed for reproducibility. Avoid embedding raw benchmark questions, answer keys, credentials, or private tool traces in public documentation. The archived run logs are research artifacts and may contain restricted benchmark content; follow the access and handling requirements in their [inventory](../remote_logs/README.md).

**Regression-testing status:** Following GAIA16 integration, 147 tests passed; after prefix-cache integration, the project test suite was reported to pass **156 tests** in the configured environment. This is an offline regression result, not a measure of benchmark accuracy.
