# Engineering handoff: post-merge GAIA accuracy and unresolved failures

**Prepared December 18, 2026.** This is a handoff for a separate engineering chat and a status record for report writing. **No remediation described below is implemented by this document.** Preserve distinction between measured outcomes, source-verified code behavior, and proposed changes.

## Branches, merge and test evidence

- The frozen 12-task paired study used `fix/method-b-slm-json-diagnostics` at `6880ee24`. **Do not rewrite it** to match post-merge code.
- GitHub PR #17 (historical private PR) merged `method-b-final-integration` into `fix/compaction-finalization-followups` on December 18, 2026. Merge commit `4c0c91339760dd25cd5567e504d65bc30a8c9b2b`.
- The integration preserves the Method B evidence-key matcher (`_field_words`, `_task_relevant_key`) and structural tool-error detector (`tool_error_excerpt`) in `src/core/evidence_guard.py`.
- The user ran `python -m pytest tests/ -q -o addopts=` on integration commit `d7b2613`: **122 passed, 7 warnings, 0 failures**, clean Git working tree. These are regression tests, **not** live GAIA accuracy results.
- `src/core/finalization.py` exposes `MIRO_FINALIZATION_MODE=robust`; default is `original`. Robust mode preserves a short placeholder for the final tool response and samples later final-answer attempts; it does not guarantee a boxed answer.
- The real-GAIA launcher `run_real_gaia_study.sh` explicitly sets `MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=0`, `MIRO_RETRIEVAL_LEAD_PRESERVATION=0`, `MIRO_RETRIEVAL_RECOVERY_FEEDBACK=0`; exporting `1` before launching does not override these settings. It sets `MIRO_SLM_STRUCTURED_JSON=1`, but it does not set `MIRO_FINALIZATION_MODE`. Record the latter separately.

## Existing experiments: DO NOT conflate

1. **November 26 frozen baseline:** historical off/native/sync/async results; documented separately in `REPRODUCIBILITY.md` and `evaluation/closeout/`.
2. **12-task paired Method B run:** commit `6880ee24`, `/absolute/path/to/private-research/gaia_accuracy/method_b_12task_final_v1/`. Official Pass@1 sync 1/12, async 2/12, but one async pass was answer-key assisted. See [GAIA12_METHOD_B_ACCURACY_RESULTS.md](GAIA12_METHOD_B_ACCURACY_RESULTS.md).
3. **Post-merge targeted four-task test:** commit `4c0c913`, user-created subset `/absolute/path/to/private-research/gaia_accuracy/gaia4_postmerge_data/standardized_data.jsonl`, result root `/absolute/path/to/private-research/gaia_accuracy/gaia4_postmerge/`. The first four task IDs in the original 12-task ordering were selected: `case_01`, `case_02`, `case_03`, `case_04`. Their records were checked against the 103-task reference. `MIRO_FINALIZATION_MODE=robust` was enabled. **Only a partial sync archive has been inspected; do not report a completed four-task paired score or async results until the final archive is available.**

## Confirmed partial sync diagnoses

Source: user-uploaded `gaia4-sync-partial-debug.tar.gz`, taken while sync was still running. The following findings are restricted to the two completed failed tasks:

| Task | Recorded outcome | Failure mechanism | Connection to compaction |
|---|---|---|---|
| `case_01` | Incorrect answer | Ten successful Google searches, many duplicate-query rollbacks (20), repeated task-specific query; ten sync compactions committed. | No recorded SLM compaction error; cannot prove every useful fact survived. Agent did not establish the required answer evidence. |
| `case_03` | No boxed answer | Main-model response, both truncation recoveries, and all three final-answer attempts ended at the **2,048-token output cap** (`finish_reason=length`). Later final retries sampled in robust mode. | No compaction launched; failure is not caused by evidence compaction. |

**Token-cap correction:** One human-readable message said “1,024”, but the `llm_requests.jsonl` records showed `max_tokens=2048`, 2,048 generated tokens and `finish_reason=length`. Use **2,048**, not 1,024, for this incident.

The incomplete Wikipedia task trace in this partial archive is **not a finalized result**. Do not extrapolate the remaining sync/async outcomes.

## Engineering work for the next chat (proposals, NOT validated fixes)

### A. Duplicate-search rollback loop

**Observed:** In `case_01`, repeated calls for the same Google query were rolled back many times, but rollback alone did not force a new retrieval strategy; after retry exhaustion duplicate searches still executed.

**Investigate:** Find the existing duplicate query check and its rollback/feedback path. Do not introduce a second overlapping de-duplication mechanism. Inspect the handling of the model's rejected tool call, history feedback, retry ceiling and eventual duplicate execution.

**Minimal proposed repair:** On duplicate detection, provide explicit corrective feedback with the normalized query and a **short, source-grounded** description of the prior search, then require a distinct query or a supported page-reading action. Have a bounded escape route to avoid endless rollbacks. Avoid inventing retrieved information or changing the benchmark's task prompt.

**Offline tests first:** (1) exact repeats rejected, (2) different query proceeds, (3) duplicate-feedback message actually reaches the next model request, (4) bounded retry handling, (5) previously retrieved search facts remain accessible, (6) no credential or answer-key leakage through feedback.

### B. Model-output truncation and final-answer retry

**Observed:** `case_03` consumed all 2,048 generated tokens six times, including sampled robust retries, without a boxed final response. No compaction ran.

**Diagnosis:** The observed cap is an **output-token** cap. Increasing the **input context window** from 8K to 16K does not address the proven cause. Raising global `llm.max_tokens` may prolong repetitive generation and increase GPU memory and latency.

**Minimal proposed repair:** Distinguish `finish_reason=length` from malformed/incorrect final answers. On finalization retry, use a genuinely different concise, no-tools prompt with a short answer format; do not resend an identical reasoning-inducing prompt. Preserve the original task and verified evidence; do not hallucinate a missing answer. Review the existing two truncation-recovery attempts in `src/core/answer_generator.py`, the model-client decoding override, and `src/core/finalization.py` together.

**Offline tests first:** (1) length response activates the new recovery path, (2) recovery prompt is different and reaches the model, (3) a valid boxed response stops retrying, (4) no continuation tool call, (5) task/evidence not silently discarded, (6) length failures are logged distinctly. Only then consider one small A/B output-cap experiment.

### C. Benchmark source contamination (independent safety/research-integrity issue)

The 12-task study contained one directly confirmed answer-key-assisted success. `BENCHMARK_URL_GUARD=1` did not prevent access to a public GAIA answer file. Identify the actual downloader/search-tool URL guard coverage and use a fail-closed benchmark-answer exposure policy for evaluation runs. Guarding only URLs or exact task IDs may be insufficient; **do not claim that an isolated URL filter fully prevents answer leakage**. Report historical contamination regardless of future patches.

## Practical engineering constraints

- Keep the frozen `6880ee24` 12-task study untouched. Make proposed fixes on a new branch from the consolidated `fix/compaction-finalization-followups`.
- Do **not** edit code while the post-merge four-task run is in progress. Only compare against fixed logs after it finishes.
- Validate offline before any GPU/GAIA rerun. The user has limited compute time and the report is due the evening of December 18.
- Keep the retrieval flags `0` in any comparison intended to isolate the consolidated Method B/finalization changes. Changing them to `1` is a separate intervention that the launcher currently overrides.
- Separate engineering success (valid JSON, commit safety, boxed-answer recovery) from benchmark accuracy (correct, independently derived answers).
- Do not attribute each failed task uniquely to compaction without evidence or counterfactual runs.

## Immediate report status

The **12-task paired study is complete** and already supports a limitations-focused report. The **four-task post-merge study is only partially evaluated** in the archived evidence. A new development branch can test fixes later, but its unmeasured improvements must not be retroactively attributed to the frozen results.

## Where to inspect next

- `agent/apps/miroflow-agent/src/core/answer_generator.py`
- `agent/apps/miroflow-agent/src/core/finalization.py`
- `agent/apps/miroflow-agent/src/core/context_compactor.py`
- `agent/apps/miroflow-agent/src/core/evidence_guard.py`
- `agent/apps/miroflow-agent/src/core/tool_result_processor.py`
- Existing duplicate-query rollback/check logic (locate by `git grep -n -i 'duplicate\|rollback' -- agent/apps/miroflow-agent/src`)
- `agent/apps/miroflow-agent/run_real_gaia_study.sh` and `docs/REAL_GAIA_STUDY.md`
- `docs/GAIA12_METHOD_B_ACCURACY_RESULTS.md`, `docs/REPRODUCIBILITY.md`, `docs/FINAL_ANSWER_ROBUSTNESS_RESULTS.md`, `docs/SLM_CONSTRAINED_DECODING_RESULTS.md`

Historical handoff retained for provenance; original branches are not distributed.
