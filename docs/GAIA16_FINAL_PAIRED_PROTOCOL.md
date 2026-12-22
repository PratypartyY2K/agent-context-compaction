# Final 16-task paired GAIA validation: locked selection and protocol

**Status:** completed historical paired study; see [results](GAIA16_FINAL_PAIRED_RESULTS.md). This protocol documents the original design with public-release input and path adaptations.

This protocol **does not promise high or perfect Pass@1**. It prioritizes evaluation validity, identical conditions across modes, proven engineering settings, and explicit provenance.

## Locked task selection

The original ordered 16-task selection is retained privately. Supply a JSON array of 16 unique task IDs via `--task-ids-file`. Exact historical reproduction requires the original manifest; another selection is a new experiment.

Task difficulty levels and teammate descriptions are preliminary annotations, not verification of the GAIA records. The subset script stops if a task is absent, repeated, has an attachment, or does not match an independent official GAIA validation reference by exact question and final answer. It does **not** synthesize or substitute records. Source must be a **complete local standardized GAIA dataset**, not the preceding 1-, 2-, or 4-task subsets.

## Branch and environment

Working directory:

```bash
cd /absolute/path/to/public-checkout/agent/apps/miroflow-agent
git branch --show-current
git rev-parse HEAD
```

Retain a single commit across sync and async. The script records the commit and refuses a change in paired settings. Check `git status --short` and ensure production code isn't modified.

Offline tests (no GPU):

```bash
python -m pytest tests/test_prepare_gaia16_subset.py tests/test_verify_real_gaia_subset.py tests/test_answer_generator_recovery.py tests/test_nonthinking_inference_flag.py -q -o addopts=
python -m py_compile prepare_gaia16_subset.py src/core/finalization.py src/core/answer_generator.py src/llm/providers/openai_client.py inference/miro_server.py
bash -n run_gaia16_final.sh
bash -n run_real_gaia_study.sh
```

## Source and reference

You need two **different** files:

1. A full existing MiroFlow standardized GAIA validation export `standardized_data.jsonl`, containing all selected task IDs (with `task_question` and `ground_truth`).
2. The **independent, genuine** GAIA validation export previously used as `GAIA_TRUSTED_REFERENCE`.

Do not derive the trusted reference from the candidate subset. Do not commit either file or terminal-output answers.

Locate the full local standardized source, for example:

```bash
find /absolute/path/to/private-research -name standardized_data.jsonl -type f -print
```

Inspect candidate record counts/IDs locally without printing the questions/answers. Choose the full source and export its **file** path:

```bash
export GAIA_TASK_IDS_FILE=/absolute/path/to/private/gaia16_task_ids.json
export GAIA_FULL_SOURCE=/absolute/path/to/full/standardized_data.jsonl
export GAIA_TRUSTED_REFERENCE=/absolute/path/to/independent/official/gaia_validation.jsonl
export GAIA_DATA_DIR=/absolute/path/to/private-research/gaia_accuracy/gaia16_final_data
```

Create and verify the exact subset (run once):

```bash
python prepare_gaia16_subset.py \
  --task-ids-file "$GAIA_TASK_IDS_FILE" \
  --source "$GAIA_FULL_SOURCE" \
  --output-dir "$GAIA_DATA_DIR" \
  --trusted-gaia-reference "$GAIA_TRUSTED_REFERENCE"

wc -l "$GAIA_DATA_DIR/standardized_data.jsonl"
```

Expected: `PASS: prepared exactly 16 original GAIA validation tasks` and `16` lines. If the generator reports missing IDs or an attachment, **stop** and investigate; do not swap tasks or remove the gate.

## Flags and controlled settings

The wrapper `run_gaia16_final.sh` enables:

- `MIRO_FINALIZATION_MODE=robust` (boxed-answer/truncation recovery, sampling on retries unless opt-in non-thinking recovery applies)
- `MIRO_FINAL_ANSWER_NONTHINKING=0|1` (default **0**, opt in with **1** only after targeted validation; on MiroThinker a length-truncated final-answer attempt causes the *next* final-answer retry to request `enable_thinking=false`; main reasoning and tools still use thinking enabled). Both arms are locked to the same value.
- `MIRO_ASYNC_SLM_METHOD_B_ENABLED=1` (source-backed evidence)
- `MIRO_SLM_STRUCTURED_JSON=1`
- `MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP=1`
- `MIRO_ASYNC_SLM_TASK_AWARE_VIEW=1`

The canonical `run_real_gaia_study.sh` explicitly sets:

- `MIRO_COMPACTION_MODE=sync` or `async`
- `MIRO_ASYNC_SLM_ENABLED=1`
- `MIRO_ASYNC_SLM_TRIGGER_TOKENS=4200`
- `MIRO_ASYNC_SLM_HARD_INPUT_LIMIT=6900`, `MIRO_ASYNC_SLM_OUTPUT_RESERVE=900`
- `MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS=512`, `MIRO_ASYNC_SLM_MIN_SAVING_TOKENS=100`
- `MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS=2500`, `MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS=800`
- `BENCHMARK_URL_GUARD=1`
- `MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=0`, `MIRO_RETRIEVAL_LEAD_PRESERVATION=0`, `MIRO_RETRIEVAL_RECOVERY_FEEDBACK=0`
- Main MiroThinker 8B on `127.0.0.1:61002/v1`, SLM on `127.0.0.1:61003/v1`
- Main `llm.max_tokens=2048`, `llm.max_context_length=8192`; `max_turns=10`; `max_concurrent=1`; `pass_at_k=1`

The retrieval interventions were previously kept disabled and do not have demonstrated paired accuracy benefits; enabling them simultaneously in the final comparison would introduce unisolated policy changes. **There is no "perfect accuracy" flag.**

PR #21 has now been **merged** and its non-thinking server switch was synchronized into this study branch. A new opt-in agent-side final-answer recovery is implemented here. The direct 128-token smoke test is not evidence of improved GAIA accuracy; verify regression tests and a short targeted end-to-end test before choosing `MIRO_FINAL_ANSWER_NONTHINKING=1` for the final paired study. Never disable thinking globally for agent tool use.

## Run under tmux

Confirm the main server is using the approved 2,048-token implementation. The SLM must remain on port 61003. Avoid an experimental 3K model process or global no-thinking server. Main API checks:

```bash
curl -fsS http://127.0.0.1:61002/openapi.json | python -c '
import json,sys
p=json.load(sys.stdin)["components"]["schemas"]["ChatRequest"]["properties"]
print("main max_tokens:",p["max_tokens"]["maximum"])
'
curl -fsS http://127.0.0.1:61003/v1/models
```

Expected main max tokens: 2,048.

In a fresh tmux session, activate the established Python environment and set:

```bash
export GAIA_DATA_DIR=/absolute/path/to/private-research/gaia_accuracy/gaia16_final_data
export STUDY_OUT=/absolute/path/to/private-research/gaia_accuracy/gaia16_final_paired_v1
export MIRO_FINALIZATION_MODE=robust
export MIRO_FINAL_ANSWER_NONTHINKING=1   # only AFTER offline and targeted live validation
export MIRO_SLM_STRUCTURED_JSON=1
export MIRO_ASYNC_SLM_BASE_URL=http://127.0.0.1:61003/v1
export MIRO_ASYNC_SLM_MODEL=local-slm-1.5b
export MIRO_ASYNC_SLM_API_KEY=local
# Restore GAIA_TRUSTED_REFERENCE, SERPER_API_KEY, JINA_API_KEY, E2B_API_KEY
```

Do not print API key values. Verify they are **set** with `test -n` or indirect parameter expansion.

Launch **sequentially** on the same commit and dataset:

```bash
bash run_gaia16_final.sh sync
# Only after sync has fully finished:
bash run_gaia16_final.sh async
```

The pair's `gaia16_final_settings.json` verifies that the Git SHA, source subset path and all fixed settings remain unchanged. Each `run_config.json` and `gaia_provenance.json` independently records/validates mode and task provenance; cross-arm hashes must match.

## Completed targeted live recovery validation (reported December 18, 2026)

**Outcome: GAIA Pass@1 SUCCESS (1/1)** on the previously troublesome reasoning task `case_03`, in a separate one-task **sync** pilot with `MIRO_FINAL_ANSWER_NONTHINKING=1` and robust finalization. The user directly reported:

- `Processing task case_03 with pass@1` → `SUCCESS`.
- Context trace: **5 LLM requests**, **1 request with `enable_thinking=False`**, **4 normal-thinking requests**.
- The dataset used for this pilot is the previously prepared `private one-task subset` subset, **not** the final GAIA16 study.

Historical observations on the same reasoning task: the earlier 2,048-output-token baseline failed after 6/6 truncated generations, and the isolated 3,072-token budget pilot likewise failed after 6/6 truncations, with no boxed answer or SLM compactions. The new successful run provides concrete *task-level* evidence that selective non-thinking recovery is useful and is consistent with intended selective request routing, but does not by itself prove causality, general accuracy improvement, or compaction effects.

**Evidence boundary:** these live numbers are taken from the user's terminal summary; the full pilot trace has not been audited here. Do not attribute the final correct answer to the single non-thinking request without correlating request sequence, response content, and official grading. The `147 passed, 7 warnings` full offline test run, compilation, and shell syntax checks were also reported by the user. The final 16-task subset builder reported **PASS** for 16 exact question/answer matches and a selected-subset SHA-256 of `dabfec35e275055ecd011a07619a8c8405345e0a708c5e459d80397cc433474f` against the supplied trusted reference (reference SHA-256 `4745089ad4c5175b1963d2cbd5d1d8d2c3292555ce476c177ffdb8cff46f4c4f`). The trusted reference's authenticity is user-attested, not independently certified by SHA comparison alone.

**Decision:** the targeted pilot provides adequate preliminary validation to launch the *paired*, 16-task sync/async accuracy experiment with `MIRO_FINAL_ANSWER_NONTHINKING=1` in both arms, freezing branch SHA and settings, while treating any accuracy improvements as descriptive until supported by replicated controls. Do not silently change the policy between arms. In the final analysis report, distinguish finalization recovery from Method B compaction.

## Interpret cautiously

Record per-task accuracy, `finish_reason`, retrieved source quality, compaction launches/commits/discards, latency, cumulative input/output tokens, and evidence safety failures, separately for sync and async. A reported process `success` does not mean benchmark answer correctness. If a task fails or is truncated, keep it in the 16-task denominator. Never claim all 16 tasks are proven authentic until the trusted-reference verification succeeds.

The chosen 16 tasks were supplied after earlier evaluation discussion, so characterize them as a **collaborator-selected final subset**, not a prospectively randomized GAIA sample. Prior 12-, 4-, 2-, and 1-task results are different studies and must not be combined into a single denominator.

After the run, archive logs privately for analysis; screen out credentials and gated questions/answers before sharing or publishing. The repository should contain only subset selection code, configuration, hashes, aggregate results, and carefully de-identified findings.
