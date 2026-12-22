# Real GAIA task provenance for sync/async accuracy studies

This is an **end-to-end GAIA accuracy** protocol. Do **not** score fixed agent histories, synthetic prompts, offline validator replays, or fabricated task records as GAIA results. Synthetic data is permitted only inside unit tests and must not appear in the benchmark dataset or accuracy denominator.

## Inputs

- A separately acquired, trusted **GAIA validation** export as JSONL, from the actual gated dataset. Official field names `task_id`, `Question`, `Final answer` are supported, as are canonical `task_id`, `task_question`, `ground_truth` fields.
- A MiroFlow `standardized_data.jsonl` with actual GAIA **text-only** validation records. Existing subsets may be used only after every selected task is matched to the trusted reference by exact ID, question, and answer.
- Necessary credentials, inference servers, and the same fixed task list for sync and async. Do not commit task answers or restricted dataset exports to Git.

A second copy of the candidate subset is **not** a trusted reference. The provenance checker is a consistency gate; authenticity of a purported GAIA export cannot be cryptographically proven by a local file comparison. Verify its provenance from your licensed official dataset source.

Attachment-bearing tasks are intentionally rejected by this first gate. Supporting attachment tasks requires verifying file identity, path resolution, and evaluation support, rather than dropping the attachments.

## First step: offline provenance preflight (no GPU)

From `agent/apps/miroflow-agent`:

```bash
export GAIA_DATA_DIR=/absolute/path/to/selected/real/gaia/validation/text/tasks
export GAIA_TRUSTED_REFERENCE=/absolute/path/to/independent/official/gaia_validation.jsonl
export STUDY_ROOT=/absolute/path/to/private-research/gaia_accuracy/final_real_gaia
export PYTHONPATH="$(pwd):$(realpath ../../libs/miroflow-tools/src)"
python verify_real_gaia_subset.py \
  --subset "$GAIA_DATA_DIR/standardized_data.jsonl" \
  --trusted-gaia-reference "$GAIA_TRUSTED_REFERENCE" \
  --split validation \
  --manifest "$STUDY_ROOT/gaia_provenance.json"
```

**STOP if this command fails.** Do not run an accuracy experiment until the input task IDs, questions, and reference answers all match.

The manifest records only source/subset hashes, ordered task IDs, task count, and verification caveats. Keep the original dataset outside the repository. Do not include reference answers in run-facing prompts, tool calls, evidence ledgers or summaries.

## Evaluation protocol

- Run the **same verified task set** and original task instructions in sync and async. No paraphrasing or custom task synthesis.
- Fix Git commit, model snapshots/endpoints, SLM schema flag, tool credentials, task concurrency, maximum turns, model token budgets, retrieval policy, and compaction parameters. The only policy variable in the primary comparison is `MIRO_COMPACTION_MODE`.
- Record actual task completions, Pass@1, format failures, per-task tool calls, compaction events, provenance-verified evidence survival, tokens, and wall time.
- Use `run_cse597_reproduction.sh` only to reproduce its **historical configuration**; it is not a provenance check and its historical measurements must not be relabeled as current Method B results.
- Keep fixed-history and synthetic replays in a **separate offline reliability section**, never in GAIA Pass@1.
- Treat incomplete, stopped, or exception tasks as unsuccessful attempts, not as missing denominator entries. Verify any restart behavior against saved logs to prevent accidental reuse of previous outcomes.
- Sync and async can follow different search trajectories. Compare identical tasks and settings; do not claim identical model work or causal latency isolation.

## Offline gate tests

```bash
python -m pytest tests/test_verify_real_gaia_subset.py -q -o addopts=
```

These tests use deliberately artificial fixtures to verify rejection of modified/unknown/duplicate task records. They do not contribute to GAIA accuracy statistics.

## December 18, 2026 actual Method B run and post-merge test

The completed **12-task paired Method B** accuracy comparison is recorded in [GAIA12_METHOD_B_ACCURACY_RESULTS.md](GAIA12_METHOD_B_ACCURACY_RESULTS.md). Both arms used commit `6880ee24` and matching official task provenance; reported Pass@1 was sync **1/12** and async **2/12**. One async success was demonstrably obtained from a public benchmark answer file and must not be presented as independent task solving. The observed async efficiency differences are descriptive because agent trajectories differed.

The **four-task post-merge** accuracy run at commit `4c0c913` is a separate follow-up with `MIRO_FINALIZATION_MODE=robust`. Only the first two failed sync-task traces were analyzed in the available partial archive. For confirmed failure mechanisms, the output-token-cap correction, and unresolved engineering issues, see [POSTMERGE_ACCURACY_AND_HANDOFF.md](POSTMERGE_ACCURACY_AND_HANDOFF.md). Do not include incomplete post-merge attempts as final paired accuracy.
