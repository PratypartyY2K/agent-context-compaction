# CSE 597: closeout measurements

This is a small, additive collection of **evaluation scripts**. It does not
change MiroFlow, the compactor, the model servers, or the frozen GAIA runs.

## Before running

Use the existing MiroFlow environment (the one with both local OpenAI-compatible
servers already running). Do not restart servers or increase the model context.

```bash
export MIRO_NATIVE_CONTEXT_POLICY=original
export MIRO_FINALIZATION_MODE=original
export MIRO_INVALID_TOOL_FEEDBACK=0
export MIRO_READER_DIAGNOSTIC=0
export MIRO_RETRIEVAL_PLANNING=0
```

## A. Reconcile lifecycle and extract existing validation results (no GPU)

From the directory containing these scripts:

```bash
python -B audit_compaction.py \
  /absolute/path/to/private-research/context_traces/final-eval-budget10 \
  --output compaction_audit.json > compaction_audit.txt

python -B analyze_lifecycle.py \
  /absolute/path/to/private-research/context_traces/final-eval-budget10 \
  --output lifecycle_report.json --csv matched_commits.csv \
  | tee lifecycle_summary.txt
```

The analyzer pairs successful commits with launches by **run and
snapshot_version**; failure records lack snapshot_version and are assigned only
if exactly one launch is outstanding. Remaining unmatched launches are reported
as **unknown/pending-at-last-observation**, not automatically canceled.

Key outputs: compaction event distributions, latency and blocking distributions,
context reduction, launch/commit matching, delta-message counts, validation field
distributions, launch skips, and errors.

`overlap_proxy` in this audit is `clamp(1 - merge_wait/slm_latency, 0, 1)`. This
is a scheduling-related indicator for committed events, **not a kernel-level GPU
overlap measurement**. Differences between sync and async event sets are
*descriptive*, not matched causal comparisons.

## B. Fixed-compute sync/async microbenchmark (short GPU test)

This uses both existing local servers with **identical prompts in both schedules**:

```bash
python -B bench_overlap.py --warmup 1 --trials 3 --output overlap_trials.csv \
  | tee overlap_summary.txt
```

- `sync`: SLM HTTP request completes, then main-model HTTP request runs.
- `async`: both HTTP requests are sent concurrently; wait for SLM at checkpoint.
- Both conditions use exactly the same model-specific prompt and max output
  token settings; trial order alternates to reduce order effects.
- The benchmark records wall time, service times, agent compaction block time,
  post-main checkpoint wait, request-overlap duration, and server token usage.
- **This is a controlled scheduler microbenchmark, not a faithful MiroFlow
  replay.** In a real agent, sync main-model input is summarized while async's
  next turn uses the full preceding context. Neither this test nor `nvidia-smi`
  demonstrates simultaneous CUDA kernels.

If a request fails with GPU OOM, stop and retain the failure as a resource
constraint; do not silently change model settings and compare the numbers.

## C. Sample GPU resources (same short GPU test)

In another terminal, while B is running:

```bash
nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw \
  --format=csv -lms 500 > gpu_samples.csv
```

Stop with Ctrl-C afterward. Samples are coarse snapshots of aggregate GPU
activity, **not proof that main and SLM CUDA kernels execute in parallel**.

## D. Optional 20-case model-only fact retention probe

```bash
python -B fact_retention_probe.py --cases 20 --output fact_retention.json \
  | tee fact_retention_summary.txt
```

This is a cheap synthetic **SLM capability proxy**. Values are planted in fake
tool messages and checked for exact-string preservation; expected values are
kept out of the summarization instructions. It does **not** call the
production compactor or verify production merge correctness. Treat the score as
supporting exploratory evidence, **not proof that the MiroFlow summarizer
preserves task facts**.

## E. Production merge and termination invariants (still requiring a code test)

The JSONL schema includes `validation` and `delta_messages`; audit their
contents using `lifecycle_summary.txt` first. A unit test against the **actual**
`src/core/context_compactor.py` merge function should check that:

1. Delta messages added after the snapshot survive the commit exactly once,
   with their role/content/order unchanged.
2. Stale snapshot versions cannot overwrite a newer context.
3. Failures leave the existing context intact.
4. Pending launches at shutdown have explicit completion/cancellation/discard
   telemetry; five events from the frozen run remain unclassified until that
   instrumentation is added or inspected.

Do **not** substitute a test of a hand-written toy merge for testing MiroFlow's
actual merge implementation. We do not have that source file in this package.

## Definition of done

- Retain the frozen 40-run GAIA results and original settings.
- Record lifecycle accounting and validation distributions.
- Run the short fixed-compute timing test and sample GPU utilization.
- Optionally measure standalone fact retention.
- Test/inspect production merge invariants, or explicitly mark them unverified.
- Insert the measured values into `FINAL_REPORT_DRAFT.md`, and distinguish
  observations from causal or accuracy claims.

## Scope boundaries

No document cache, extra retrieval tools, GAIA answer tuning, additional GPUs,
or new agent framework. The research contribution is asynchronous compaction
scheduling on a resource-constrained, single-GPU agent system.

## Public release data handling

The public evaluation artifacts preserve experimental
measurements while removing private filesystem paths and
anonymizing task identifiers in selected lifecycle records.

Consistent task aliases preserve relationships between
the lifecycle report and matched compaction measurements.
The aliases are not original benchmark task identifiers.

Original execution traces, restricted benchmark data,
reference answers, and private research archives are not
distributed with this repository.

The anonymization does not alter numerical measurements,
experimental outcomes, or aggregate results.
