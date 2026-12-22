# CSE 597 reproduction notes

The historical November study described in the first part of this guide is based on **10 text-only GAIA tasks × four compaction modes** from the frozen November 26, 2026 experiment. The raw original GAIA subset was gated and stored outside Git; it is not bundled here. As a consequence, this repository cannot independently reproduce the exact historical experiment from a clean checkout without supplying the identical task subset, inference model artifacts and deployment, and credentials for the external tools.

## What is reproducible from this repository

- `agent/apps/miroflow-agent/tests/test_context_compactor.py`: offline production-module tests, no inference needed.
- `evaluation/closeout/`: checked-in timing results and post-processing scripts. Existing CSV/JSON records can be inspected without a GPU; re-running the overlap and fact-retention probes requires both model servers.
- `agent/apps/miroflow-agent/run_cse597_reproduction.sh`: a **configuration-aligned reproduction harness** for the documented 10-task setup, using a caller-supplied local GAIA directory. It does not recreate historical model/environment state.

## GAIA configuration manifest

| Parameter | Configured value |
|---|---|
| Compaction modes | `off`, `native`, `sync`, `async` |
| Dataset | Caller-supplied *same* text-only 10-task GAIA subset |
| Per-mode task count | 10 |
| Maximum agent turns | 10 |
| Agent tools | `miro_gaia_local_search` (Google Search, reader, Python, planner) |
| Main model | `mirothinker-8b`, OpenAI-compatible port `61002` |
| Main model context | 8,192 tokens |
| Main generation limit | 2,048 tokens |
| Main-model decoding | Greedy (`do_sample` off) |
| Final-answer mode | `original` (`MIRO_FINALIZATION_MODE`; `robust` is a separate experimental condition) |
| SLM | `local-slm-1.5b`, OpenAI-compatible port `61003` |
| SLM trigger | 4,200 estimated tokens |
| Compaction hard input limit | 7,800 estimated tokens |
| Compaction output reserve | 2,048 tokens |
| SLM summary max output | 768 tokens |
| Tool-result budget | 1,500 estimated tokens |
| Task concurrency | 1 |
| Pass@k | 1 |

Selected differences between the later source and the frozen runs include: async compaction rejects a commit that would exceed the hard input limit; pending compactions are discarded and logged at shutdown; the tool server-name correction covers every listed tool (the frozen runs corrected only `run_python_code`, `google_search` and `scrape_and_extract_info`); an optional `robust` final-answer mode exists (off by default); `async` mode uses the non-blocking main-model client, so its SLM work also overlaps main-model generation (the frozen runs overlapped only tool calls); and the evidence guard treats a tool result as a failure only when the tool reports one (the frozen runs dropped any result containing words such as "error" or "timeout", including every successful Python output). **Do not relabel new runs as the frozen benchmark** or compare them without identifying the source revision and dataset.

## Local procedure

```bash
cd agent/apps/miroflow-agent
export GAIA_DATA_DIR=/absolute/path/to/exact/frozen/gaia/subset
# Set SERPER_API_KEY and E2B_API_KEY outside version control.
bash run_cse597_reproduction.sh async
```

For a four-mode repeat, run `off`, `native`, `sync`, and `async` separately, with both servers running, then analyze the newly generated trace directories. The script creates new timestamped trace folders by default. The prior event data and performance figures are retained under `evaluation/closeout/`.

## Validation limits

Production compactor unit tests exercise the merge and shutdown lifecycle, but they do not validate a real SLM's factual summary quality. Existing synthetic fact-retention tests are separate from production semantics. The fixed-request overlap benchmark measures request-level concurrency, not overlapping CUDA kernels. End-to-end GAIA modes can follow different retrieval and tool-call paths; their elapsed times are descriptive rather than controlled causal scheduling estimates.

## Separate December 2026 Method B accuracy experiments

The 10-task frozen November 26 study above remains unchanged. A later, **distinct** paired study on 12 text-only GAIA validation tasks used `fix/method-b-slm-json-diagnostics` commit `6880ee24`, matched task/reference hashes, Method B structured summaries and a 10-turn limit. Its recorded results, operational counts, benchmark-answer contamination, and interpretation are in [GAIA12_METHOD_B_ACCURACY_RESULTS.md](GAIA12_METHOD_B_ACCURACY_RESULTS.md). These 12-task figures must **not** be substituted for or combined with the original 10-task benchmark.

The post-merge four-task smoke test belongs to revision `4c0c913` and explicitly enabled `MIRO_FINALIZATION_MODE=robust`. The available partial archive supports diagnosis of two sync failures but not a complete sync/async comparison. See [POSTMERGE_ACCURACY_AND_HANDOFF.md](POSTMERGE_ACCURACY_AND_HANDOFF.md).

## Later studies and release validation

Use the [evaluation index](EVALUATION_INDEX.md) to select the exact study, including the [GAIA16 paired protocol](GAIA16_FINAL_PAIRED_PROTOCOL.md), [primary fixed-history study](PRIMARY_STUDY.md), and [prefix-cache evaluation](PREFIX_CACHE_EVALUATION.md). Prefix caching is disabled by default and must remain disabled when reproducing the original cache-off studies. The frozen replay requires original local snapshots; they are not reconstructed by the benchmark. The final prefix-cache integration reported 156 passing tests. Record the exact revision for any new run.
