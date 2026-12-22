<!-- Modified in 2026 as part of the CSE 597 context compaction research project. -->

# MiroFlow Agent (CSE 597 integration)

This directory contains the MiroFlow application used to evaluate **small-language-model context compaction**. The repository-level [README](../../../README.md), [architecture](../../../docs/ARCHITECTURE.md), and [engineering guide](../../../docs/ENGINEERING.md) describe the research system and measured results.

## Relevant source files

- `src/core/orchestrator.py`: main agent loop and compaction-mode integration.
- `src/core/context_compactor.py`: production SLM launch, sync/async compaction, snapshot/delta merge, and event recording.
- `src/core/evidence_guard.py`: structured summary validation and evidence provenance.
- `src/core/tool_result_processor.py`: bounds formatted tool results before they enter history.
- `src/llm/providers/openai_client.py`: OpenAI-compatible main-model interface.

The `async_slm_bundle/` directory contains the SLM server and historical installation utilities; the production agent integration is under `src/core/`. Do not run its `install.py` against the already-patched orchestrator. Use the production source under `src/core/` for reviews and tests.

## Offline production compactor tests

From this directory in the installed Python environment:

```bash
python -m pytest tests/ -q -o addopts=
```

The compactor tests stub SLM summarization. They require no model servers, GPU, GAIA data, or API keys. They verify summary/delta merging, safe discards, hard-limit rejection, and shutdown handling. They **do not** replace an end-to-end benchmark.

## Reproduce the GAIA configuration

```bash
export GAIA_DATA_DIR=/absolute/path/to/the/original/10-task-subset
export SERPER_API_KEY=...  # Configure locally; do not commit credentials
export E2B_API_KEY=...

bash run_cse597_reproduction.sh off
bash run_cse597_reproduction.sh native
bash run_cse597_reproduction.sh sync
bash run_cse597_reproduction.sh async
```

Both OpenAI-compatible model servers and the configured MCP tools must already be available. The script pins the **documented** 8,192-token context, 10 agent turns, 10 tasks, search-enabled tools, SLM thresholds, and baseline feature flags. It takes the GAIA subset from `GAIA_DATA_DIR` because the gated dataset is **not** included in this repository.

**Reproducibility boundary:** The November 26 measurements belong to the original frozen execution and source revision. The current branch contains subsequent safety/lifecycle changes. Running the script now provides a configuration-aligned repeat, **not a byte-for-byte replay or guaranteed reproduction of the original scores**. Dataset selection/order, local model artifacts, and dependency versions must match for closer replication.

Earlier `run_final_gaia.sh` and `run_gaia_search_smoke.sh` are retained as historical launchers; they use different task counts and/or agent settings, so do not treat them as the 40-run reproduction command.


## Additional studies

Use the [evaluation index](../../../docs/EVALUATION_INDEX.md) for the primary, GAIA16 and prefix-cache protocols. The main inference server is `inference/miro_server.py`; the SLM server is `async_slm_bundle/slm_server.py`. See [prefix-cache configuration](../../../docs/PREFIX_CACHE_INTEGRATION.md) for optional KV reuse.
