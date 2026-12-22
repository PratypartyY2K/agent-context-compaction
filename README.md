<!-- Modified in 2026 as part of the CSE 597 context compaction research project. -->

# Context Compaction for Tool-Using LLM Agents

CSE 597 research project extending MiroFlow with synchronous and asynchronous context compaction, source-grounded evidence preservation, and optional KV prefix caching.

## Overview

Long-running agents accumulate tool observations and reasoning that increase inference cost. This project investigates how to reduce active context while preserving task evidence, and how asynchronous summarization and prefix reuse affect inference latency.

The evaluated deployment uses MiroThinker-v1.0-8B and Qwen2.5-1.5B-Instruct on a shared NVIDIA RTX A4500. Prefix caching is disabled by default.

## Documentation

| Topic | Guide |
|---|---|
| Architecture and compaction lifecycle | [Architecture](docs/ARCHITECTURE.md) |
| Setup, configuration and execution | [Engineering guide](docs/ENGINEERING.md) |
| Evidence preservation | [Structured evidence](docs/SLM_STRUCTURED_EVIDENCE.md) |
| Retrieval and answer recovery | [Recovery guide](docs/RETRIEVAL_AND_TRUNCATION_RECOVERY.md) |
| Experimental methods and results | [Evaluation index](docs/EVALUATION_INDEX.md) |
| Reproducing experiments | [Reproducibility](docs/REPRODUCIBILITY.md) |
| Optional prefix caching | [Implementation](docs/PREFIX_CACHE_INTEGRATION.md) · [Evaluation](docs/PREFIX_CACHE_EVALUATION.md) |

## Repository layout

- [Agent application](agent/apps/miroflow-agent/): implementation, inference servers, experiment runners and tests.
- [Tool library](agent/libs/miroflow-tools/): MCP tool integration.
- [Documentation](docs/): design, configuration and study records.
- [Evaluation artifacts](evaluation/closeout/): historical measurements and analysis scripts.

## Validation

In the configured agent Python environment:

```bash
cd agent/apps/miroflow-agent
python -m pytest tests/ -q -o addopts=
```

Live experiments require the model services, tool credentials and authorized benchmark data. Follow the engineering and study-specific guides; do not commit credentials or restricted data.

## Authors and attribution

CSE 597 project by Pratyush Kumar and Pranav AM.

Built on MiroFlow distributed with [psu-paws/Agent-AE](https://github.com/psu-paws/Agent-AE). Upstream licenses and attribution requirements remain applicable.
