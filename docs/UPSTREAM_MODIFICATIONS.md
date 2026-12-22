# Upstream Modifications

This implementation derives from the MiroFlow component of the Agent-AE artifact.

- Original developer: MiroMind
- Artifact repository: https://github.com/psu-paws/Agent-AE
- Artifact revision: `46911b6`
- Artifact tag: `1.0`
- Component: `GAIATrace/mirothinker/agent`

## Modified inherited files

- `agent/apps/miroflow-agent/README.md`
- `agent/apps/miroflow-agent/benchmarks/evaluators/eval_utils.py`
- `agent/apps/miroflow-agent/pyproject.toml`
- `agent/apps/miroflow-agent/src/config/settings.py`
- `agent/apps/miroflow-agent/src/core/answer_generator.py`
- `agent/apps/miroflow-agent/src/core/orchestrator.py`
- `agent/apps/miroflow-agent/src/core/tool_executor.py`
- `agent/apps/miroflow-agent/src/llm/base_client.py`
- `agent/apps/miroflow-agent/src/llm/providers/openai_client.py`
- `agent/apps/miroflow-agent/src/utils/parsing_utils.py`
- `agent/apps/miroflow-agent/src/utils/prompt_utils.py`
- `agent/apps/miroflow-agent/uv.lock`
- `agent/libs/miroflow-tools/README.md`
- `agent/libs/miroflow-tools/pyproject.toml`
- `agent/libs/miroflow-tools/src/miroflow_tools/manager.py`
- `agent/libs/miroflow-tools/src/miroflow_tools/mcp_servers/python_mcp_server.py`
- `agent/libs/miroflow-tools/src/miroflow_tools/mcp_servers/reading_mcp_server.py`
- `agent/libs/miroflow-tools/src/miroflow_tools/mcp_servers/searching_google_mcp_server.py`


## Additional release preparation modifications

The root README.md was rewritten for the curated
research release and carries a modification notice.

The original inventory contains 18 modified inherited
agent files. Including the root README.md, the final
upstream comparison identifies 19 modified files at
corresponding upstream paths.

The release intentionally excludes unrelated upstream
applications, raw traces, visualization utilities,
assets, and historical benchmark launch scripts.
