#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?Usage: bash run_final_gaia.sh off|native|sync|async}"

case "$MODE" in
    off|native|sync|async) ;;
    *) echo "Invalid mode: $MODE" >&2; exit 1 ;;
esac

: "${E2B_API_KEY:?E2B_API_KEY must be set}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-local-evaluation-placeholder}"
export MIRO_COMPACTION_MODE="$MODE"
export MIRO_CONTEXT_TRACE_DIR="${MIRO_TRACE_ROOT:-$PWD/context_traces}/final/$MODE"

export MIRO_ASYNC_SLM_BASE_URL=http://127.0.0.1:61003/v1
export MIRO_ASYNC_SLM_MODEL=local-slm-1.5b
export MIRO_ASYNC_SLM_API_KEY=local

export MIRO_ASYNC_SLM_TRIGGER_TOKENS=4200
export MIRO_ASYNC_SLM_HARD_INPUT_LIMIT=7800
export MIRO_ASYNC_SLM_OUTPUT_RESERVE=2048
export MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS=768

export MIRO_OFF_MAX_INPUT_TOKENS=5752
export MIRO_TOOL_RESULT_GUARD_ENABLED=1
export MIRO_TOOL_RESULT_MAX_TOKENS=1500

mkdir -p "$MIRO_CONTEXT_TRACE_DIR"

echo "Mode: $MODE"
echo "Trace: $MIRO_CONTEXT_TRACE_DIR"

uv run python benchmarks/common_benchmark.py \
  benchmark=gaia-validation-text-103 \
  benchmark.data.data_dir="$(realpath ../../data/gaia-cse597-long-2)" \
  benchmark.execution.max_tasks=2 \
  benchmark.execution.max_concurrent=1 \
  benchmark.execution.pass_at_k=1 \
  agent=miro_gaia_local \
  llm=qwen-3 \
  llm.model_name=mirothinker-8b \
  llm.base_url=http://127.0.0.1:61002/v1 \
  llm.api_key=local \
  llm.max_tokens=2048 \
  llm.max_context_length=8192 \
  llm.async_client=false \
  2>&1 | tee "gaia-final-${MODE}.log"
