#!/usr/bin/env bash

set -euo pipefail

MODE="${1:-}"

case "$MODE" in
    off|native|sync|async) ;;
    *)
        echo "Usage: $0 {off|native|sync|async}"
        exit 1
        ;;
esac

# Verify credentials without exposing them.
: "${SERPER_API_KEY:?SERPER_API_KEY is missing}"
: "${E2B_API_KEY:?E2B_API_KEY is missing}"

export JINA_API_KEY="${JINA_API_KEY:-}"
export JINA_BASE_URL="${JINA_BASE_URL:-https://r.jina.ai}"
export SERPER_BASE_URL="${SERPER_BASE_URL:-https://google.serper.dev}"

# Execution budget.
export MIRO_MAX_CONSECUTIVE_ROLLBACKS=2
export MIRO_EXTRA_ATTEMPTS_BUFFER=10

# Compaction configuration.
export MIRO_COMPACTION_MODE="$MODE"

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

export OPENAI_API_KEY=local-evaluation-placeholder

# Unique trace directory for each run.
RUN_ID="$(date +%Y%m%d-%H%M%S)"

export MIRO_CONTEXT_TRACE_DIR="${MIRO_TRACE_ROOT:-$PWD/context_traces}/search-smoke-budget10/${MODE}/${RUN_ID}"

mkdir -p "$MIRO_CONTEXT_TRACE_DIR"

LOG="gaia-search-smoke-budget10-${MODE}-${RUN_ID}.log"

echo "========================================"
echo "Compaction mode: $MODE"
echo "Maximum turns: 10"
echo "Maximum loop attempts: 20"
echo "Rollback threshold: 2"
echo "Trace directory: $MIRO_CONTEXT_TRACE_DIR"
echo "Log file: $LOG"
echo "========================================"

uv run --no-sync python benchmarks/common_benchmark.py \
    benchmark=gaia-validation-text-103 \
    benchmark.data.data_dir="$(realpath ../../data/gaia-cse597-truncation-test)" \
    benchmark.execution.max_tasks=1 \
    benchmark.execution.max_concurrent=1 \
    benchmark.execution.pass_at_k=1 \
    agent=miro_gaia_local_search \
    agent.main_agent.max_turns=10 \
    llm=qwen-3 \
    llm.model_name=mirothinker-8b \
    llm.base_url=http://127.0.0.1:61002/v1 \
    llm.api_key=local \
    llm.max_tokens=2048 \
    llm.max_context_length=8192 \
    llm.async_client=false \
    2>&1 | tee "$LOG"

echo "Completed mode: $MODE"
echo "Log: $LOG"
echo "Traces: $MIRO_CONTEXT_TRACE_DIR"
