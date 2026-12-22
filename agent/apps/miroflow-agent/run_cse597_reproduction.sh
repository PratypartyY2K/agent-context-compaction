#!/usr/bin/env bash
# Reproduce the documented CSE 597 GAIA *configuration* using a supplied subset.
# Historical results still refer to the frozen Nov 26 runs and earlier code.
set -euo pipefail

MODE="${1:?Usage: bash run_cse597_reproduction.sh off|native|sync|async|truly_async}"
case "$MODE" in
  off|native|sync|async|truly_async) ;;
  *) echo "Invalid mode: $MODE" >&2; exit 2 ;;
esac

: "${GAIA_DATA_DIR:?Set GAIA_DATA_DIR to the exact local 10-task GAIA subset}"
: "${SERPER_API_KEY:?SERPER_API_KEY must be set for Google Search}"
: "${E2B_API_KEY:?E2B_API_KEY must be set for the configured Python tool}"

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GAIA_DATA_DIR="$(realpath "$GAIA_DATA_DIR")"
if [[ ! -d "$GAIA_DATA_DIR" ]]; then
  echo "GAIA_DATA_DIR is not a directory: $GAIA_DATA_DIR" >&2
  exit 2
fi
cd "$APP_DIR"

export MIRO_COMPACTION_MODE="$MODE"
export MIRO_CONTEXT_TRACE_DIR="${MIRO_CONTEXT_TRACE_DIR:-${APP_DIR}/../../../logs/context_traces/reproduction/${MODE}/$(date +%Y%m%d-%H%M%S)}"
export MIRO_ASYNC_SLM_BASE_URL="${MIRO_ASYNC_SLM_BASE_URL:-http://127.0.0.1:61003/v1}"
export MIRO_ASYNC_SLM_MODEL="${MIRO_ASYNC_SLM_MODEL:-local-slm-1.5b}"
export MIRO_ASYNC_SLM_API_KEY="${MIRO_ASYNC_SLM_API_KEY:-local}"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-evaluation-placeholder}"

# Values recorded for the 8K / 10-turn comparison.
export MIRO_ASYNC_SLM_TRIGGER_TOKENS=4200
export MIRO_ASYNC_SLM_HARD_INPUT_LIMIT=7800
export MIRO_ASYNC_SLM_OUTPUT_RESERVE=2048
export MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS=768
export MIRO_ASYNC_SLM_MIN_SAVING_TOKENS=100
export MIRO_OFF_MAX_INPUT_TOKENS=5752
export MIRO_TOOL_RESULT_GUARD_ENABLED=1
export MIRO_TOOL_RESULT_MAX_TOKENS=1500
export MIRO_MAX_CONSECUTIVE_ROLLBACKS=2
export MIRO_EXTRA_ATTEMPTS_BUFFER=10

# Exclude later diagnostic feature flags from the historical configuration.
export MIRO_NATIVE_CONTEXT_POLICY=original
export MIRO_FINALIZATION_MODE=original
export MIRO_INVALID_TOOL_FEEDBACK=0
export MIRO_READER_DIAGNOSTIC=0
export MIRO_RETRIEVAL_PLANNING=0

# Background compaction needs a non-blocking main-model call (the client also
# forces this for async and truly_async).
ASYNC_CLIENT=false
[[ "$MODE" == async || "$MODE" == truly_async ]] && ASYNC_CLIENT=true
# Main-agent turn budget; 10 matches the historical configuration.
MAX_TURNS="${MIRO_MAX_TURNS:-10}"

mkdir -p "$MIRO_CONTEXT_TRACE_DIR"
printf 'Mode: %s\nGAIA subset: %s\nTrace directory: %s\n' \
  "$MODE" "$GAIA_DATA_DIR" "$MIRO_CONTEXT_TRACE_DIR"

uv run --no-sync python benchmarks/common_benchmark.py \
  benchmark=gaia-validation-text-103 \
  "benchmark.data.data_dir=$GAIA_DATA_DIR" \
  benchmark.execution.max_tasks=10 \
  benchmark.execution.max_concurrent=1 \
  benchmark.execution.pass_at_k=1 \
  agent=miro_gaia_local_search \
  "agent.main_agent.max_turns=$MAX_TURNS" \
  llm=qwen-3 \
  llm.model_name=mirothinker-8b \
  llm.base_url=http://127.0.0.1:61002/v1 \
  llm.api_key=local \
  llm.max_tokens=2048 \
  llm.max_context_length=8192 \
  "llm.async_client=$ASYNC_CLIENT"

