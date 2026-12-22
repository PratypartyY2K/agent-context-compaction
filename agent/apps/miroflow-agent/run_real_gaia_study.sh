#!/usr/bin/env bash
# Live GAIA validation accuracy only; no fixed histories or synthetic benchmark cases.
set -euo pipefail
MODE="${1:?Usage: GAIA_DATA_DIR=... GAIA_TRUSTED_REFERENCE=... STUDY_OUT=... bash run_real_gaia_study.sh sync|async}"
case "$MODE" in
  sync|async) ;;
  *) echo "Study mode must be sync or async: $MODE" >&2; exit 2 ;;
esac
: "${GAIA_DATA_DIR:?Supply directory of real GAIA standardized_data.jsonl}"
: "${GAIA_TRUSTED_REFERENCE:?Supply independent official GAIA validation export}"
: "${STUDY_OUT:?Supply dedicated study output root}"
: "${SERPER_API_KEY:?SERPER_API_KEY is required}"
: "${JINA_API_KEY:?JINA_API_KEY is required}"
: "${E2B_API_KEY:?E2B_API_KEY is required}"

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$APP_DIR/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python}"
GAIA_DATA_DIR="$(realpath "$GAIA_DATA_DIR")"
GAIA_TRUSTED_REFERENCE="$(realpath "$GAIA_TRUSTED_REFERENCE")"
STUDY_OUT="$(realpath -m "$STUDY_OUT")"
RUN_DIR="$STUDY_OUT/$MODE"
if [[ -e "$RUN_DIR" ]]; then
  echo "Refusing to reuse existing run directory: $RUN_DIR" >&2
  exit 2
fi
mkdir -p "$RUN_DIR"
cd "$APP_DIR"
export PYTHONPATH="$APP_DIR:$REPO_DIR/agent/libs/miroflow-tools/src${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON_BIN" verify_real_gaia_subset.py \
  --subset "$GAIA_DATA_DIR/standardized_data.jsonl" \
  --trusted-gaia-reference "$GAIA_TRUSTED_REFERENCE" \
  --split validation \
  --manifest "$RUN_DIR/gaia_provenance.json"

# Require exact same subset and trusted source across sync/async arms.
OTHER_MODE="sync"
[[ "$MODE" == sync ]] && OTHER_MODE="async"
if [[ -f "$STUDY_OUT/$OTHER_MODE/gaia_provenance.json" ]]; then
  "$PYTHON_BIN" - "$RUN_DIR/gaia_provenance.json" "$STUDY_OUT/$OTHER_MODE/gaia_provenance.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as f:
    current = json.load(f)
with open(sys.argv[2], encoding="utf-8") as f:
    previous = json.load(f)
for key in ("subset_sha256", "reference_sha256", "ordered_task_ids", "split"):
    if current[key] != previous[key]:
        raise SystemExit(f"STOP: sync/async GAIA provenance mismatch: {key}")
print("PASS: identical real GAIA task subset in both arms")
PY
fi

COUNT="$("$PYTHON_BIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["task_count"])' "$RUN_DIR/gaia_provenance.json")"
[[ "$COUNT" -gt 0 ]] || { echo "No verified tasks" >&2; exit 2; }

export MIRO_COMPACTION_MODE="$MODE"
export MIRO_ASYNC_SLM_ENABLED=1
export MIRO_ASYNC_SLM_METHOD_B_ENABLED=1
export MIRO_ASYNC_SLM_BASE_URL="${MIRO_ASYNC_SLM_BASE_URL:-http://127.0.0.1:61003/v1}"
export MIRO_ASYNC_SLM_MODEL="${MIRO_ASYNC_SLM_MODEL:-local-slm-1.5b}"
export MIRO_ASYNC_SLM_API_KEY="${MIRO_ASYNC_SLM_API_KEY:-local}"
export MIRO_ASYNC_SLM_TRIGGER_TOKENS=4200
export MIRO_ASYNC_SLM_HARD_INPUT_LIMIT=6900
export MIRO_ASYNC_SLM_OUTPUT_RESERVE=900
export MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS=512
export MIRO_ASYNC_SLM_MIN_SAVING_TOKENS=100
export MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS=2500
export MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS=800
export MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP=1
export MIRO_ASYNC_SLM_TASK_AWARE_VIEW=1
export MIRO_CONTEXT_TRACE_DIR="$RUN_DIR/context_traces"
export OPENAI_API_KEY="${OPENAI_API_KEY:-local-evaluation-placeholder}"
export BENCHMARK_URL_GUARD=1
export MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=0
export MIRO_RETRIEVAL_LEAD_PRESERVATION=0
export MIRO_RETRIEVAL_RECOVERY_FEEDBACK=0
# Enable schema-constrained generation for both real-GAIA study arms.
# Live compatibility and targeted offline evidence checks were completed.
export MIRO_SLM_STRUCTURED_JSON=1

"$PYTHON_BIN" - "$RUN_DIR/run_config.json" "$MODE" "$COUNT" <<'PY'
import json, os, subprocess, sys
from pathlib import Path
path, mode, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
names = [
    "MIRO_COMPACTION_MODE", "MIRO_ASYNC_SLM_ENABLED",
    "MIRO_ASYNC_SLM_METHOD_B_ENABLED", "MIRO_ASYNC_SLM_TRIGGER_TOKENS",
    "MIRO_ASYNC_SLM_HARD_INPUT_LIMIT", "MIRO_ASYNC_SLM_OUTPUT_RESERVE",
    "MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS", "MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS",
    "MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS", "MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP",
    "MIRO_ASYNC_SLM_TASK_AWARE_VIEW", "MIRO_SEARCH_TO_DOCUMENT_GUIDANCE",
    "MIRO_RETRIEVAL_LEAD_PRESERVATION", "MIRO_RETRIEVAL_RECOVERY_FEEDBACK",
    "BENCHMARK_URL_GUARD", "MIRO_SLM_STRUCTURED_JSON"
]
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
obj = {"git_sha": sha, "mode": mode, "verified_task_count": count,
       "flags": {n: os.getenv(n, "") for n in names}}
Path(path).write_text(json.dumps(obj, indent=2) + "\n")
PY

printf 'Run %s: %d genuine GAIA validation tasks; traces in %s\n' "$MODE" "$COUNT" "$RUN_DIR/context_traces"
"$PYTHON_BIN" benchmarks/common_benchmark.py \
  benchmark=gaia-validation-text-103 \
  "benchmark.data.data_dir=$GAIA_DATA_DIR" \
  "benchmark.execution.max_tasks=$COUNT" \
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
  "hydra.run.dir=$RUN_DIR/hydra" \
  2>&1 | tee "$RUN_DIR/console.log"
