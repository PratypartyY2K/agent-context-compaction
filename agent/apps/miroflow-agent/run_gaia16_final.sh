#!/usr/bin/env bash
# Final GAIA16 paired accuracy experiment. Run sequentially with a fresh STUDY_OUT.
set -euo pipefail

MODE="${1:-}"
case "$MODE" in
  sync|async) ;;
  *) echo "Usage: STUDY_OUT=... GAIA_DATA_DIR=... GAIA_TRUSTED_REFERENCE=... bash run_gaia16_final.sh sync|async" >&2; exit 2 ;;
esac

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$APP_DIR"

: "${GAIA_DATA_DIR:?Missing GAIA16 data directory}"
: "${GAIA_TRUSTED_REFERENCE:?Missing independent trusted reference}"
: "${STUDY_OUT:?Missing dedicated output root}"

if [[ ! -f "$GAIA_DATA_DIR/standardized_data.jsonl" ]]; then
  echo "Missing GAIA16 subset: $GAIA_DATA_DIR/standardized_data.jsonl" >&2
  exit 2
fi

# The canonical launcher pins retrieval interventions to 0, structured SLM
# JSON to 1, compaction settings, 8192 context and 2048 generation.
# Do not silently turn on unmeasured retrieval interventions.
export MIRO_FINALIZATION_MODE=robust
# Must explicitly opt in; both arms must use the same value.
: "${MIRO_FINAL_ANSWER_NONTHINKING:=0}"
case "$MIRO_FINAL_ANSWER_NONTHINKING" in
  0|1) ;;
  *) echo "MIRO_FINAL_ANSWER_NONTHINKING must be 0 or 1" >&2; exit 2 ;;
esac
export MIRO_FINAL_ANSWER_NONTHINKING
# Method B, structured SLM JSON and evidence controls are set by the
# canonical run_real_gaia_study.sh. Avoid maintaining the same flags twice.

python - "$GAIA_DATA_DIR/standardized_data.jsonl" <<'PY'
import json
import sys
from prepare_gaia16_subset import TASK_IDS

with open(sys.argv[1], encoding="utf-8") as stream:
    records = [json.loads(line) for line in stream if line.strip()]
ids = [record.get("task_id") for record in records]
if ids != list(TASK_IDS):
    raise SystemExit(
        "STOP: GAIA16 subset must contain exactly the 16 locked task IDs "
        "in their specified order."
    )
print("PASS: exact 16-task order matched")
PY

if [[ -e "$STUDY_OUT/$MODE" ]]; then
  echo "STOP: output directory already exists: $STUDY_OUT/$MODE" >&2
  exit 2
fi

mkdir -p "$STUDY_OUT"
SETTINGS="$STUDY_OUT/gaia16_final_settings.json"
python - "$SETTINGS" "$MODE" <<'PY'
import json
import os
from pathlib import Path
import subprocess
import sys

file = Path(sys.argv[1])
mode = sys.argv[2]
observed = {
    "study": "CSE597 GAIA16 paired final",
    "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    "git_branch": subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
    "modes_expected": ["sync", "async"],
    "finalization": "robust",
    "nonthinking_final_recovery": os.environ["MIRO_FINAL_ANSWER_NONTHINKING"],
    "main_model_max_tokens": 2048,
    "main_model_context_length": 8192,
    "subset_path": str(Path(os.environ["GAIA_DATA_DIR"]).resolve()),
    "retrieval_interventions": {
        "MIRO_SEARCH_TO_DOCUMENT_GUIDANCE": "0",
        "MIRO_RETRIEVAL_LEAD_PRESERVATION": "0",
        "MIRO_RETRIEVAL_RECOVERY_FEEDBACK": "0",
    },
    "slm_method_b": "1",
    "slm_structured_json": "1",
    "slm_exact_evidence_dedup": "1",
    "slm_task_aware_view": "1",
}
if file.exists():
    previous = json.loads(file.read_text(encoding="utf-8"))
    if previous != observed:
        raise SystemExit("STOP: paired configuration differs from first arm")
else:
    file.write_text(json.dumps(observed, indent=2) + "\n", encoding="utf-8")
print(f"PASS: frozen configuration for {mode}; commit {observed['git_sha'][:12]}")
PY

bash run_real_gaia_study.sh "$MODE"
