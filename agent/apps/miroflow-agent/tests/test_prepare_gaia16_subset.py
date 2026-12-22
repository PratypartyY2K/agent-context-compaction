"""Synthetic unit checks for final GAIA16 selection; not benchmark records."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from verify_real_gaia_subset import ProvenanceError

spec = importlib.util.spec_from_file_location(
    "prepare_gaia16_subset", APP / "prepare_gaia16_subset.py"
)
assert spec is not None and spec.loader is not None
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


TASK_IDS = tuple(f"synthetic-{i:02}" for i in range(16))

def _write(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def _fixture(tmp_path):
    # Artificial fixture content; IDs are only used to verify ordering.
    source_rows = [
        {"task_id": tid, "task_question": f"Synthetic question {i}?",
         "ground_truth": f"Synthetic answer {i}", "extra_field": i}
        for i, tid in enumerate(TASK_IDS)
    ]
    reference_rows = [
        {"task_id": row["task_id"], "Question": row["task_question"],
         "Final answer": row["ground_truth"]}
        for row in source_rows
    ]
    source = _write(tmp_path / "full_standardized.jsonl", list(reversed(source_rows)))
    reference = _write(tmp_path / "independent_reference.jsonl", reference_rows)
    return source, reference, source_rows


def test_exact_sixteen_in_locked_order_and_original_records(tmp_path):
    source, reference, original = _fixture(tmp_path)
    output = tmp_path / "selected"
    module.build_subset(source, output, reference, TASK_IDS)
    rows = [json.loads(line) for line in
            (output / "standardized_data.jsonl").read_text().splitlines()]
    assert rows == original
    report = json.loads((output / "selection_manifest.json").read_text())
    assert report["ordered_task_ids"] == list(TASK_IDS)
    assert report["task_count"] == 16
    assert "Synthetic question" not in json.dumps(report)
    assert "Synthetic answer" not in json.dumps(report)


def test_missing_task_fails_without_final_output(tmp_path):
    source, reference, original = _fixture(tmp_path)
    _write(source, original[:-1])
    output = tmp_path / "selected"
    with pytest.raises(ProvenanceError, match="missing 1 task IDs"):
        module.build_subset(source, output, reference, TASK_IDS)
    assert not (output / "standardized_data.jsonl").exists()


def test_duplicate_task_rejected(tmp_path):
    source, reference, original = _fixture(tmp_path)
    _write(source, original + [original[0]])
    with pytest.raises(ProvenanceError, match="Duplicate selected task ID"):
        module.build_subset(source, tmp_path / "selected", reference, TASK_IDS)


def test_reference_mismatch_fails_closed(tmp_path):
    source, reference, original = _fixture(tmp_path)
    changed = [dict(row) for row in original]
    changed[0]["ground_truth"] = "incorrect replacement"
    _write(source, changed)
    out = tmp_path / "selected"
    with pytest.raises(ProvenanceError, match="answer differs"):
        module.build_subset(source, out, reference, TASK_IDS)
    assert not (out / "standardized_data.jsonl").exists()


def test_attachment_task_rejected(tmp_path):
    source, reference, original = _fixture(tmp_path)
    changed = [dict(row) for row in original]
    changed[0]["file_name"] = "private.pdf"
    _write(source, changed)
    out = tmp_path / "selected"
    with pytest.raises(ProvenanceError, match="attachment"):
        module.build_subset(source, out, reference, TASK_IDS)
    assert not (out / "standardized_data.jsonl").exists()


def test_will_not_overwrite_existing_subset(tmp_path):
    source, reference, _ = _fixture(tmp_path)
    out = tmp_path / "selected"
    out.mkdir()
    keep = out / "standardized_data.jsonl"
    keep.write_text("original", encoding="utf-8")
    with pytest.raises(ProvenanceError, match="Refusing to overwrite"):
        module.build_subset(source, out, reference, TASK_IDS)
    assert keep.read_text() == "original"


def test_launcher_preserves_frozen_budgets_and_retrieval_flags():
    content = (APP / "run_gaia16_final.sh").read_text()
    canonical = (APP / "run_real_gaia_study.sh").read_text()
    for snippet in (
        "export MIRO_FINALIZATION_MODE=robust",
        "bash run_real_gaia_study.sh \"$MODE\"",
    ):
        assert snippet in content
    for snippet in (
        "llm.max_tokens=2048",
        "llm.max_context_length=8192",
        "export MIRO_SLM_STRUCTURED_JSON=1",
        "export MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP=1",
        "export MIRO_ASYNC_SLM_TASK_AWARE_VIEW=1",
        "export MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=0",
        "export MIRO_RETRIEVAL_LEAD_PRESERVATION=0",
        "export MIRO_RETRIEVAL_RECOVERY_FEEDBACK=0",
    ):
        assert snippet in canonical
