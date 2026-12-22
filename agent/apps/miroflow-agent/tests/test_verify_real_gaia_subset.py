"""Offline tests for GAIA provenance checking.

Fixtures are deliberately synthetic *unit-test inputs*, not GAIA benchmark tasks
or GAIA accuracy measurements. The production study requires genuine GAIA data.
"""
import json
import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "verify_real_gaia_subset.py"
spec = importlib.util.spec_from_file_location("gaia_provenance_checker", MODULE_PATH)
assert spec is not None and spec.loader is not None
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def write(path, records):
    path.write_text("".join(json.dumps(x) + "\n" for x in records), encoding="utf-8")
    return path


def sample(tmp_path):
    reference = write(tmp_path / "trusted_export.jsonl", [
        {"task_id": "id-A", "Question": "Q A?", "Final answer": "Answer A", "file_name": ""},
        {"task_id": "id-B", "Question": "Q B?", "Final answer": "Answer B", "file_name": ""},
    ])
    subset = write(tmp_path / "standardized_data.jsonl", [
        {"task_id": "id-B", "task_question": "Q B?", "ground_truth": "Answer B"}
    ])
    return subset, reference


def test_exact_reference_match_and_manifest_has_no_answers(tmp_path):
    subset, reference = sample(tmp_path)
    result = gate.verify(subset, reference, "validation", expected_count=1)
    assert result["ordered_task_ids"] == ["id-B"]
    assert result["task_count"] == 1
    assert "Answer B" not in json.dumps(result)


def test_modified_question_rejected(tmp_path):
    subset, reference = sample(tmp_path)
    write(subset, [{"task_id": "id-B", "task_question": "Altered", "ground_truth": "Answer B"}])
    with pytest.raises(gate.ProvenanceError, match="question differs"):
        gate.verify(subset, reference, "validation")


def test_modified_answer_rejected(tmp_path):
    subset, reference = sample(tmp_path)
    write(subset, [{"task_id": "id-B", "task_question": "Q B?", "ground_truth": "Fake"}])
    with pytest.raises(gate.ProvenanceError, match="answer differs"):
        gate.verify(subset, reference, "validation")


def test_unknown_task_rejected(tmp_path):
    subset, reference = sample(tmp_path)
    write(subset, [{"task_id": "fabricated", "task_question": "Q", "ground_truth": "A"}])
    with pytest.raises(gate.ProvenanceError, match="not found"):
        gate.verify(subset, reference, "validation")


def test_duplicate_selected_ids_rejected(tmp_path):
    subset, reference = sample(tmp_path)
    row = {"task_id": "id-B", "task_question": "Q B?", "ground_truth": "Answer B"}
    write(subset, [row, row])
    with pytest.raises(gate.ProvenanceError, match="Duplicate selected"):
        gate.verify(subset, reference, "validation")


def test_same_file_cannot_be_its_own_reference(tmp_path):
    _, reference = sample(tmp_path)
    with pytest.raises(gate.ProvenanceError, match="separate trusted"):
        gate.verify(reference, reference, "validation")


def test_test_split_not_accepted(tmp_path):
    subset, reference = sample(tmp_path)
    with pytest.raises(gate.ProvenanceError, match="validation"):
        gate.verify(subset, reference, "test")


def test_attachment_tasks_rejected_for_text_only_study(tmp_path):
    subset, reference = sample(tmp_path)
    write(reference, [{"task_id": "id-B", "Question": "Q B?", "Final answer": "Answer B", "file_name": "data.pdf"}])
    with pytest.raises(gate.ProvenanceError, match="attachment"):
        gate.verify(subset, reference, "validation")


def test_expected_count_is_enforced(tmp_path):
    subset, reference = sample(tmp_path)
    with pytest.raises(gate.ProvenanceError, match="Expected"):
        gate.verify(subset, reference, "validation", expected_count=2)
