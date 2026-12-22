#!/usr/bin/env python3
"""Fail-closed provenance check for a GAIA evaluation subset.

Compare every selected record against a separately obtained, trusted GAIA
validation reference export (original fields or canonical standardized fields).
No questions/answers or credentials are written to the manifest.
A self-declared label or a selection manifest is never proof of authenticity.
"""
import argparse
import hashlib
import json
from pathlib import Path


class ProvenanceError(ValueError):
    pass


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_jsonl(path, label):
    if not path.is_file():
        raise ProvenanceError(f"{label} missing: {path}")
    records = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as e:
            raise ProvenanceError(f"{label} line {i} invalid JSON: {e}") from e
        if not isinstance(row, dict):
            raise ProvenanceError(f"{label} line {i} is not a JSON object")
        records.append(row)
    if not records:
        raise ProvenanceError(f"{label} is empty")
    return records


def _field(row, names, label, line):
    values = [row[name] for name in names if name in row]
    if len(values) != 1 or not isinstance(values[0], str) or not values[0].strip():
        raise ProvenanceError(
            f"{label} line {line} must have exactly one nonempty field from {names}"
        )
    return values[0]


def _canonical(row, label, line, reference=False):
    # Official GAIA originals use task_id / Question / Final answer.
    # Standardized MiroFlow records use task_id / task_question / ground_truth.
    question_names = ("Question", "task_question") if reference else ("task_question",)
    answer_names = ("Final answer", "ground_truth") if reference else ("ground_truth",)
    return {
        "task_id": _field(row, ("task_id",), label, line),
        "question": _field(row, question_names, label, line),
        "answer": _field(row, answer_names, label, line),
        "file_name": row.get("file_name") or row.get("file_path") or row.get("file") or "",
    }


def verify(subset_path, reference_path, split, expected_count=None):
    subset_path = Path(subset_path).resolve(strict=True)
    reference_path = Path(reference_path).resolve(strict=True)
    if subset_path == reference_path:
        raise ProvenanceError(
            "Reference must be a separate trusted GAIA export, not the evaluated subset"
        )
    if split != "validation":
        raise ProvenanceError("Only GAIA validation records are supported by this study gate")
    reference = {}
    for idx, row in enumerate(_load_jsonl(reference_path, "reference"), 1):
        record = _canonical(row, "reference", idx, reference=True)
        task_id = record["task_id"]
        if task_id in reference:
            raise ProvenanceError(f"Duplicate reference task_id {task_id}")
        reference[task_id] = record
    selected = []
    seen = set()
    for idx, row in enumerate(_load_jsonl(subset_path, "subset"), 1):
        item = _canonical(row, "subset", idx)
        task_id = item["task_id"]
        if task_id in seen:
            raise ProvenanceError(f"Duplicate selected task_id {task_id}")
        seen.add(task_id)
        original = reference.get(task_id)
        if original is None:
            raise ProvenanceError(
                f"Selected task {task_id} not found in trusted GAIA validation reference"
            )
        for name in ("question", "answer"):
            if item[name] != original[name]:
                raise ProvenanceError(
                    f"Selected task {task_id} {name} differs from trusted GAIA reference"
                )
        if original["file_name"] or item["file_name"]:
            raise ProvenanceError(
                f"Task {task_id} has an attachment; this gate is limited to GAIA text-only tasks"
            )
        selected.append(task_id)
    if expected_count is not None and len(selected) != expected_count:
        raise ProvenanceError(
            f"Expected {expected_count} tasks but validated {len(selected)}"
        )
    return {
        "source_type": "GAIA validation, externally supplied trusted reference",
        "verification": "exact task_id, question and answer match",
        "split": split,
        "reference_sha256": digest(reference_path),
        "subset_sha256": digest(subset_path),
        "task_count": len(selected),
        "ordered_task_ids": selected,
        "limitation": (
            "Authenticity of the trusted reference's origin is user-provided; "
            "matching files alone does not cryptographically prove GAIA origin."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subset", required=True, type=Path,
        help="MiroFlow standardized_data.jsonl to evaluate"
    )
    parser.add_argument(
        "--trusted-gaia-reference", required=True, type=Path,
        help="Separately acquired genuine GAIA validation JSONL, NOT a copy of the subset"
    )
    parser.add_argument("--split", required=True, choices=["validation"])
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        data = verify(
            args.subset, args.trusted_gaia_reference, args.split, args.expected_count
        )
        manifest = args.manifest.resolve()
        if manifest in (
            args.subset.resolve(), args.trusted_gaia_reference.resolve()
        ):
            raise ProvenanceError("Manifest path must not overwrite input data")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(
            json.dumps(data, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"PASS: {data['task_count']} exact GAIA validation task matches; "
            f"manifest: {manifest}"
        )
    except (ProvenanceError, OSError) as exc:
        parser.exit(2, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()
