#!/usr/bin/env python3
"""Build the exact final 16-task GAIA subset from a local standardized JSONL.

The source/reference are private GAIA files already held by the user.
Never generate or commit questions, answers or restricted records here.
"""
import argparse
import json
from pathlib import Path
import uuid

from verify_real_gaia_subset import ProvenanceError, verify

def validate_task_ids(task_ids):
    if not isinstance(task_ids, (list, tuple)) or len(task_ids) != 16 or any(not isinstance(x, str) or not x.strip() for x in task_ids) or len(set(task_ids)) != 16:
        raise ProvenanceError("Expected 16 unique nonempty task IDs")
    return tuple(task_ids)


def build_subset(source: Path, output_dir: Path, trusted_reference: Path, task_ids):
    task_ids = validate_task_ids(task_ids)
    source = source.expanduser().resolve(strict=True)
    trusted_reference = trusted_reference.expanduser().resolve(strict=True)
    output_dir = output_dir.expanduser().resolve()
    destination = output_dir / "standardized_data.jsonl"
    selection_manifest = output_dir / "selection_manifest.json"
    if destination.exists() or selection_manifest.exists():
        raise ProvenanceError(
            f"Refusing to overwrite existing subset or manifest in {output_dir}"
        )
    if source == destination:
        raise ProvenanceError("Source file and destination must differ")

    requested = set(task_ids)
    selected = {}
    with source.open(encoding="utf-8") as handle:
        for lineno, raw in enumerate(handle, 1):
            if not raw.strip():
                continue
            try:
                record = json.loads(raw)
            except json.JSONDecodeError as exc:
                raise ProvenanceError(
                    f"Source line {lineno} is invalid JSON: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ProvenanceError(f"Source line {lineno} is not an object")
            task_id = record.get("task_id")
            if task_id not in requested:
                continue
            if task_id in selected:
                raise ProvenanceError(f"Duplicate selected task ID: {task_id}")
            if "task_question" not in record or "ground_truth" not in record:
                raise ProvenanceError(
                    f"Task {task_id} is not a standardized GAIA record"
                )
            selected[task_id] = record

    missing = [task_id for task_id in task_ids if task_id not in selected]
    if missing:
        raise ProvenanceError(
            f"Full source standardized_data.jsonl is missing "
            f"{len(missing)} task IDs:\n" + "\n".join(missing)
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    temporary = output_dir / (".gaia16-" + uuid.uuid4().hex + ".jsonl")
    try:
        with temporary.open("x", encoding="utf-8") as handle:
            for task_id in task_ids:
                handle.write(
                    json.dumps(selected[task_id], ensure_ascii=False) + "\n"
                )

        # Independent reference verifies the exact original questions,
        # answers, no attachments, and precisely 16 records.
        report = verify(temporary, trusted_reference, "validation", expected_count=16)
        if report["ordered_task_ids"] != list(task_ids):
            raise ProvenanceError("Task ordering unexpectedly changed")

        # Move only after the provenance check passed. Source is never modified.
        if destination.exists() or selection_manifest.exists():
            raise ProvenanceError("Output appeared during preparation; refusing overwrite")
        temporary.replace(destination)
        # Report hashes, IDs and verification status only. No task content.
        report["subset_sha256"] = __import__("hashlib").sha256(
            destination.read_bytes()
        ).hexdigest()
        selection_manifest.write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    finally:
        temporary.unlink(missing_ok=True)

    print("PASS: prepared exactly 16 original GAIA validation tasks")
    print("Dataset:", destination)
    print("Manifest:", selection_manifest)
    print("Subset SHA-256:", report["subset_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path,
                        help="Full private GAIA standardized_data.jsonl")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory for exactly 16 selected tasks")
    parser.add_argument("--trusted-gaia-reference", required=True, type=Path,
                        help="Independent genuine GAIA validation export")
    parser.add_argument("--task-ids-file", required=True, type=Path)
    args = parser.parse_args()
    try:
        build_subset(args.source, args.output_dir, args.trusted_gaia_reference,
                     json.loads(args.task_ids_file.read_text()))
    except (ProvenanceError, OSError, json.JSONDecodeError) as exc:
        parser.exit(2, f"FAIL: {exc}\n")


if __name__ == "__main__":
    main()
