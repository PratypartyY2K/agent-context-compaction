#!/usr/bin/env python3
"""Read-only failure audit for CSE597 robustness study.
Reads the existing 60-condition results and per-condition traces.
Writes NEW files under <root>/analysis/failure_audit.
No inference, no changes to results, model servers or production code.
"""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

ARMS = ("off", "legacy_sync", "revised_sync", "revised_async")
REVISED = ("revised_sync", "revised_async")


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def output_path(root, row):
    mode = "async" if row["arm"] == "revised_async" else "off" if row["arm"] == "off" else "sync"
    k = row["requested_compactions"]
    return root / "arms" / row["arm"] / "conditions" / f"{row['case_id']}__{mode}__k{k}"


def classification(row, response):
    if not row["protocol_valid"] or row["actual_commits"] != row["requested_compactions"]:
        return "protocol_invalid"
    if row["task_correct"]:
        return "correct"
    if response is None:
        return "missing_final_response"
    if row.get("finish_reason") == "length":
        return "length_truncated"
    if response.get("error") or row.get("error"):
        return "request_or_evaluation_error"
    if not response.get("completed"):
        return "completed_without_parseable_answer"
    return "completed_incorrect"


def raw_extractable(raw, fields):
    """Inspection aid only; NEVER count extractable JSON in truncated output as correct."""
    decoder = json.JSONDecoder()
    candidates = []
    for m in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw[m.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and all(f in obj for f in fields):
            candidates.append(obj)
    return candidates[-1] if candidates else None


def reason_hint(raw):
    lower = raw.lower()
    hints = []
    if "unverified" in lower or "not verified" in lower:
        hints.append("discusses verification")
    if "supersed" in lower or "amend" in lower or "draft" in lower:
        hints.append("discusses revisions/authority")
    if "cannot" in lower or "missing" in lower or "unknown" in lower:
        hints.append("expresses evidence uncertainty")
    if raw.count("<think>") and "</think>" not in raw:
        hints.append("unfinished visible reasoning")
    return "; ".join(hints) or "no obvious lexical hint"


def audit(root, output_dir):
    src = root / "robustness_results.jsonl"
    manifest = load_json(root / "manifest.json")
    rows = load_rows(src)
    keys = [(r["arm"], r["case_id"]) for r in rows]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Duplicate condition in results JSONL")
    expected = {(a, c) for a in manifest["configuration"]["arms"]
                for c in manifest["configuration"]["cases"]}
    if set(keys) != expected:
        raise RuntimeError(f"Missing {len(expected-set(keys))}, unexpected {len(set(keys)-expected)} conditions")

    output_dir.mkdir(parents=True, exist_ok=True)
    details = []
    for row in sorted(rows, key=lambda r: (r["arm"], r["case_id"])):
        folder = output_path(root, row)
        rpath = folder / "main_response.json"
        cpath = folder / "result.json"
        response = load_json(rpath) if rpath.is_file() else None
        compaction = load_json(cpath) if cpath.is_file() else {}
        meta = load_json(root / "case_metadata" / f"{row['case_id']}.json")
        truth = load_json(root / "ground_truth" / f"{row['case_id']}.json")
        raw = (response or {}).get("raw_response", "") or ""
        answer = (response or {}).get("parsed_answer")
        if answer is None:
            answer = row.get("parsed_answer")
        fields = list(truth.keys())
        extractable = raw_extractable(raw, fields)
        incorrect = []
        if isinstance(answer, dict):
            incorrect = [f for f in fields if
                         type(answer.get(f)) != type(truth[f]) or answer.get(f) != truth[f]]
        checks = row.get("source_checks") or {}
        missing_evidence = [k for k, v in checks.items() if not v]
        category = classification(row, response)
        if category == "correct" and (not row["protocol_valid"] or len(incorrect)):
            raise RuntimeError(f"Inconsistent result for {row['arm']}/{row['case_id']}")
        detail = {
            "arm": row["arm"],
            "case_id": row["case_id"],
            "family": row["family"],
            "category": category,
            "valid": row["protocol_valid"],
            "commits": row["actual_commits"],
            "requested": row["requested_compactions"],
            "source_backed": sum(bool(v) for v in checks.values()) if checks else None,
            "missing_source_literals": missing_evidence,
            "completed": row["completed"],
            "correct": row["task_correct"],
            "finish_reason": row.get("finish_reason"),
            "completion_tokens": row.get("completion_tokens"),
            "wrong_fields_if_parsed": incorrect,
            "extractable_json_in_raw": extractable is not None,
            "extractable_json_matches_truth": (extractable == truth) if extractable else None,
            "error": row.get("error"),
            "compaction_failure": compaction.get("failure"),
            "reasoning_hint": reason_hint(raw),
            "raw_response_start": raw[:350],
            "raw_response_end": raw[-550:],
            "trace_dir": str(folder),
        }
        details.append(detail)

    csv_cols = [k for k in details[0] if k not in ("raw_response_start","raw_response_end")]
    with (output_dir / "conditions.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_cols)
        writer.writeheader()
        for r in details:
            writer.writerow({k: json.dumps(r[k]) if isinstance(r[k], (list, dict)) else r[k]
                             for k in csv_cols})
    (output_dir / "conditions.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")

    issues = [d for d in details if d["arm"] in REVISED and d["category"] != "correct"]
    categories = defaultdict(lambda: defaultdict(int))
    for d in details:
        categories[d["arm"]][d["category"]] += 1

    md = [
        "# CSE597 robustness: offline failure audit", "",
        "Read-only analysis of saved runs. No new model calls, no reruns, no changes to existing data.",
        "",
        "## Summary by policy", "",
        "| Arm | Correct | Protocol invalid | Length truncated | Completed incorrect | Other answer failures |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in manifest["configuration"]["arms"]:
        c = categories[arm]
        other = sum(v for k, v in c.items()
                    if k not in ("correct", "protocol_invalid", "length_truncated", "completed_incorrect"))
        md.append(f"| {arm} | {c['correct']} | {c['protocol_invalid']} | "
                  f"{c['length_truncated']} | {c['completed_incorrect']} | {other} |")

    md += ["", "## Revised-policy failures", ""]
    if not issues:
        md.append("No failures in revised arms.")
    for d in issues:
        md += [
            f"### {d['arm']} / {d['case_id']}",
            f"- Category: **{d['category']}**; commits {d['commits']}/{d['requested']}; "
            f"source-backed literals: {d['source_backed']}/6",
            f"- Finish reason: `{d['finish_reason']}`; generation tokens: `{d['completion_tokens']}`",
            f"- Missing evidence: `{d['missing_source_literals']}`; "
            f"wrong fields when parsed: `{d['wrong_fields_if_parsed']}`",
            f"- Compaction failure: `{d['compaction_failure']}`; error: `{d['error']}`",
            f"- Extractable JSON in raw output: `{d['extractable_json_in_raw']}` "
            f"(never scored if truncated)",
            f"- Lexical clues, **not established causal diagnosis**: {d['reasoning_hint']}",
            f"- Trace directory: `{d['trace_dir']}`", "",
            "Response beginning:", "```text", d["raw_response_start"], "```",
            "Response ending:", "```text", d["raw_response_end"], "```", ""
        ]
    md += [
        "## Interpretation and limits", "",
        "- Protocol-invalid rows are **not** completed k=4 runs; diagnose from compactor failure trace.",
        "- A source-backed score checks provenance of selected literals, not semantic task correctness or complete history preservation.",
        "- Wrong-field lists are meaningful only for parsed answers; absence is not proof that the model knew no answer.",
        "- Text extracted from a truncated reasoning response never counts as a completed final answer.",
        "- Lexical response hints identify themes for manual review, not proven failure causes.",
        "- The two revised modes are paired on the same synthetic histories; avoid counting them as 30 independent tasks.",
        "",
    ]
    (output_dir / "FAILURE_AUDIT.md").write_text("\n".join(md), encoding="utf-8")
    print(f"Audited {len(details)} conditions; {len(issues)} revised-arm failures.")
    for arm in REVISED:
        print(f"\n{arm}:")
        for d in issues:
            if d["arm"] == arm:
                print(f"  {d['case_id']}: {d['category']}; commits={d['commits']}/{d['requested']}; "
                      f"source={d['source_backed']}/6; finish={d['finish_reason']}")
    print(f"\nReport: {output_dir / 'FAILURE_AUDIT.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("offline_diagnostics/robustness_15_v1"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or args.root / "analysis" / "failure_audit"
    audit(args.root, output)
