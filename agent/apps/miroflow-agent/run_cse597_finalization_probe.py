#!/usr/bin/env python3
"""CSE597 targeted JSON-finalization diagnostic, eight paired saved contexts.

This script does NOT compact, modify production code, or overwrite earlier results.
It changes the final system/user instructions only, holding the main-model output
limit at 1024 tokens. Strict finish_reason and task correctness are unchanged.

Sources:
  scheduling_v00/v02/v04: original robustness saved final context
  documents_v03: repaired 4/4-commit context from first intervention
"""
import argparse
import copy
import datetime as dt
import hashlib
import json
from pathlib import Path

import run_cse597_primary as primary
import run_cse597_robustness as robust
import run_repeated_compaction_pilot as pilot

ARMS = ("revised_sync", "revised_async")
CASES = ("documents_v03", "scheduling_v00", "scheduling_v02", "scheduling_v04")
DIAGNOSTIC = "cse597-finalization-prompt-only-v1"
SYSTEM_PROMPT = (
    "You are a deterministic record extractor. Produce one final JSON object only. "
    "Use the original tool observations and their authoritative amendments. "
    "Do not restate the evidence, explain, repeat answers, or add analysis. "
    "Output exactly the requested keys with strings and integers as appropriate. "
    "If the answer is determined, finalize immediately."
)
USER_SUFFIX = (
    "\n\nFINAL OUTPUT FORMAT: Emit exactly one compact JSON object with the "
    "requested keys and nothing else. No thinking transcript, commentary, "
    "self-check, restatement, markdown fence, or repeated JSON."
)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def records(path):
    result = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            key = item["arm"], item["case_id"]
            if key in result:
                raise RuntimeError(f"Duplicate condition: {key}")
            result[key] = item
    return result


def condition_dir(root, arm, case_id):
    mode = "sync" if arm == "revised_sync" else "async"
    return root / "arms" / arm / "conditions" / f"{case_id}__{mode}__k4"


def load_jobs(robust_root, intervention_root):
    baseline = records(robust_root / "robustness_results.jsonl")
    intervention = records(intervention_root / "intervention_results.jsonl")
    jobs = []
    for arm in ARMS:
        for case_id in CASES:
            kind, index = case_id.rsplit("_v", 1)
            case = robust.case_family(kind, int(index))
            previous = baseline[arm, case_id]
            if pilot.sha256(case["blocks"]) != previous["history_sha256"]:
                raise RuntimeError(f"Original workload hash mismatch: {arm}/{case_id}")
            if case_id.startswith("documents_"):
                repaired = intervention[arm, case_id]
                if repaired["phase"] != "structured_slm_retry" or not repaired["protocol_valid"] or repaired["commits"] != 4 or not repaired["source_backed"]:
                    raise RuntimeError(f"Missing verified repaired context: {arm}/{case_id}")
                file = condition_dir(intervention_root, arm, case_id) / "final_active_context.json"
                source = "repaired_intervention_4_commits"
            else:
                if not previous["protocol_valid"] or previous["actual_commits"] != 4:
                    raise RuntimeError(f"Original compaction not protocol-valid: {arm}/{case_id}")
                file = condition_dir(robust_root, arm, case_id) / "final_active_context.json"
                source = "original_robustness_4_commits"
            if not file.is_file():
                raise FileNotFoundError(file)
            ctx = load_json(file)
            checks = robust.source_backing(case, ctx)
            if not checks or not all(checks.values()):
                raise RuntimeError(f"Missing required source-backed evidence: {arm}/{case_id}: {checks}")
            jobs.append((arm, case_id, case, ctx, file, source))
    return jobs


def evaluate(args, case, context):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        *copy.deepcopy(context),
        {"role": "user", "content": case["question"] + USER_SUFFIX},
    ]
    try:
        req = primary.model_request(args, messages, args.max_tokens)
        parsed = (
            pilot.json_object_from_text(req["raw_response"], case["fields"])
            if req["finish_reason"] != "length"
            else None
        )
        field_scores = pilot.grade_answer(parsed, case["truth"]) if parsed is not None else None
        return {
            **req,
            "parsed_answer": parsed,
            "completed": bool(req["finish_reason"] != "length" and parsed is not None),
            "field_scores_when_parsed": field_scores,
            "correct_fields_when_parsed": sum(field_scores.values()) if field_scores else None,
            "task_correct": bool(field_scores and all(field_scores.values())),
        }
    except Exception as exc:
        return {"completed": False, "task_correct": False,
                "error": f"{type(exc).__name__}: {exc}"}


def make_report(output, rows):
    lines = [
        "# CSE597 prompt-only finalization diagnostic", "",
        "**Selected-failure follow-up**, not a revision of the frozen 60-condition study.",
        "",
        "Changes only the final system/user formatting instructions. Uses the same "
        "saved evidence contexts and strict final-answer scoring. No compaction runs. "
        "No results have been merged into original accuracy rates.", "",
        f"Main-model generation limit: {rows[0]['max_tokens']} tokens", "",
        "| Policy | History | Context origin | Completed | Correct | Finish reason |",
        "|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['case_id']} | {r['context_source']} | "
                     f"{r['completed']} | {r['task_correct']} | {r.get('finish_reason')} |")
    lines += ["", "## Summary", ""]
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        lines.append(f"- {arm}: {sum(r['task_correct'] for r in subset)}/4 fully correct; "
                     f"{sum(r['completed'] for r in subset)}/4 completed")
    lines += ["", "## Interpretation", "",
              "- These four cases per policy were selected after prior failures; this is not unbiased accuracy.",
              "- A truncated completion is always a failed task even if JSON appears inside unfinished reasoning.",
              "- The intervention tests a prompt-only formatting hypothesis; it does not guarantee model thinking is disabled.",
              "- The documents_v03 context comes from the prior SLM-retry intervention and is not an original protocol-valid result.",
              "- The scheduling_v04 case is a control that succeeded at 2048 tokens in the earlier diagnostic.",
              ""]
    (output / "FINALIZATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("offline_diagnostics/robustness_15_v1"))
    parser.add_argument("--intervention", type=Path, default=Path("offline_diagnostics/robustness_intervention_v1"))
    parser.add_argument("--output", type=Path, default=Path("offline_diagnostics/robustness_finalization_v1"))
    parser.add_argument("--main-url", default="http://127.0.0.1:61002/v1")
    parser.add_argument("--main-model", default="mirothinker-8b")
    parser.add_argument("--max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.max_tokens != 1024:
        parser.error("This controlled prompt-only experiment fixes max_tokens=1024.")
    jobs = load_jobs(args.root, args.intervention)
    if len(jobs) != 8:
        raise RuntimeError(f"Expected 8 jobs, got {len(jobs)}")
    if args.dry_run:
        for arm, case_id, case, ctx, file, source in jobs:
            print(f"{arm:14} {case_id:17} {source:30} {file} sha256={digest(file)[:16]}")
        print("8/8 source-backed contexts verified; no inference calls made.")
        return 0

    if args.output.exists():
        parser.error(f"Refusing to overwrite output directory: {args.output}")
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "version": DIAGNOSTIC,
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selection": "4 targeted histories x 2 revised modes; one recovered control",
        "controlled_changes": "final prompts only",
        "max_tokens": args.max_tokens,
        "main_model": args.main_model,
        "main_url": args.main_url,
        "runner_sha256": digest(Path(__file__)),
        "primary_harness_sha256": digest(Path(primary.__file__)),
        "robustness_harness_sha256": digest(Path(robust.__file__)),
        "contexts": [
            {"arm": arm, "case_id": case_id, "path": str(file),
             "sha256": digest(file), "origin": source,
             "history_sha256": pilot.sha256(case["blocks"])}
            for arm, case_id, case, ctx, file, source in jobs
        ],
    }
    pilot.dump_json(args.output / "manifest.json", manifest)

    results = []
    for i, (arm, case_id, case, ctx, file, source) in enumerate(jobs, 1):
        print(f"[{i}/8] {arm}/{case_id} ({source})", flush=True)
        answer = evaluate(args, case, ctx)
        folder = args.output / "conditions" / arm / case_id
        pilot.dump_json(folder / "main_response.json", answer)
        row = {
            "arm": arm, "case_id": case_id, "family": case["source_family"],
            "intervention": "prompt_only_finalization",
            "context_source": source,
            "context_sha256": digest(file),
            "source_backed": True, "commits": 4,
            "max_tokens": args.max_tokens,
            "completed": answer.get("completed", False),
            "task_correct": answer.get("task_correct", False),
            "finish_reason": answer.get("finish_reason"),
            "completion_tokens": (answer.get("usage") or {}).get("completion_tokens"),
            "correct_fields_when_parsed": answer.get("correct_fields_when_parsed"),
            "error": answer.get("error"),
        }
        pilot.dump_json(folder / "result.json", row)
        pilot.append_jsonl(args.output / "finalization_results.jsonl", row)
        results.append(row)
        print(f"  completed={row['completed']} correct={row['task_correct']} "
              f"finish={row['finish_reason']}; tokens={row['completion_tokens']}", flush=True)
    make_report(args.output, results)
    print(f"\nReport: {args.output/'FINALIZATION_REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
