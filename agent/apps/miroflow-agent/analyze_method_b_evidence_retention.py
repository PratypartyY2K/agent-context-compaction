#!/usr/bin/env python3
"""Offline audit of Method B v5 task-aware omissions from compaction events.

No model calls. This reconstructs prior visible excerpts, NOT the full trusted
ledger. Omitted IDs never previously rendered may be unresolvable from events.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

SOURCE = re.compile(
    r"^- (?:Original tool-result |Tool-result message )([^:]+): (.*)$"
)
TIME = re.compile(r"\b\d{1,2}:\d{2}\s*(?:AM|PM)\b", re.I)
DATE = re.compile(r"\b(?:19|20)\d{2}\b")
IDENTIFIER = re.compile(r"\b[A-Za-z_][A-Za-z0-9_-]*\s*=\s*\S+")


def sources(summary):
    """Extract source-labeled tool observations from a committed summary."""
    result = {}
    in_observations = False
    for line in (summary or "").splitlines():
        if line.strip() == "Other recorded tool observations:":
            in_observations = True
            continue
        if line.startswith("Observed tool errors or warnings"):
            in_observations = False
        if not in_observations:
            continue
        match = SOURCE.match(line.strip())
        if match:
            result.setdefault(match.group(1), []).append(match.group(2))
    return result


def audit(events, expected_answer=None):
    """Return structured audit; unknown omissions remain explicitly unknown."""
    commits = [event for event in events if event.get("event") == "slm_committed"]
    catalog = {}
    rows = []
    for number, event in enumerate(commits, 1):
        validation = event.get("validation") or {}
        visible = sources(event.get("summary") or "")
        duplicates = validation.get("presentation_duplicate_source_ids") or {}

        # Exact-deduped sources retain the quote of their visible equivalent.
        # This is reconstruction of identical text, not a new verification.
        for parent, aliases in duplicates.items():
            parent_quote = catalog.get(parent) or visible.get(parent)
            if parent_quote:
                for alias in aliases:
                    catalog.setdefault(alias, list(parent_quote))

        omitted = validation.get("task_view_omitted_source_ids") or []
        for source_id in omitted:
            known = catalog.get(source_id)
            quoted = known[0] if known else None
            rows.append({
                "commit": number,
                "turn": event.get("turn"),
                "source_id": source_id,
                "status": "recovered_from_prior_commit" if quoted else "unresolved",
                "quote": quoted,
                "has_time": bool(TIME.search(quoted)) if quoted else None,
                "has_year": bool(DATE.search(quoted)) if quoted else None,
                "has_key_value": bool(IDENTIFIER.search(quoted)) if quoted else None,
                "mentions_reference_answer": (
                    expected_answer.casefold() in quoted.casefold()
                    if (expected_answer and quoted) else None
                ),
            })
        # Only incorporate evidence that was available in prior/current views.
        for source_id, quotes in visible.items():
            catalog.setdefault(source_id, list(quotes))
        for parent, aliases in duplicates.items():
            parent_quote = catalog.get(parent)
            if parent_quote:
                for alias in aliases:
                    catalog.setdefault(alias, list(parent_quote))

    last = commits[-1] if commits else {}
    last_view = sources(last.get("summary") or "")
    last_summary = last.get("summary") or ""
    last_validation = last.get("validation") or {}
    latest_omitted = [row for row in rows if row["commit"] == len(commits)]
    return {
        "commits": len(commits),
        "event_counts": dict(Counter(event.get("event") for event in events)),
        "final_required_records": last_validation.get("required_tool_quotes"),
        "final_view_quotes": sum(len(v) for v in last_view.values()),
        "final_omitted_count": len(latest_omitted),
        "final_omissions": latest_omitted,
        "all_omissions": rows,
        "final_omissions_unresolved": sum(
            row["status"] == "unresolved" for row in latest_omitted
        ),
        "final_summary_mentions_reference": (
            expected_answer.casefold() in last_summary.casefold()
            if expected_answer else None
        ),
        "note": (
            "Recovered excerpts were already displayed in an earlier committed "
            "summary. Unresolved excerpts cannot be judged from event logs alone. "
            "A match to the reference answer is a lexical signal, not a "
            "correctness or sufficiency verdict."
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("--reference", default=None,
                        help="Optional known reference for lexical risk screening")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)
    paths = sorted(args.trace_root.rglob("compaction_events.jsonl"))
    if not paths:
        parser.error("No compaction_events.jsonl found under trace root")

    reports = []
    for path in paths:
        events = [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report = audit(events, args.reference)
        report["path"] = str(path)
        reports.append(report)
        print(f"\nTRACE: {path}")
        print(f"Commits: {report['commits']} | Events: {report['event_counts']}")
        print(
            "Final required / visible / omitted / unresolved:",
            report["final_required_records"],
            report["final_view_quotes"],
            report["final_omitted_count"],
            report["final_omissions_unresolved"],
        )
        print("Reference in final summary:", report["final_summary_mentions_reference"])
        for row in report["final_omissions"]:
            print(
                f"  {row['source_id']} | {row['status']} | "
                f"time={row['has_time']} keyvalue={row['has_key_value']} "
                f"reference={row['mentions_reference_answer']}"
            )
            print("    Quote:", row["quote"] or "<NOT RECOVERABLE FROM EVENTS>")
        if report["final_omissions_unresolved"]:
            print("WARNING: Unresolved omissions require original trace/ledger review.")
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(reports, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
