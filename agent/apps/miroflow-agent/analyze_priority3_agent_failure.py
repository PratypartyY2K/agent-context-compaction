#!/usr/bin/env python3
"""Offline Priority 3 analysis: repeated retrieval, context compaction and answers.

Reads saved MiroFlow turn snapshots plus compaction events. No LLM calls.
Uses observed tool-call markup and search arguments; absence of a match is
reported as unknown rather than as absence of a tool call.
"""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

QUERY_PATTERN = re.compile(
    r'(?is)(?:google_search|sogou_search).{0,400}?(?:["\x27]q["\x27]|["\x27]Query["\x27])\s*:\s*["\x27]([^"\x27]{4,300})'
)
TIME_PATTERN = re.compile(r'\b\d{1,2}:\d{2}\s*(?:AM|PM)\b', re.I)
RETRIEVAL_PATTERN = re.compile(r'google_search|sogou_search|scrape_website|search_and_browse', re.I)


def parse_snapshot(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    return obj.get("active_message_history", []), obj


def history_queries(messages):
    found = []
    for i, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        content = message.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        for match in QUERY_PATTERN.finditer(content):
            found.append({"message": i, "query": " ".join(match.group(1).split())})
    return found


def audit_trace(trace_dir, reference=None):
    files = sorted(trace_dir.glob("*_turn_*.json"))
    by_turn = {}
    for path in files:
        try:
            history, obj = parse_snapshot(path)
        except (OSError, ValueError, TypeError) as exc:
            raise ValueError(f"Invalid trace file {path}: {exc}") from exc
        match = re.search(r"_turn_(\d+)_(before|after_tools|after_merge)\.json$", path.name)
        if not match:
            continue
        turn, phase = int(match.group(1)), match.group(2)
        by_turn.setdefault(turn, {})[phase] = (history, obj)

    rows = []
    max_history = []
    final_history = []
    for turn in sorted(by_turn):
        phases = by_turn[turn]
        phase = next((p for p in ("after_tools", "after_merge", "before") if p in phases), None)
        if phase is None:
            continue
        messages, snapshot = phases[phase]
        if len(messages) > len(max_history):
            max_history = messages
        final_history = messages
        queries = history_queries(messages)
        text_parts = []
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                text_parts.append(content)
        history_text = "\n".join(text_parts)
        rows.append({
            "turn": turn,
            "phase": phase,
            "history_messages": len(messages),
            "queries_in_current_history": len(queries),
            "unique_queries_in_current_history": len({q["query"] for q in queries}),
            "observed_time_values": sorted(set(TIME_PATTERN.findall(history_text))),
            "reference_in_current_history": (
                reference.casefold() in history_text.casefold() if reference else None
            ),
            "estimated_effective_tokens": snapshot.get("estimated_effective_tokens"),
            "context_version": snapshot.get("active_context_version"),
        })

    event_file = trace_dir / "compaction_events.jsonl"
    events = []
    if event_file.exists():
        events = [json.loads(line) for line in event_file.read_text(encoding="utf-8").splitlines()
                  if line.strip()]
    commits = [e for e in events if e.get("event") == "slm_committed"]
    all_queries = history_queries(max_history)
    # Rolled-back assistant calls may be absent from saved histories.
    # Count only duplicates observable in the longest saved history.
    counts = Counter(item["query"] for item in all_queries)
    repeated = [{"query": q, "count": n} for q, n in counts.most_common() if n > 1]

    return {
        "trace_directory": str(trace_dir),
        "snapshot_files": len(files),
        "turns_observed": len(rows),
        "compaction_events": dict(Counter(e.get("event") for e in events)),
        "compaction_commits": len(commits),
        "last_compaction_tokens": {
            "before": commits[-1].get("before_tokens"),
            "after": commits[-1].get("after_tokens"),
        } if commits else None,
        "turns": rows,
        "repeated_queries_visible_in_saved_history": repeated,
        "reference_in_longest_saved_history": (
            reference.casefold() in json.dumps(max_history, ensure_ascii=False).casefold()
            if reference else None
        ),
        "reference_in_last_saved_history": (
            reference.casefold() in json.dumps(final_history, ensure_ascii=False).casefold()
            if reference else None
        ),
        "limits": [
            "Rolled-back searches may not appear in snapshots.",
            "Snapshot text may contain search-result snippets rather than only agent conclusions.",
            "A reference-answer string match is not proof of correct retrieval or reasoning.",
            "Absence of the reference string is not proof that the information was unavailable.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace_root", type=Path)
    parser.add_argument("--reference", default=None)
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args(argv)
    folders = sorted({p.parent for p in args.trace_root.rglob("*_turn_*.json")})
    if not folders:
        parser.error("No saved per-turn JSON snapshots found")
    reports = []
    for folder in folders:
        report = audit_trace(folder, args.reference)
        reports.append(report)
        print(f"\nTRACE: {folder}")
        print("Snapshots / turns:", report["snapshot_files"], "/", report["turns_observed"])
        print("Compaction events:", report["compaction_events"])
        print("Reference in longest / final saved history:",
              report["reference_in_longest_saved_history"],
              report["reference_in_last_saved_history"])
        print("Repeated searches visible:", report["repeated_queries_visible_in_saved_history"][:10])
        for row in report["turns"]:
            print("Turn {turn:02} ({phase}): {history_messages} msgs, "
                  "{estimated_effective_tokens} estimated tokens, "
                  "reference={reference_in_current_history}, "
                  "times={observed_time_values}".format(**row))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(reports, indent=2, ensure_ascii=False) + "\n",
                                 encoding="utf-8")


if __name__ == "__main__":
    main()
