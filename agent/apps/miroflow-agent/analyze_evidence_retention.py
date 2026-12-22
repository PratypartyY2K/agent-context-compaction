"""Read-only audit of saved Method B compaction histories and commits.

No SLM calls, no network, and no modifications to existing traces.
Reports SOURCE-EXCERPT SURVIVAL, not factual truth or answer accuracy.

Usage:
  python analyze_evidence_retention.py /path/to/experiment/root [--verbose]
"""
import argparse
import collections
import json
import re
from pathlib import Path

LABEL = re.compile(r"^- (?:Original tool-result |Tool-result message )([^:]+): (.*)$")
MARKER = "[SLM COMPACTED CONTEXT]"


def _messages(data):
    if isinstance(data, dict):
        val = data.get("active_message_history")
        if isinstance(val, list):
            return val
    return []


def _text(value):
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, default=str)


def _original_tool_texts(snapshot):
    """Replicate evidence_guard.tool_results exclusion of task and summaries."""
    first_user = True
    out = []
    for msg in snapshot:
        if not isinstance(msg, dict):
            continue
        role, content = msg.get("role"), _text(msg.get("content", ""))
        if role == "user":
            if first_user:
                first_user = False
                continue
            if MARKER in content:
                continue
            out.append(content)
        elif role == "tool":
            out.append(content)
    return out


def _quotes(summary):
    # Collect source-labelled lines. Multiline excerpts cannot be independently
    # resolved by this line parser; they are reported as an audit limitation.
    found = []
    for line in summary.splitlines():
        match = LABEL.match(line)
        if match:
            source, excerpt = match.groups()
            if excerpt:
                found.append((source, excerpt))
    return found


def audit(folder, verbose=False):
    events_file = folder / "compaction_events.jsonl"
    if not events_file.is_file():
        return None
    events = []
    for line in events_file.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(json.loads(line))
    commits = [x for x in events if x.get("event") == "slm_committed"]
    traces = list(folder.glob("*_turn_*_after_tools.json"))
    # Every saved after_tools snapshot is a source-history observation, even
    # if a commit later condensed or removed its messages.
    source_texts = []
    source_seen = set()
    for trace in traces:
        snapshot = _messages(json.loads(trace.read_text(encoding="utf-8")))
        for item in _original_tool_texts(snapshot):
            if item not in source_seen:
                source_texts.append(item)
                source_seen.add(item)
    all_quotes = []
    first_quotes = set()
    unsupported = []
    turns = []
    for i, event in enumerate(commits):
        quotes = _quotes(event.get("summary", ""))
        unique = set(q for _, q in quotes)
        if i == 0:
            first_quotes = unique
        all_quotes.append(unique)
        for source, quote in quotes:
            if not any(quote in raw for raw in source_texts):
                unsupported.append((event.get("turn"), source, quote[:100]))
        turns.append({
            "turn": event.get("turn"),
            "quotes": len(quotes),
            "distinct": len(unique),
            "required": (event.get("validation") or {}).get("required_tool_quotes"),
            "view_omitted": (event.get("validation") or {}).get("task_view_omitted_quotes"),
            "first_surviving": len(first_quotes & unique),
        })
    last = all_quotes[-1] if all_quotes else set()
    return {
        "folder": str(folder),
        "events": collections.Counter(x.get("event", "unknown") for x in events),
        "traces": len(traces),
        "distinct_tool_results_in_histories": len(source_texts),
        "commits": len(commits),
        "first_commit_quotes": len(first_quotes),
        "first_commit_quotes_in_last": len(first_quotes & last),
        "unique_quotes_ever_seen": len(set().union(*all_quotes)) if all_quotes else 0,
        "last_commit_quotes": len(last),
        "unmatched_quote_lines": unsupported,
        "per_commit": turns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    root = args.root
    candidates = [root] if (root / "compaction_events.jsonl").is_file() else sorted(
        root.rglob("compaction_events.jsonl")
    )
    if not candidates:
        parser.error("No compaction_events.jsonl found")
    for path in candidates:
        folder = path if path.is_dir() else path.parent
        report = audit(folder, verbose=args.verbose)
        if report is None:
            continue
        print("\nRUN:", report["folder"])
        print("Events:", dict(report["events"]))
        print("Snapshots:", report["traces"],
              "distinct observed tool results:", report["distinct_tool_results_in_histories"])
        print("Committed summaries:", report["commits"])
        print("First-summary excerpts still present in last summary:",
              f'{report["first_commit_quotes_in_last"]}/{report["first_commit_quotes"]}')
        print("Unique excerpts across commits:", report["unique_quotes_ever_seen"],
              "last-summary excerpts:", report["last_commit_quotes"])
        print("Source-labelled quote lines with no matching saved original result:",
              len(report["unmatched_quote_lines"]))
        if args.verbose:
            for rec in report["per_commit"]:
                print("  ", rec)
            for mismatch in report["unmatched_quote_lines"][:12]:
                print("  UNMATCHED", mismatch)
    print("\nNOTE: This is a historical source-excerpt audit, NOT a replay of the patched SLM.")
    print("An unmatched excerpt can result from missing snapshots or multiline quotes;" 
          " inspect before calling it fabricated.")


if __name__ == "__main__":
    main()
