"""Paired, read-only validator replay over saved GAIA tool-result snapshots.

Uses the *same* source-derived ledger and empty SLM JSON for both policies.
This isolates evidence-selection behavior. It DOES NOT regenerate SLM outputs,
replay historical SLM completions, or measure end-to-end answer accuracy.

Run from agent/apps/miroflow-agent:
  python compare_method_b_guards.py --root /absolute/path/to/private/gaia_accuracy \
      --budget 2500 --output /tmp/method_b_guard_pair.json

Requires the original Method B ref locally, e.g.
  git fetch origin fix/method-b-slm-json-diagnostics
"""
import argparse
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

SOURCE_PATH = "agent/apps/miroflow-agent/src/core/evidence_guard.py"
EMPTY_RESPONSE = json.dumps({
    "tool_observations": [], "unverified_claims": [], "remaining_work": [],
})
QUOTE_RE = re.compile(r"^- (?:Original tool-result |Tool-result message )([^:]+): (.*)$")
TERM_RE = re.compile(r"[a-z]{3,}|\d{4}")
MARKER = "[SLM COMPACTED CONTEXT]"


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def legacy_guard(root, ref):
    text = subprocess.run(
        ["git", "-C", str(root), "show", f"{ref}:{SOURCE_PATH}"],
        check=True, capture_output=True, text=True,
    ).stdout
    with tempfile.TemporaryDirectory(prefix="method_b_guard_") as directory:
        location = Path(directory) / "legacy_guard.py"
        location.write_text(text, encoding="utf-8")
        return load_module(location, "method_b_legacy_replay")


def original_results(snapshot):
    first_user = True
    seen = {}
    for idx, msg in enumerate(snapshot):
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        content = msg.get("content", "")
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        if role == "user":
            if first_user:
                first_user = False
                continue
            if MARKER in content:
                continue
            seen[idx] = content
        elif role == "tool":
            seen[idx] = content
    return seen


def snapshots(directory):
    indexed = []
    for path in directory.glob("*_turn_*_after_tools.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        history = data.get("active_message_history")
        if isinstance(history, list):
            indexed.append((int(data.get("turn", 0)), path.name, history))
    return sorted(indexed)


def terms(value):
    return set(TERM_RE.findall(value.lower()))


def replay_run(directory, old, new, budget, max_evidence_units):
    from src.core.structured_evidence import select, to_ledger

    event_file = directory / "compaction_events.jsonl"
    events = [
        json.loads(line)
        for line in event_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    committed = {int(event["turn"]) for event in events
                 if event.get("event") == "slm_committed"}
    snapshot_rows = snapshots(directory)
    ledger = []
    unique = set()
    rows = []

    for turn, filename, snapshot in snapshot_rows:
        if turn not in committed:
            continue
        # Only *original source text* can enter this ledger. A previous
        # generated summary never counts as a fresh source observation.
        checked = list(ledger)
        selected, selection_info = select(
            snapshot, budget_chars=450, max_units=max_evidence_units
        )
        import hashlib
        fingerprint = hashlib.sha256(
            json.dumps(snapshot, sort_keys=True, ensure_ascii=False,
                       default=str).encode("utf-8")
        ).hexdigest()[:12]
        checked += to_ledger(snapshot, selected, version="b" + fingerprint)

        outcomes = {}
        for name, validator in (("legacy", old), ("revised", new)):
            try:
                summary, audit = validator.validate_and_render(
                    EMPTY_RESPONSE, snapshot,
                    max_summary_chars=budget,
                    trusted_prior_evidence=checked,
                    collapse_identical_evidence=True,
                    task_aware_bounded_view=True,
                )
                seen = set()
                for line in summary.splitlines():
                    match = QUOTE_RE.match(line)
                    if match:
                        seen.add((match.group(1), match.group(2)))
                source_quotes = {(x["source_id"], x["quote"]) for x in checked}
                task = next(
                    (x.get("content", "") for x in snapshot
                     if x.get("role") == "user"
                     and isinstance(x.get("content"), str)
                     and MARKER not in x["content"]), ""
                )
                task_terms = terms(task)
                relevant = {
                    (source_id, quote) for source_id, quote in source_quotes
                    if len(task_terms & terms(quote)) >= 2
                }
                outcomes[name] = {
                    "status": "ok",
                    "visible_lines": len(seen),
                    "relevant_ledger_visible": len(relevant & seen),
                    "relevant_ledger_available": len(relevant),
                    "prior_ledger_visible": len({
                        (x["source_id"], x["quote"]) for x in ledger
                    } & seen),
                    "prior_ledger_available": len({
                        (x["source_id"], x["quote"]) for x in ledger
                    }),
                    "required_lines": audit.get("task_view_required_quotes"),
                    "omitted_lines": audit.get("task_view_omitted_quotes"),
                    "summary_chars": len(summary),
                    "audit_policy": audit.get("task_view_policy"),
                }
            except ValueError as exc:
                outcomes[name] = {
                    "status": "rejected",
                    "reason": type(exc).__name__,
                    "message": str(exc)[:200],
                }

        rows.append({
            "turn": turn,
            "snapshot": filename,
            "prior_ledger_entries": len(ledger),
            "current_structured_records": len(checked) - len(ledger),
            "results_in_active_snapshot": len(original_results(snapshot)),
            "policies": outcomes,
        })
        # Simulate a committed ledger derived from the same originals on both
        # paths; do not infer evidence from validated summaries.
        for idx, quote, key in new.task_critical_tool_observations(snapshot):
            record = {
                "source_id": f"v{turn}/m{idx}", "quote": quote, "key": key
            }
            identity = (record["source_id"], record["quote"], record["key"])
            if identity not in unique:
                ledger.append(record)
                unique.add(identity)
        for record in to_ledger(snapshot, selected, version="b" + fingerprint):
            identity = (record["source_id"], record["quote"], record["key"])
            if identity not in unique:
                ledger.append(record)
                unique.add(identity)

    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path,
                        help="Directory containing GAIA experiment runs")
    parser.add_argument("--budget", type=int, default=2500)
    parser.add_argument("--units", type=int, default=4)
    parser.add_argument("--legacy-ref",
                        default="origin/fix/method-b-slm-json-diagnostics")
    parser.add_argument("--output", type=Path,
                        default=Path("/tmp/method_b_guard_pair.json"))
    args = parser.parse_args()
    if args.budget < 1 or args.units < 1:
        parser.error("budget and units must be positive")
    project = Path(__file__).resolve().parents[3]
    baseline = legacy_guard(project, args.legacy_ref)
    revised = load_module(
        Path(__file__).resolve().parent / "src/core/evidence_guard.py",
        "method_b_revised_replay",
    )

    root = args.root
    candidates = sorted(root.rglob("compaction_events.jsonl"))
    if not candidates:
        parser.error("No compaction event files under " + str(root))
    runs = {}
    for event_file in candidates:
        folder = event_file.parent
        label = str(folder.relative_to(root))
        if not any(part in label for part in
                   ("A_baseline", "D_combined", "E_feedback")):
            continue
        rows = replay_run(folder, baseline, revised, args.budget, args.units)
        runs[label] = rows
        counts = {name: Counter(
            r["policies"][name]["status"] for r in rows
        ) for name in ("legacy", "revised")}
        print(f"\n{label}: {len(rows)} paired snapshots")
        for name in ("legacy", "revised"):
            count = counts[name]
            retained = sum(
                r["policies"][name].get("relevant_ledger_visible", 0)
                for r in rows)
            print(f"  {name}: passed={count['ok']} rejected={count['rejected']}"
                  f" relevant-source-quote-appearances={retained}")
        for row in rows:
            a = row["policies"]["legacy"]
            b = row["policies"]["revised"]
            print(f"  turn {row['turn']:>2}: "
                  f"legacy={a.get('relevant_ledger_visible', '-')}/"
                  f"{a.get('relevant_ledger_available', '-')} "
                  f"[{a['status']}], "
                  f"revised={b.get('relevant_ledger_visible', '-')}/"
                  f"{b.get('relevant_ledger_available', '-')} "
                  f"[{b['status']}]")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps({
            "note": "Controlled empty-SLM validator replay, not a model replay.",
            "budget_chars": args.budget,
            "runs": runs,
        }, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("\nDetails:", args.output)
    if not runs:
        print("No A/D/E runs matched. Check --root.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
