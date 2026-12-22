#!/usr/bin/env python3
"""Reconstruct one GAIA task run from MiroFlow LLM and MCP JSONL traces.

This is a read-only analysis tool. It doesn't send requests or print prompt content.
"""
import argparse
import difflib
import hashlib
import json
import re
from pathlib import Path
from datetime import datetime, timezone


def load_events(paths):
    rows = []
    for path in paths:
        with path.open(encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Malformed JSON at {path}:{lineno}: {exc}") from exc
                if isinstance(event, dict) and "timestamp" in event:
                    rows.append(event)
    return rows


def pair_events(events, start_type, terminal_types, id_key):
    grouped = {}
    for event in sorted(events, key=lambda e: float(e["timestamp"])):
        ident = event.get(id_key)
        if not ident:
            continue
        p = grouped.setdefault(ident, {})
        if event.get("event") == start_type:
            p["start"] = event
        elif event.get("event") in terminal_types:
            p["end"] = event
    return [p for p in grouped.values() if "start" in p]


def digest_message(msg):
    serialized = json.dumps(msg, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def diff_messages(old, new):
    a = [digest_message(m) for m in old]
    b = [digest_message(m) for m in new]
    matcher = difflib.SequenceMatcher(a=a, b=b, autojunk=False)
    added = removed = changed = 0
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op == "insert":
            added += j2 - j1
        elif op == "delete":
            removed += i2 - i1
        elif op == "replace":
            changed += min(i2 - i1, j2 - j1)
            removed += max(0, (i2 - i1) - (j2 - j1))
            added += max(0, (j2 - j1) - (i2 - i1))
    return {"added": added, "removed": removed, "changed": changed,
            "same": len(a) == len(b) and a == b}


def iso(ts):
    return datetime.fromtimestamp(float(ts), tz=timezone.utc).isoformat(timespec="milliseconds")


def task_identity(task_id):
    """Canonical GAIA attempt ID, stripping only an appended UUID session suffix.

    E.g. TASK_attempt-1_format-retry-0-UUID -> TASK_attempt-1_format-retry-0.
    This remains distinct from a different attempt or format retry.
    """
    if not task_id:
        return None
    if re.fullmatch(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", str(task_id), re.I):
        return str(task_id)
    return re.sub(
        r"-[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$",
        "",
        str(task_id),
        flags=re.IGNORECASE,
    )


def task_ids_match(llm_task_id, mcp_task_id):
    if not llm_task_id or not mcp_task_id:
        return False
    if llm_task_id == mcp_task_id or task_identity(llm_task_id) == task_identity(mcp_task_id):
        return True
    # Some logger instances use the underlying GAIA UUID only. Accept that
    # association only inside the selected LLM run's time window (caller filters).
    uuid_pattern = r"^([0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12})(?:_|$)"
    a = re.match(uuid_pattern, str(llm_task_id), re.I)
    b = re.match(uuid_pattern, str(mcp_task_id), re.I)
    if not a or not b or a.group(1).lower() != b.group(1).lower():
        return False
    # If both IDs specify an attempt, it must match.
    attempt_pattern = r"_attempt-\d+_format-retry-\d+"
    aa = re.search(attempt_pattern, str(llm_task_id))
    bb = re.search(attempt_pattern, str(mcp_task_id))
    return not (aa and bb and aa.group() != bb.group())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-dir", required=True)
    parser.add_argument("--task-id", help="GAIA task ID; defaults to latest task with an LLM request")
    parser.add_argument("--run", type=int, default=-1,
                        help="Task run index (0 based; default -1 = latest). Repeated first-context requests separate runs.")
    parser.add_argument("--output", help="Optional output JSON trajectory path")
    args = parser.parse_args()

    directory = Path(args.trace_dir)
    llm_path = directory / "llm_requests.jsonl"
    if not llm_path.exists():
        parser.error(f"Not found: {llm_path}")
    llms = pair_events(load_events([llm_path]), "llm_request_start",
                       {"llm_request_end", "llm_request_error"}, "request_id")
    llms.sort(key=lambda p: float(p["start"]["timestamp"]))
    if not llms:
        parser.error("No LLM request starts found")

    task_id = args.task_id or llms[-1]["start"].get("task_id")
    if not task_id:
        parser.error("Latest LLM event has no task_id; pass --task-id")
    task_llms = [p for p in llms if p["start"].get("task_id") == task_id]
    if not task_llms:
        parser.error(f"No LLM calls for task ID: {task_id}")

    # Distinguish repeated benchmark runs of the same GAIA question. On a fresh
    # run the first LLM request contains the system prompt + initial user task.
    runs = []
    for p in task_llms:
        start = p["start"]
        first_context = len(start.get("messages", [])) <= 2 and int(start.get("attempt", 1)) == 1
        if not runs or (first_context and runs[-1]):
            runs.append([])
        runs[-1].append(p)
    if not -len(runs) <= args.run < len(runs):
        parser.error(f"Run index {args.run} out of range; found {len(runs)} runs")
    selected = runs[args.run]
    run_begin = float(selected[0]["start"]["timestamp"])
    run_end = max(float((p.get("end") or p["start"])["timestamp"]) for p in selected)

    tools_files = sorted(directory.glob("tool_calls_*.jsonl"))
    tools = pair_events(load_events(tools_files), "tool_call_start",
                        {"tool_call_end", "tool_call_error"}, "tool_call_id")
    candidate_tools = [p for p in tools if
                       run_begin <= float(p["start"]["timestamp"]) <= run_end]
    tools = [p for p in candidate_tools if
             task_ids_match(task_id, p["start"].get("task_id"))]
    tools.sort(key=lambda p: float(p["start"]["timestamp"]))
    if not tools and candidate_tools:
        candidates = sorted({str(p["start"].get("task_id")) for p in candidate_tools})
        print("WARNING: Tool events exist within the run's time window but no task ID matches.")
        print("LLM task ID:", task_id)
        print("MCP candidate task IDs:", candidates)
        print("Not merging them automatically: simultaneous tasks could be present.")

    timeline = []
    previous_messages = []
    for p in selected:
        s, e = p["start"], p.get("end", {})
        messages = s.get("messages", [])
        timeline.append({
            "event": "llm_request", "timestamp": s["timestamp"],
            "utc": iso(s["timestamp"]), "task_id": task_id,
            "request_id": s["request_id"], "attempt": s.get("attempt"),
            "message_count": len(messages),
            "context_sha256": hashlib.sha256(json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str).encode()).hexdigest(),
            "context_delta": diff_messages(previous_messages, messages),
            "prompt_tokens": e.get("prompt_tokens"),
            "completion_tokens": e.get("completion_tokens"),
            "duration_ms": e.get("duration_ms"),
            "finish_reason": e.get("finish_reason"),
            "result": e.get("event", "unfinished"),
        })
        previous_messages = messages

    for p in tools:
        s, e = p["start"], p.get("end", {})
        st = float(s["timestamp"])
        et = float(e.get("timestamp", st))
        preceding = [x for x in selected if float((x.get("end") or x["start"])["timestamp"]) <= st]
        following = [x for x in selected if float(x["start"]["timestamp"]) >= et]
        # Temporal association; for parallel branches a propagated parent request ID is preferable.
        timeline.append({
            "event": "tool_execution", "timestamp": st, "utc": iso(st),
            "task_id": task_id, "mcp_logged_task_id": s.get("task_id"),
            "tool_call_id": s["tool_call_id"],
            "server_name": s.get("server_name"), "tool_name": s.get("tool_name"),
            "duration_ms": e.get("duration_ms"), "status": e.get("status", e.get("event", "unfinished")),
            "arguments_chars": len(json.dumps(s.get("arguments"), default=str, ensure_ascii=False)),
            "response_chars": len(json.dumps(e.get("response"), default=str, ensure_ascii=False)) if "response" in e else None,
            "preceding_llm_request_id": preceding[-1]["start"]["request_id"] if preceding else None,
            "next_llm_request_id": following[0]["start"]["request_id"] if following else None,
        })

    timeline.sort(key=lambda e: (float(e["timestamp"]), e["event"]))
    print(f"Task: {task_id} | run {args.run} of {len(runs)} | LLM requests: {len(selected)} | MCP calls: {len(tools)}")
    if tools and any(p["start"].get("task_id") != task_id for p in tools):
        print("Note: MCP task IDs were matched using their common GAIA task UUID and run timestamps.")
    for e in timeline:
        if e["event"] == "llm_request":
            d = e["context_delta"]
            print(f"{e['utc']}  LLM  {e['request_id'][:8]}  attempt={e['attempt']} "
                  f"messages={e['message_count']} +{d['added']}/-{d['removed']}/~{d['changed']} "
                  f"tokens={e['prompt_tokens']}/{e['completion_tokens']} "
                  f"ms={e['duration_ms']}  {e['finish_reason']}")
        else:
            print(f"{e['utc']}  MCP  {e['tool_name']} "
                  f"ms={e['duration_ms']} status={e['status']} "
                  f"next_llm={(e['next_llm_request_id'] or 'none')[:8]}")
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"task_id": task_id, "run_index": args.run,
                                   "timeline": timeline}, indent=2, ensure_ascii=False) + "\n")
        out.chmod(0o600)
        print("Saved:", out)
    print("Note: context deltas compare effective request messages. They do not prove tool responses were appended verbatim.")


if __name__ == "__main__":
    main()

