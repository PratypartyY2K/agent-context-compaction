#!/usr/bin/env python3
"""CSE 597: controlled 0..4 compaction pilot using the PRODUCTION SLM compactor.

Run in the existing agent/apps/miroflow-agent directory with both model servers
available. This is a NEW pilot, not the frozen November 26 GAIA evaluation.

Usage:
  python run_repeated_compaction_pilot.py --preflight
  python run_repeated_compaction_pilot.py --dry-run
  python run_repeated_compaction_pilot.py --cases shipment --counts 0 1 --modes sync
  python run_repeated_compaction_pilot.py

No agent framework, GAIA, or MCP tools are launched. Synthetic observations are
replayed as MiroFlow-style messages. Actual SLM summarization and production
sync/async compaction/merge functions are used, then the main inference server
answers from a frozen copy of the resulting context.
"""

import argparse
import asyncio
import copy
import datetime as dt
import hashlib
import importlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


SCHEMA_VERSION = "cse597-repeated-pilot-v1"
SCHEDULES = {
    0: (),
    1: (4,),
    2: (1, 4),
    3: (1, 2, 4),
    4: (1, 2, 3, 4),
}


def archive_appendix(tag, lines=36):
    """Long, explicitly irrelevant tool text to create realistic compaction pressure."""
    variants = [
        "Archive note: the index is organized by folder, document type, and review queue; this note has no record-specific finding.",
        "Routine operations note: catalogues are scanned, stamped, and shelved according to the office's internal retention procedure.",
        "Reader notice: the following administrative metadata is background context and does not revise any verified record field.",
        "Workflow note: records may contain historical revisions; only an explicit amendment changes an earlier reported field.",
    ]
    return f"[TOOL APPENDIX {tag}: UNRELATED ADMINISTRATIVE MATERIAL]\n" + "\n".join(
        variants[i % len(variants)] for i in range(lines)
    )


def messages_for_case(case):
    if case == "shipment":
        label = "Shipment certification review"
        task = (
            "Audit the shipment record using the tool observations, including later amendments. "
            "At the end, report tracking token, lead auditor, CURRENT approved units, "
            "credits equal to current units times recorded rate, and final receipt. "
            "Treat explicitly superseded values as obsolete."
        )
        facts = {
            "tracking_token": "TRK-7319",
            "lead_auditor": "AUD-RHEA-26",
            "approved_units": 37,
            "total_credits": 148,
            "final_receipt": "RCPT-8804",
        }
        observations = [
            "Intake ledger: TrackingToken=TRK-7319; LeadAuditor=AUD-RHEA-26; ApprovedUnits=42; intake data verified on receipt.",
            "Routing tool: cargo traveled through the normal inspection queue. The intake identifiers remain unchanged.",
            "Amendment tool: ApprovedUnits=37 is the CURRENT approved quantity, replacing the old value 42; do not use 42 in calculations.",
            "Tariff tool: CreditRate=4 credits per approved unit. Total credits are ApprovedUnits multiplied by CreditRate.",
            "Final receipt tool: FinalReceipt=RCPT-8804. This document does not modify the approved quantity or rate.",
        ]
        fields = ["tracking_token", "lead_auditor", "approved_units", "total_credits", "final_receipt"]
        early_fields = ["tracking_token", "lead_auditor"]
    elif case == "laboratory":
        label = "Laboratory instrument recheck"
        task = (
            "Audit the instrument results across chronological tool observations. "
            "At the end, report instrument reference, owner code, CURRENT approved score, "
            "weighted score equal to current score times coefficient, and closeout marker. "
            "Explicit corrections supersede the initial reading."
        )
        facts = {
            "instrument_reference": "INST-6402",
            "owner_code": "OWN-17",
            "approved_score": 15,
            "weighted_score": 45,
            "closeout_marker": "CLOSE-5126",
        }
        observations = [
            "Intake tool: InstrumentReference=INST-6402; OwnerCode=OWN-17; ApprovedScore=12; original inspection received.",
            "Calibration log: instrument was placed into the standard reconciliation queue; identifying fields stay the same.",
            "Correction tool: ApprovedScore=15 is the CURRENT approved score and supersedes the initial score 12.",
            "Evaluation tool: Coefficient=3 for the weighted score; compute ApprovedScore multiplied by Coefficient.",
            "Closeout tool: CloseoutMarker=CLOSE-5126. The final log provides no further score changes.",
        ]
        fields = ["instrument_reference", "owner_code", "approved_score", "weighted_score", "closeout_marker"]
        early_fields = ["instrument_reference", "owner_code"]
    else:
        raise ValueError(f"Unknown case: {case}")

    blocks = []
    for index, observation in enumerate(observations):
        turns = []
        if index == 0:
            turns.append({"role": "user", "content": f"{label}. {task}"})
        turns.extend([
            {"role": "assistant", "content": f"Calling evidence reader for chronological block B{index}."},
            {"role": "user", "content": f"[TOOL RESULT B{index}] {observation}"},
        ])
        if index < 4:
            turns.append({"role": "user", "content": archive_appendix(index)})
        blocks.append(turns)

    question = (
        "Using ONLY the prior tool observations, return the final audited fields "
        "as a single JSON object. Use these exact keys and types: "
        + ", ".join(
            f"{field} (integer)" if isinstance(facts[field], int) else f"{field} (string)"
            for field in fields
        )
        + ". Do not output an explanation, markdown fences, or extra keys. "
        "Use amended current values for calculations."
    )
    return {
        "case": case,
        "label": label,
        "blocks": blocks,
        "question": question,
        "truth": facts,
        "fields": fields,
        "early_fields": early_fields,
        "late_field": fields[-1],
    }


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)


def sha256(obj):
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def dump_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def append_jsonl(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(canonical_json(obj) + "\n")
        f.flush()


def api_json(method, url, data=None, timeout=180):
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    body = json.dumps(data).encode("utf-8") if data is not None else None
    request = urllib.request.Request(url, data=body, headers=headers, method=method)
    started = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
    except urllib.error.HTTPError as exc:
        payload = exc.read(2000).decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} from {url}: {payload}") from exc
    except (urllib.error.URLError, TimeoutError) as exc:
        raise RuntimeError(f"Could not reach {url}: {exc}") from exc
    return payload, round((time.perf_counter() - started) * 1000, 2)


def model_ids(url):
    result, _ = api_json("GET", url.rstrip("/") + "/models", timeout=15)
    return [m.get("id") for m in result.get("data", []) if isinstance(m, dict)]


def preflight(args):
    for name, url, expected in [
        ("main", args.main_url, args.main_model),
        ("SLM", args.slm_url, args.slm_model),
    ]:
        ids = model_ids(url)
        print(f"{name} endpoint: {url} | model IDs: {ids}", flush=True)
        if expected not in ids:
            raise RuntimeError(f"{name} expected model ID {expected!r} not found")


def json_object_from_text(text, required):
    """Accept plain JSON or JSON following optional model reasoning prose."""
    decoder = json.JSONDecoder()
    matching = []
    for match in re.finditer(r"\{", text):
        try:
            parsed, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and all(field in parsed for field in required):
            matching.append(parsed)
    return matching[-1] if matching else None


def grade_answer(answer, truth):
    if answer is None:
        return {key: False for key in truth}
    correct = {}
    for key, expected in truth.items():
        actual = answer.get(key)
        if isinstance(expected, int):
            correct[key] = (
                (isinstance(actual, int) and not isinstance(actual, bool) and actual == expected)
                or (isinstance(actual, str) and actual.strip() == str(expected))
            )
        else:
            correct[key] = isinstance(actual, str) and actual.strip() == expected
    return correct


def evidence_inventory(history, case):
    content = "\n".join(str(m.get("content", "")) for m in history)
    truth = case["truth"]
    return {
        "early_exact_fact_visible": {key: str(truth[key]) in content for key in case["early_fields"]},
        "current_value_visible": str(truth[case["fields"][2]]) in content,
        "late_fact_visible": str(truth[case["late_field"]]) in content,
        "summary_marker_count": content.count("[SLM COMPACTED CONTEXT]"),
    }


class IdentityLLMClient:
    """Only supplies the effective-history interface needed by ContextRecorder."""
    keep_tool_result = -1

    def _remove_tool_result_from_messages(self, messages, keep):
        return messages


def load_production_compactor():
    try:
        module = importlib.import_module("src.core.context_compactor")
    except Exception as exc:
        raise RuntimeError(
            "Cannot import production src.core.context_compactor. Run this script "
            "from agent/apps/miroflow-agent with that folder as the working directory."
        ) from exc
    return module.ContextRecorder, module.AsyncSLMCompactor


def eval_main_model(args, case, history):
    prompt = [
        {"role": "system", "content": "You extract audited facts from tool observations. Respond with ONE valid JSON object, no commentary."},
        *copy.deepcopy(history),
        {"role": "user", "content": case["question"]},
    ]
    request = {
        "model": args.main_model,
        "messages": prompt,
        "max_tokens": args.main_max_tokens,
        "temperature": 0,
        "stream": False,
    }
    response, latency_ms = api_json("POST", args.main_url.rstrip("/") + "/chat/completions", request, timeout=args.timeout)
    choice = response["choices"][0]
    raw = choice["message"].get("content") or ""
    parsed = json_object_from_text(raw, case["fields"])
    field_scores = grade_answer(parsed, case["truth"])
    return {
        "raw_response": raw,
        "parsed_answer": parsed,
        "field_scores": field_scores,
        "correct_fields": sum(field_scores.values()),
        "total_fields": len(field_scores),
        "task_correct": all(field_scores.values()),
        "early_fact_recall": {key: field_scores[key] for key in case["early_fields"]},
        "late_fact_recall": field_scores[case["late_field"]],
        "latency_ms": latency_ms,
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage"),
    }


async def evaluate_condition(args, case, mode, count, root, ContextRecorder, AsyncSLMCompactor):
    selected = SCHEDULES[count]
    cond = f"{case['case']}__{mode}__k{count}"
    directory = root / "conditions" / cond
    directory.mkdir(parents=True, exist_ok=False)
    recorder = ContextRecorder(cond, IdentityLLMClient(), "You are a tool-using auditor.")
    compactor = AsyncSLMCompactor(recorder) if count else None
    if compactor:
        # Explicitly schedule checkpoints; retain the genuine production commit guards.
        compactor.threshold = args.trigger_tokens
        compactor.min_saving = args.min_saving
        compactor.hard_limit = args.hard_limit
        compactor.output_reserve = args.output_reserve
        compactor.summary_max = args.summary_max_tokens
        compactor.timeout = args.timeout

    row = {
        "schema_version": SCHEMA_VERSION,
        "case": case["case"], "mode": mode, "requested_compactions": count,
        "checkpoint_schedule": selected,
        "successful_commits": 0, "protocol_valid": False,
        "summary_max_tokens": args.summary_max_tokens,
        "min_saving": args.min_saving, "trigger_tokens": args.trigger_tokens,
        "hard_limit": args.hard_limit, "output_reserve": args.output_reserve,
        "time_start_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "commit_details": [],
    }
    t0 = time.perf_counter()
    history = []
    pending_checkpoint = None
    version = 0
    failure = None
    try:
        for index, block in enumerate(case["blocks"]):
            history.extend(copy.deepcopy(block))
            version += 1
            block_number = index
            dump_json(directory / f"context_after_B{block_number}_before_commit.json", history)
            if pending_checkpoint is not None:
                before = copy.deepcopy(history)
                history, event = await compactor.commit_after_extra_turn(
                    history, turn=index + 1, version=version
                )
                if event is None:
                    raise RuntimeError(f"Async compaction launched at C{pending_checkpoint} did not commit")
                if row["successful_commits"] > 0 and "[SLM COMPACTED CONTEXT]" not in                         "\n".join(str(m.get("content", "")) for m in before):
                    raise RuntimeError("Later async compaction did not consume an earlier committed summary")
                row["successful_commits"] += 1
                version += 1
                detail = {
                    "checkpoint": pending_checkpoint,
                    "mode": mode,
                    "before_sha256": sha256(before),
                    "after_sha256": sha256(history),
                    "before_messages": len(before), "after_messages": len(history),
                    "after_estimated_tokens": compactor.count(history),
                    "inventory": evidence_inventory(history, case),
                    "slm_latency_ms": event.get("slm_latency_ms"),
                    "blocking_ms": event.get("merge_wait_ms"),
                    "slm_usage": event.get("slm_usage"),
                    "validation": event.get("validation"),
                    "actual_delta_messages": event.get("delta_messages"),
                }
                row["commit_details"].append(detail)
                dump_json(directory / f"post_commit_C{pending_checkpoint}.json", history)
                pending_checkpoint = None

            checkpoint = index + 1
            if checkpoint in selected:
                assert compactor is not None
                if mode == "sync":
                    before = copy.deepcopy(history)
                    history, event = await compactor.compact_sync(history, turn=checkpoint, version=version)
                    if event is None:
                        raise RuntimeError(f"Sync compaction at C{checkpoint} did not commit")
                    if row["successful_commits"] > 0 and "[SLM COMPACTED CONTEXT]" not in                             "\n".join(str(m.get("content", "")) for m in before):
                        raise RuntimeError("Later sync compaction did not consume an earlier committed summary")
                    row["successful_commits"] += 1
                    version += 1
                    detail = {
                        "checkpoint": checkpoint,
                        "mode": mode,
                        "before_sha256": sha256(before),
                        "after_sha256": sha256(history),
                        "before_messages": len(before), "after_messages": len(history),
                        "after_estimated_tokens": compactor.count(history),
                        "inventory": evidence_inventory(history, case),
                        "slm_latency_ms": event.get("slm_latency_ms"),
                        "blocking_ms": event.get("merge_wait_ms"),
                        "slm_usage": event.get("slm_usage"),
                        "validation": event.get("validation"),
                        "actual_delta_messages": event.get("delta_messages"),
                    }
                    row["commit_details"].append(detail)
                    dump_json(directory / f"post_commit_C{checkpoint}.json", history)
                else:
                    if compactor.pending is not None:
                        raise RuntimeError(f"Pending async task before launch at C{checkpoint}")
                    launched = compactor.launch(history, turn=checkpoint, version=version)
                    if not launched:
                        raise RuntimeError(f"Async compaction at C{checkpoint} was not launched")
                    pending_checkpoint = checkpoint

        if pending_checkpoint is not None:
            raise RuntimeError(f"Async C{pending_checkpoint} never reached its merge checkpoint")
        if row["successful_commits"] != count:
            raise RuntimeError(f"Expected {count} committed compactions, got {row['successful_commits']}")

        row["protocol_valid"] = True
        row["final_active_estimated_tokens"] = sum(
            recorder.tokens(msg.get("content", "")) for msg in recorder.effective(history)
        )
        row["final_inventory"] = evidence_inventory(history, case)
        row["final_context_sha256"] = sha256(history)
        dump_json(directory / "final_active_context.json", history)
        print(f"  committed={row['successful_commits']} tokens≈{row['final_active_estimated_tokens']}", end="", flush=True)
        if not args.no_main_eval:
            try:
                row["main_evaluation"] = await asyncio.to_thread(eval_main_model, args, case, history)
                print(f" correct={row['main_evaluation']['correct_fields']}/{len(case['fields'])}", end="", flush=True)
            except Exception as exc:
                row["main_evaluation_error"] = f"{type(exc).__name__}: {exc}"
                print(f" main-eval ERROR={row['main_evaluation_error']}", end="", flush=True)
        print("", flush=True)
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        row["failure"] = failure
        row["protocol_valid"] = False
        dump_json(directory / "context_on_failure.json", history)
        print(f"  FAILED: {failure}", flush=True)
    finally:
        if compactor is not None:
            await compactor.shutdown()
        row["total_wall_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        row["time_end_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        dump_json(directory / "result.json", row)
        append_jsonl(root / "pilot_results.jsonl", row)
    return row


def overview(rows):
    print("\nPilot summary (invalid conditions excluded from accuracy):")
    print("case          mode   k  commits valid early-visible main-fields task")
    for r in rows:
        inv = r.get("final_inventory", {}).get("early_exact_fact_visible", {})
        early = f"{sum(inv.values())}/{len(inv)}" if inv else "-"
        e = r.get("main_evaluation")
        fields = f"{e['correct_fields']}/{e['total_fields']}" if e else "-"
        task = str(e["task_correct"]) if e else "-"
        print(f"{r['case']:<13} {r['mode']:<6} {r['requested_compactions']}  {r['successful_commits']:<7} "
              f"{str(r['protocol_valid']):<5} {early:<13} {fields:<11} {task}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", nargs="+", choices=["shipment", "laboratory"], default=["shipment", "laboratory"])
    parser.add_argument("--counts", nargs="+", type=int, choices=range(5), default=[0, 1, 2, 3, 4])
    parser.add_argument("--modes", nargs="+", choices=["sync", "async"], default=["sync", "async"])
    parser.add_argument("--main-url", default="http://127.0.0.1:61002/v1")
    parser.add_argument("--slm-url", default="http://127.0.0.1:61003/v1")
    parser.add_argument("--main-model", default="mirothinker-8b")
    parser.add_argument("--slm-model", default="local-slm-1.5b")
    parser.add_argument("--trigger-tokens", type=int, default=1,
                        help="Controlled checkpoint eligibility, not the historical natural threshold")
    parser.add_argument("--summary-max-tokens", type=int, default=768)
    parser.add_argument("--min-saving", type=int, default=100)
    parser.add_argument("--hard-limit", type=int, default=7800)
    parser.add_argument("--output-reserve", type=int, default=2048)
    parser.add_argument("--main-max-tokens", type=int, default=1024)
    parser.add_argument("--timeout", type=float, default=240)
    parser.add_argument("--no-main-eval", action="store_true", help="SLM-only compaction eligibility check")
    parser.add_argument("--preflight", action="store_true", help="Check endpoints and model IDs, then exit")
    parser.add_argument("--dry-run", action="store_true", help="Show fixed schedule and history checksums without calling models")
    parser.add_argument("--output", type=Path, default=None,
                        help="NEW output directory; must not already exist")
    args = parser.parse_args()

    if len(set(args.counts)) != len(args.counts):
        parser.error("Compaction counts must be unique")
    if any(x <= 0 for x in [args.summary_max_tokens, args.main_max_tokens, args.timeout, args.hard_limit, args.output_reserve]):
        parser.error("Token budgets and timeout must be positive")
    if args.summary_max_tokens > 1024:
        parser.error("Existing SLM server caps max_tokens at 1024")
    if args.trigger_tokens < 0:
        parser.error("Trigger threshold cannot be negative")

    cases = [messages_for_case(name) for name in args.cases]
    conditions = [(case, "off", 0) for case in cases] if 0 in args.counts else []
    conditions.extend((case, mode, count) for case in cases for count in args.counts if count > 0 for mode in args.modes)

    if args.dry_run:
        print(f"{SCHEMA_VERSION} | conditions={len(conditions)}")
        for case in cases:
            print(f"  {case['case']}: block sizes={[len(canonical_json(b)) for b in case['blocks']]} "
                  f"history_sha256={sha256(case['blocks'])}")
        for case, mode, count in conditions:
            print(f"  {case['case']:<12} {mode:<5} k={count} checkpoints={SCHEDULES[count]}")
        return 0

    preflight(args)
    if args.preflight:
        return 0

    root = args.output or Path("pilot_results") / dt.datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if root.exists():
        parser.error(f"Refusing to overwrite existing output directory: {root}")
    root.mkdir(parents=True)
    os.environ["MIRO_CONTEXT_TRACE_DIR"] = str(root.resolve() / "context_traces")
    os.environ["MIRO_ASYNC_SLM_BASE_URL"] = args.slm_url
    os.environ["MIRO_ASYNC_SLM_MODEL"] = args.slm_model
    os.environ["MIRO_ASYNC_SLM_API_KEY"] = "local"
    os.environ["MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS"] = str(args.summary_max_tokens)
    os.environ["MIRO_ASYNC_SLM_TIMEOUT_SECONDS"] = str(args.timeout)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "purpose": "EXCLUDED DIAGNOSTIC PILOT; NOT November 26 frozen GAIA results",
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_location": str(Path.cwd()),
        "production_compactor_path": str(Path("src/core/context_compactor.py").resolve()),
        "production_compactor_sha256": hashlib.sha256(Path("src/core/context_compactor.py").read_bytes()).hexdigest(),
        "evidence_guard_sha256": hashlib.sha256(Path("src/core/evidence_guard.py").read_bytes()).hexdigest(),
        "models": {"main": args.main_model, "slm": args.slm_model},
        "model_urls": {"main": args.main_url, "slm": args.slm_url},
        "pilot_config": {key: value for key, value in vars(args).items() if key not in ("output",)},
        "histories": [
            {"case": c["case"], "label": c["label"], "blocks_sha256": sha256(c["blocks"]),
             "question_sha256": sha256(c["question"]), "expected_fields": c["fields"],
             "early_fields": c["early_fields"], "late_field": c["late_field"]}
            for c in cases
        ],
        "checkpoint_schedules": SCHEDULES,
        "conditions": [{"case": c["case"], "mode": m, "count": k} for c,m,k in conditions],
    }
    dump_json(root / "pilot_manifest.json", manifest)
    for case in cases:
        dump_json(root / "ground_truth" / f"{case['case']}.json", {"truth": case["truth"], "question": case["question"]})
        dump_json(root / "histories" / f"{case['case']}.json", case["blocks"])

    ContextRecorder, AsyncSLMCompactor = load_production_compactor()

    async def execute():
        rows = []
        for case, mode, count in conditions:
            print(f"[{len(rows)+1}/{len(conditions)}] {case['case']} {mode} k={count}: ", end="", flush=True)
            row = await evaluate_condition(args, case, mode, count, root, ContextRecorder, AsyncSLMCompactor)
            rows.append(row)
        return rows

    rows = asyncio.run(execute())
    overview(rows)
    print("Results:", root.resolve())
    return 0 if all(r["protocol_valid"] and (args.no_main_eval or "main_evaluation" in r) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
