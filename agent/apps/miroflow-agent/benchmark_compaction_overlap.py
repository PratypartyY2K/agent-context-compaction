import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path

import httpx

from src.core.evidence_guard import build_prompt, validate_and_render


TRACE_ROOT = None
CASES = []


def load_case(prefix, turn):
    dirs = [
        p for p in TRACE_ROOT.iterdir()
        if p.is_dir() and p.name.startswith(prefix)
    ]
    if len(dirs) != 1:
        raise RuntimeError(
            f"Expected one trace directory for {prefix}; found {len(dirs)}"
        )

    directory = dirs[0]

    def load(phase):
        paths = list(directory.glob(
            f"*_turn_{turn:03d}_{phase}.json"
        ))
        if len(paths) != 1:
            raise RuntimeError(
                f"Expected one {phase} snapshot; found {len(paths)}"
            )
        return json.loads(paths[0].read_text())

    before = load("before")
    after_tools = load("after_tools")

    return {
        "task": prefix,
        "turn": turn,
        "slm_history": after_tools["active_message_history"],
        "main_messages": before["effective_llm_messages"],
    }


async def post_chat(client, url, body, key):
    start = time.perf_counter()

    response = await client.post(
        url.rstrip("/") + "/chat/completions",
        json=body,
        headers={"Authorization": f"Bearer {key}"},
    )
    response.raise_for_status()

    data = response.json()

    return {
        "elapsed_ms": (time.perf_counter() - start) * 1000,
        "response": data,
    }


async def run_trial(case, mode, repetition, client):
    slm_url = os.getenv(
        "MIRO_ASYNC_SLM_BASE_URL",
        "http://127.0.0.1:61003/v1",
    )
    main_url = os.getenv(
        "MIRO_MAIN_BASE_URL",
        "http://127.0.0.1:61002/v1",
    )

    slm_body = {
        "model": os.getenv(
            "MIRO_ASYNC_SLM_MODEL",
            "local-slm-1.5b",
        ),
        "messages": [
            {
                "role": "system",
                "content":
                    "You are a factual, JSON-only state-compaction component.",
            },
            {
                "role": "user",
                "content": build_prompt(case["slm_history"]),
            },
        ],
        "max_tokens": int(os.getenv(
            "MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS", "768"
        )),
        "temperature": 0,
        "stream": False,
    }

    main_body = {
        "model": "mirothinker-8b",
        "messages": case["main_messages"],
        "max_tokens": 192,
        "stream": False,
    }

    async def slm():
        result = await post_chat(
            client, slm_url, slm_body,
            os.getenv("MIRO_ASYNC_SLM_API_KEY", "local"),
        )
        response = result["response"]
        choice = response["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("SLM summary truncated")
        raw = choice["message"].get("content") or ""
        summary, validation = validate_and_render(
            raw, case["slm_history"]
        )
        return {
            "elapsed_ms": result["elapsed_ms"],
            "usage": response.get("usage", {}),
            "summary_chars": len(summary),
            "validation": validation,
        }

    async def main():
        result = await post_chat(
            client, main_url, main_body,
            os.getenv("MIRO_MAIN_API_KEY", "local"),
        )
        response = result["response"]
        return {
            "elapsed_ms": result["elapsed_ms"],
            "usage": response.get("usage", {}),
            "finish_reason": response["choices"][0].get("finish_reason"),
        }

    start = time.perf_counter()

    if mode == "sync":
        slm_result = await slm()
        main_result = await main()
        merge_wait_ms = 0.0
    else:
        slm_task = asyncio.create_task(slm())
        try:
            main_result = await main()
        except BaseException:
            slm_task.cancel()
            await asyncio.gather(slm_task, return_exceptions=True)
            raise

        merge_start = time.perf_counter()
        slm_result = await slm_task
        merge_wait_ms = (
            time.perf_counter() - merge_start
        ) * 1000

    total_ms = (time.perf_counter() - start) * 1000

    return {
        "task": case["task"],
        "turn": case["turn"],
        "mode": mode,
        "repetition": repetition,
        "total_ms": round(total_ms, 2),
        "slm_latency_ms": round(slm_result["elapsed_ms"], 2),
        "main_latency_ms": round(main_result["elapsed_ms"], 2),
        "merge_wait_ms": round(merge_wait_ms, 2),
        "slm_usage": slm_result["usage"],
        "main_usage": main_result["usage"],
        "summary_chars": slm_result["summary_chars"],
        "main_finish_reason": main_result["finish_reason"],
        "summary_valid": True,
    }


async def run(args):
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    cases = [load_case(*case) for case in CASES]

    # Identical frozen requests are reused across all repetitions.
    # Alternate mode order to reduce order-dependent effects.
    results = []
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(300.0)
    ) as client:
        with output.open("w") as f:
            for case in cases:
                for rep in range(1, args.reps + 1):
                    order = (
                        ["sync", "async"]
                        if rep % 2 else ["async", "sync"]
                    )
                    for mode in order:
                        print(
                            f"Running {case['task']} "
                            f"rep={rep} mode={mode}",
                            flush=True,
                        )
                        try:
                            result = await run_trial(
                                case, mode, rep, client
                            )
                            results.append(result)
                        except Exception as exc:
                            result = {
                                "task": case["task"],
                                "turn": case["turn"],
                                "mode": mode,
                                "repetition": rep,
                                "error": repr(exc),
                                "summary_valid": False,
                            }
                        f.write(json.dumps(result) + "\n")
                        f.flush()

                        if "error" in result:
                            print("  ERROR:", result["error"], flush=True)
                        else:
                            print(
                                f"  total={result['total_ms']:.0f}ms "
                                f"slm={result['slm_latency_ms']:.0f}ms "
                                f"main={result['main_latency_ms']:.0f}ms "
                                f"wait={result['merge_wait_ms']:.0f}ms",
                                flush=True,
                            )

    print("\nRESULT SUMMARY")
    for mode in ("sync", "async"):
        rows = [r for r in results if r["mode"] == mode]
        if not rows:
            print(mode, "no successful trials")
            continue

        print(
            mode,
            "trials=", len(rows),
            "mean_total_ms=", round(statistics.mean(
                r["total_ms"] for r in rows
            ), 2),
            "mean_slm_ms=", round(statistics.mean(
                r["slm_latency_ms"] for r in rows
            ), 2),
            "mean_main_ms=", round(statistics.mean(
                r["main_latency_ms"] for r in rows
            ), 2),
            "mean_wait_ms=", round(statistics.mean(
                r["merge_wait_ms"] for r in rows
            ), 2),
        )

    print("Saved results:", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace-root", required=True, type=Path)
    parser.add_argument("--cases-file", required=True, type=Path, help="Private JSON list of [task prefix, turn] pairs")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument(
        "--output",
        default="overlap_results.jsonl",
    )
    args = parser.parse_args()
    TRACE_ROOT = args.trace_root
    CASES = json.loads(args.cases_file.read_text())
    asyncio.run(run(args))
