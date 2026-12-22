"""A/B benchmark for the main-model server's cross-request KV prefix cache.

Builds one synthetic multi-turn conversation outside measurement,
then replays exactly the same prompts in both cache modes, against a
single running server (inference/miro_server.py). No agent, SLM, or tools.

Checks:
  * replies match between A and B (library integration is correct)
  * cached_tokens per turn (how much of each prompt was reused; stops at
    earlier assistant replies if the chat template re-renders them)
  * per-request latency with and without the cache

Run once per --max-tokens value; max_tokens=1 isolates prompt processing.
Standard library only.
"""

import argparse
import json
import random
import string
import time
import urllib.request


def post(url, body, timeout):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        obj = json.loads(resp.read())
    return obj, (time.perf_counter() - t0) * 1000


def records(rng, approx_tokens, label):
    """Deterministic tool-output-like text, roughly approx_tokens long."""
    lines, chars = [], 0
    while chars < approx_tokens * 4:
        rid = "".join(rng.choices(string.ascii_uppercase, k=3)) + f"-{rng.randint(1000, 9999)}"
        line = (f"{label} record {len(lines) + 1}: id={rid}, value={rng.randint(1, 500)}, "
                f"status={rng.choice(['approved', 'pending', 'rejected', 'amended'])}, "
                f"region={rng.choice(['north', 'south', 'east', 'west'])}, "
                f"updated=2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}")
        lines.append(line)
        chars += len(line) + 1
    return "\n".join(lines)


def request(args, messages, cache_on):
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "do_sample": False,
        "enable_thinking": args.thinking == "on",
        "stream": False,
        "prefix_cache": cache_on,
    }
    obj, ms = post(args.url.rstrip("/") + "/chat/completions", body, args.timeout)
    usage = obj.get("usage", {})
    return {
        "finish_reason": obj["choices"][0]["finish_reason"],
        "reply": obj["choices"][0]["message"]["content"],
        "ms": round(ms, 1),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:61002/v1")
    p.add_argument("--model", default="mirothinker-8b")
    p.add_argument("--max-tokens", type=int, default=1,
                   help="1 = prompt processing only; e.g. 512 = end-to-end turns")
    p.add_argument("--order", choices=["off-first", "on-first"], default="off-first")
    p.add_argument("--thinking", choices=["on", "off"], default="on")
    p.add_argument("--turns", type=int, default=5)
    p.add_argument("--first-tokens", type=int, default=2500, help="approx size of first user message")
    p.add_argument("--tool-tokens", type=int, default=400, help="approx size of each later tool result")
    p.add_argument("--seed", type=int, default=597)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--out", help="optional JSON file for the per-turn results")
    args = p.parse_args()

    rng = random.Random(args.seed)
    # Unique per invocation so pass B never starts from a cache left by an
    # earlier run of this script.
    session = f"{time.time_ns()}"
    system = (f"Session {session}. You are an analyst reviewing tool output. "
              "Answer briefly and factually.")
    first = ("Task: review the following inventory records and identify anything unusual.\n\n"
             + records(rng, args.first_tokens, "Inventory")
             + "\n\nStart with a short assessment.")
    tool_results = [
        f"Tool result #{t + 1}:\n" + records(rng, args.tool_tokens, f"Update{t + 1}")
        + "\n\nContinue the analysis briefly."
        for t in range(args.turns - 1)
    ]

    print(f"max_tokens={args.max_tokens} turns={args.turns} session={session}", flush=True)
    # Warm-up (CUDA kernels, allocator); not measured.
    request(args, [{"role": "system", "content": "warm-up"},
                   {"role": "user", "content": "Say OK."}], cache_on=False)

    # Build a fixed history outside the timed passes. Both modes replay it.
    prompts = []
    messages = [{"role": "system", "content": system}, {"role": "user", "content": first}]
    for t in range(args.turns):
        prompts.append(json.loads(json.dumps(messages)))
        if t < args.turns - 1:
            r = request(args, messages, cache_on=False)
            messages.append({"role": "assistant", "content": r["reply"]})
            messages.append({"role": "user", "content": tool_results[t]})

    measured = {}
    order = [False, True] if args.order == "off-first" else [True, False]
    for cache_on in order:
        request(args, prompts[0], cache_on=False)
        measured[cache_on] = []
        for t, prompt in enumerate(prompts):
            r = request(args, prompt, cache_on=cache_on)
            measured[cache_on].append(r)
            print(f"  cache={cache_on} turn {t+1}: {r['cached_tokens']}/{r['prompt_tokens']} cached, {r['ms']} ms", flush=True)
    a_results, b_results = measured[False], measured[True]

    print()
    header = f"{'turn':>4} {'prompt':>7} {'cached':>7} {'reused':>7} {'ms off':>9} {'ms on':>9} {'speedup':>8}  match"
    print(header)
    print("-" * len(header))
    rows = []
    for t, (a, b) in enumerate(zip(a_results, b_results), 1):
        match = a["reply"] == b["reply"]
        speedup = a["ms"] / b["ms"] if b["ms"] else float("nan")
        reused = b["cached_tokens"] / b["prompt_tokens"] if b["prompt_tokens"] else 0
        print(f"{t:>4} {b['prompt_tokens']:>7} {b['cached_tokens']:>7} {reused:>7.1%} "
              f"{a['ms']:>9.1f} {b['ms']:>9.1f} {speedup:>7.2f}x  {'yes' if match else 'NO'}")
        rows.append({"turn": t, "off": a, "on": b, "replies_match": match})

    total_a = sum(a["ms"] for a in a_results)
    total_b = sum(b["ms"] for b in b_results)
    later_a = sum(a["ms"] for a in a_results[1:])
    later_b = sum(b["ms"] for b in b_results[1:])
    mismatches = sum(not r["replies_match"] for r in rows)
    print()
    print(f"total ms: off {total_a:.0f}, on {total_b:.0f} ({total_a / total_b:.2f}x)")
    if args.turns > 1:
        print(f"turns 2..{args.turns} (where reuse is possible): off {later_a:.0f}, on {later_b:.0f} "
              f"({later_a / later_b:.2f}x)")
    print(f"reply mismatches: {mismatches}/{len(rows)}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump({"config": vars(args), "session": session, "rows": rows}, f, indent=2)
        print(f"saved {args.out}")


if __name__ == "__main__":
    main()
