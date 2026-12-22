#!/usr/bin/env python3
"""Replay frozen primary-study contexts; no SLM or agent execution."""
import argparse
import hashlib
import json
import time
import urllib.request
from pathlib import Path

SYSTEM = {"role": "system", "content": "You are a tool-using auditor."}
COMMITS = {"off": {}, "sync": {0: 1, 3: 4}, "async": {1: 1, 4: 4}}

def load(path):
    return json.loads(path.read_text())

def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, default=str).encode()).hexdigest()

def require(ok, message):
    if not ok:
        raise ValueError(message)

def prepare(root):
    manifest = load(root / "primary_manifest.json")
    cases = sorted(manifest["histories"], key=lambda x: x["id"])
    require(len(cases) == 6, "Expected six histories")
    work = []
    for case in cases:
        name = case["id"]
        blocks = load(root / "histories" / (name + ".json"))
        require(len(blocks) == 5 and digest(blocks) == case["history_sha256"], name)
        for mode, commits in COMMITS.items():
            directory = root / "conditions" / (name + "_r00__" + mode + "__k" + str(len(commits)))
            result = load(directory / "result.json")
            require(result["protocol_valid"] and result["successful_commits"] == len(commits), str(directory))
            details = {int(d["checkpoint"]): d for d in result["commit_details"]}
            require(set(details) == set(commits.values()), str(directory))
            history = []
            prompts = []
            for i, block in enumerate(blocks):
                before = load(directory / f"context_after_B{i}_before_commit.json")
                require(before == history + block, f"{directory}: B{i} continuity")
                checkpoint = commits.get(i)
                history = before
                if checkpoint is not None:
                    detail = details[checkpoint]
                    require(digest(before) == detail["before_sha256"], f"{directory}: before C{checkpoint}")
                    history = load(directory / f"post_commit_C{checkpoint}.json")
                    require(digest(history) == detail["after_sha256"], f"{directory}: after C{checkpoint}")
                require(all(isinstance(m, dict) and isinstance(m.get("content"), str)
                            and m.get("role") in ("user", "assistant", "system") for m in history),
                        f"{directory}: unsupported message")
                messages = [SYSTEM] + history
                prompts.append({"block": i, "commit": checkpoint, "messages": messages,
                                "prompt_sha256": digest(messages)})
            require(history == load(directory / "final_active_context.json")
                    and digest(history) == result["final_context_sha256"], str(directory))
            work.append((name, mode, prompts))
    return work

def request(args, messages, cache):
    payload = dict(model="mirothinker-8b", messages=messages, max_tokens=1,
                   temperature=0, do_sample=False, enable_thinking=True,
                   stream=False, prefix_cache=cache)
    req = urllib.request.Request(args.url.rstrip("/") + "/chat/completions",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=240) as response:
        data = json.load(response)
    ms = (time.perf_counter() - start) * 1000
    usage = data["usage"]
    cached = usage.get("prompt_tokens_details", {}).get("cached_tokens", 0)
    if cache:
        require("cached_tokens" in usage.get("prompt_tokens_details", {}), "Missing cache telemetry")
    n = usage["prompt_tokens"]
    require(0 <= cached <= min(4096, n-1) and (cache or cached == 0), "Invalid cache count")
    choice = data["choices"][0]
    return dict(ms=ms, prompt_tokens=n, cached_tokens=cached, new_tokens=n-cached,
                completion_tokens=usage["completion_tokens"], finish_reason=choice["finish_reason"],
                reply=choice["message"]["content"])

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:61002/v1")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    work = prepare(args.source)
    print(f"Validated {len(work)} sequences; {sum(len(x[2]) for x in work)*2} measured requests")
    if args.dry_run:
        return
    if args.out is None:
        p.error("--out required")
    require(not args.out.resolve().is_relative_to(args.source.resolve()), "Output must be outside source")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation; preserve completed measurements if a later request fails.
    with args.out.open("x") as out:
        def emit(row):
            out.write(json.dumps(row) + "\n")
            out.flush()
        emit(dict(type="manifest", source=str(args.source.resolve()), budget=1,
                  thinking=True, cache_cap=4096, sequences=len(work),
                  source_manifest_sha256=digest(load(args.source / "primary_manifest.json"))))
        for index, (name, mode, prompts) in enumerate(work):
            order = [False, True] if (index // 3) % 2 == 0 else [True, False]
            measured = {}
            for cache in order:
                request(args, prompts[0]["messages"], False)
                measured[cache] = []
                for i, prompt in enumerate(prompts):
                    row = request(args, prompt["messages"], cache)
                    require(i != 0 or row["cached_tokens"] == 0, "Cold cache not empty")
                    measured[cache].append(row)
                    emit(dict(type="request", case=name, mode=mode, cache=cache,
                              order="on-first" if order[0] else "off-first",
                              block=prompt["block"], commit=prompt["commit"],
                              prompt_sha256=prompt["prompt_sha256"], **row))
            for a, b in zip(measured[False], measured[True]):
                require(a["prompt_tokens"] == b["prompt_tokens"], "Prompt accounting mismatch")
            print(name, mode, "off/on ms:", *(round(sum(r["ms"] for r in measured[c]), 2)
                                             for c in (False, True)), flush=True)
        emit(dict(type="complete", requests=len(work)*10))
    print("saved", args.out)

if __name__ == "__main__":
    main()
