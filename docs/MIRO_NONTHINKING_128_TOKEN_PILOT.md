# MiroThinker final-answer non-thinking pilot (128-token smoke test)

**Status (December 18, 2026):** direct main-model live smoke test completed, with an 8-token correct non-thinking answer versus a 128-token truncated thinking response. This is **not** a GAIA accuracy run. Offline test-suite pass/fail totals have not been reported.

## Motivation

In the December 18, 2026 targeted reasoning GAIA task, every generation ended in `finish_reason=length` with an unclosed `<think>` block: six requests each at 2,048 tokens, then six each at 3,072 in the separate generation-budget experiment, with no SLM compaction or valid boxed response. Before another expensive GAIA study, test whether the deployed MiroThinker model actually responds to an explicit non-thinking chat template.

A user ran a **tokenizer-only** test on the local MiroThinker checkpoint with `local_files_only=True`. Both settings rendered differently:

- `enable_thinking=True`: assistant generation begins after `<|im_start|>assistant\n`.
- `enable_thinking=False`: assistant generation begins after `<|im_start|>assistant\n<think>\n\n</think>\n\n`.

That is a tokenizer-template observation, **not a demonstration that the model will comply**.

## Isolated implementation

Branch `experiment/miro-final-answer-nonthinking` starts from the consolidated post-PR-#19 branch, **not** the unsuccessful 3K budget branch.

The local OpenAI-compatible `inference/miro_server.py` now exposes `enable_thinking: bool = True` on `ChatRequest`, forwards it to `tokenizer.apply_chat_template(..., enable_thinking=request.enable_thinking, ...)`, and otherwise preserves original behavior.

- Default `True`: historical agent requests behave exactly as before.
- Only requests with an explicit `"enable_thinking": false` use the new non-thinking prompt.
- The 2,048-token server ceiling remains unchanged; experimental calls request just **128 tokens**.
- No agent, OpenAI client, compaction, retrieval, schema, GAIA benchmark or frozen result code is modified.
- No changes to the SLM server (port 61003).

## 1. Pull and offline-check (no GPU)

From the **correct repository checkout**:

```bash
cd /absolute/path/to/public-checkout/agent/apps/miroflow-agent
git branch --show-current
git rev-parse --short HEAD
python -m pytest tests/test_nonthinking_inference_flag.py -q -o addopts=
python -m py_compile inference/miro_server.py
```

Confirm the local model server supports the parameter:

```bash
grep -n 'enable_thinking' inference/miro_server.py
```

Do not import `inference.miro_server` in the offline checks: importing the module loads the model onto the GPU.

## 2. Restart only the main server

Check who owns port 61002 first:

```bash
ss -ltnp | grep ':61002'
```

Stop the old main server only if not needed by another experiment. Launch the new `inference.miro_server:app` with the **previously validated Python environment** from the correct checkout, in its own tmux session. For the standard Uvicorn setup:

```bash
python -m uvicorn inference.miro_server:app --host 127.0.0.1 --port 61002
```

Detach with Ctrl+B, then D; do not press Ctrl+C unless intending to stop the server. Leave port 61003 alone.

Validate the *live* server schema, not only the checked-out file:

```bash
curl -fsS http://127.0.0.1:61002/openapi.json | python -c '
import json,sys
p=json.load(sys.stdin)["components"]["schemas"]["ChatRequest"]["properties"]
print("enable_thinking default:", p["enable_thinking"]["default"])
print("max_tokens maximum:", p["max_tokens"]["maximum"])
'
```

Expected: `enable_thinking default: True`, `max_tokens maximum: 2048`.

## 3. Two 128-token requests, identical except for reasoning mode

The following uses **no GAIA question, ground truth, tools, or restricted data**. Run from any terminal on the cluster once the server has loaded. Both calls use the same prompt, a 128-token limit, and greedy decoding; only `enable_thinking` changes.

~~~bash
for MODE in true false; do
  echo "=== enable_thinking=$MODE ==="
  python -c '
import json,sys
print(json.dumps({
    "model": "mirothinker-8b",
    "messages": [{"role": "user", "content": "Calculate 19 multiplied by 23. Return only the result in LaTeX boxed notation, without an explanation."}],
    "max_tokens": 128,
    "temperature": 0,
    "enable_thinking": sys.argv[1] == "true"
}))
' "$MODE" |
    curl -fsS --max-time 180 http://127.0.0.1:61002/v1/chat/completions \
      -H 'Content-Type: application/json' --data-binary @- |
    python -c '
import json,sys
r=json.load(sys.stdin)
choice=r["choices"][0]
print("finish_reason:", choice["finish_reason"])
print("completion_tokens:", r["usage"]["completion_tokens"])
print("output:", repr(choice["message"]["content"][:900]))
'
done
~~~

The expected mathematical value is 437. Inspect the **actual** output; do not infer success from HTTP 200 alone.

## Observed live results (user-reported)

Two direct HTTP requests to the running MiroThinker service used the exact same harmless arithmetic prompt ("Calculate 19 multiplied by 23. Return only the result in LaTeX boxed notation, without an explanation."), `max_tokens=128`, and `temperature=0`. Only `enable_thinking` changed.

| Observation | Thinking enabled | Thinking disabled |
|---|---|---|
| `finish_reason` | `length` | `stop` |
| Completion tokens | 128 | 8 |
| Output | Partial `<think>` deliberation, no final answer | `\\boxed{437}` |
| Arithmetic result | No completed answer | Correct |
| GAIA evaluation | Not run | Not run |

The non-thinking response used **120 fewer generated tokens (93.75% fewer)** and correctly terminated within the 128-token output limit. This validates that the deployed fine-tuned model responds to `enable_thinking=False` on this narrow prompt. It **does not establish** that non-thinking mode preserves correctness on complex reasoning or any GAIA task, or that disabling thinking for the entire agent is safe.

**Recommended next step:** before any GAIA accuracy test, run one or two additional clean, non-GAIA prompts that require an intermediate computation or reading a short supplied fact, to probe correctness. If supported, add a separate **opt-in finalization-only** mode in `answer_generator.py` and `openai_client.py`, sending `enable_thinking=False` only for selected final-answer recovery requests and never for search/tool or SLM compaction calls. Test this routing offline and log the selected mode, `finish_reason`, completion tokens, boxed-answer validity, and source support. Preserve 2,048 output/8,192 context defaults. Do not merge PR #21 on the strength of this one smoke test.

## Interpretation

| Observation | Meaning |
|---|---|
| `enable_thinking=false` returns a correct short boxed result with `finish_reason=stop` | Evidence that model-level non-thinking finalization is feasible. Still needs isolated integration and tests. |
| Both modes finish correctly | No meaningful benefit shown on this easy prompt; use one additional offline prompt before integration. |
| `false` still emits `<think>` or truncates | Template change alone is insufficient in the current model/server. Stop; do not assume it repairs GAIA. |
| `false` is short but wrong | Format improvement without correctness. Do not claim accuracy benefit. |
| 422 | The main server likely is still using an old schema or request JSON is invalid. |
| 503 / OOM | Stop and inspect deployment; do not increase token limits. |

**Next step only if successful:** add a separate opt-in finalization-specific flag in the LLM client/answer generator, with unit tests to ensure no thinking-mode change during main/tool generations and no evidence fabrication. Keep the existing 2K/8K budgets. Do not merge the experimental inference switch into the consolidated branch based on the tokenizer test alone.
