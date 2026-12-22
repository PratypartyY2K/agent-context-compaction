# Duplicate-search and truncation recovery engineering patch

**Date:** December 18, 2026  
**Engineering branch:** `fix/retrieval-truncation-recovery`  
**Base:** `fix/compaction-finalization-followups`  
**Status:** code and regression tests committed; user reports the full offline pytest suite passing after the assertion correction (`a069852`). No GPU/GAIA accuracy validation has been performed.

## Observations motivating this patch

The partial four-task post-merge sync trace found repeated Google searches and duplicate-query rollbacks on GAIA task `case_01`. On task `case_03`, the main generation, both truncation recoveries, and all three final-answer attempts each ended with `finish_reason=length` at 2,048 generated tokens, without a boxed answer. No compaction launched for the latter task. These are historical *observations*, not effects of this patch.

## Implemented changes

### A. Existing duplicate-query path

In `src/core/orchestrator.py`:

- Reuses `self.used_queries` and `_check_duplicate_query()`; introduces no competing search cache.
- Preflights Google queries across each proposed tool-call batch before executing any of its calls. This prevents a later rejected duplicate from discarding earlier results from that same batch; also rejects two identical Google queries within one batch.
- Rejects previously executed Google queries with bounded rollback. Unlike the old code, never executes an already detected Google duplicate when retry exhaustion occurs. Instead stops the agent loop through the existing rollback ceiling.
- Sends short one-shot feedback with the rejected query, alternate retrieval instructions, and a no-fabrication warning in the *next model request*. It removes that synthetic message from canonical history after inference, so it is not promoted to evidence or written into the compaction snapshot.
- Leaves the prior duplicate handling for other tool names unchanged; each sub-agent uses its own feedback key.
- Does not alter retrieval feature flags or search credentials.

The Google-query identity is the existing `get_query_str_from_tool_call()` result. It is exact, not semantic or whitespace-normalized. This intentionally preserves previous query-cache semantics. The feedback displays a whitespace-collapsed, length-limited preview; it does not expose or synthesize prior search results.

**Limitation:** the agent may still give an incorrect answer, choose unhelpful distinct queries, or stop at the bounded duplicate limit; stopping is preferable to repeatedly executing known-identical calls. This fix has not been evaluated on GAIA.

### B. Truncation-aware recovery

In `src/core/answer_generator.py` and `src/core/finalization.py`:

- Distinguishes `finish_reason=length` via `last_llm_finish_reason`, a per-call field set by the production response handler. The existing four-item `handle_llm_call()` return contract remains unchanged.
- In robust finalization only, the next attempt after a length-truncated final answer **replaces** the old summary prompt with a concise no-tools, evidence-only boxed-answer instruction. It does not resend the truncated assistant text. Existing task/evidence history remains available.
- Preserves the existing three-attempt finalization limit and later-attempt sampling. The `original` finalization mode remains unchanged.
- Uses a more restrictive, distinct prompt on the **second** main-agent truncation recovery to avoid two greedy continuations with identical corrective instructions. Does not change the number of recovery attempts.
- Updates `openai_client.py` token-limit logging to report the actual `current_max_tokens` value instead of falsely labeling the 1,024-token threshold a server cap.
- Does not change context limits, server decoding, model weights, max generated tokens, or compaction behavior.

**Limitations:** textual MCP calls may still appear despite no-tools instructions, and a model may continue truncating even on the concise prompt. The patch does not manufacture an answer when evidence is missing. The existing native model-client token handling remains otherwise unchanged.

## Offline regression tests

New files:

- `tests/test_duplicate_query_recovery.py`: tests the production orchestrator methods (AST-extracted to avoid starting tool/model dependencies), including previously executed Google duplicates, distinct queries, prompt visibility without evidence pollution, retry ceiling, batch-level detection and evidence safety, sub-agent feedback scoping, and unchanged non-search handling.
- `tests/test_answer_generator_recovery.py`: tests the production finalization retry function (AST-extracted) with mocked generation and formatting, including `length` prompt switching, task/evidence preservation, bounded retries, stop-on-boxed, sampling, and unchanged non-length retry prompt.

These tests use production method bodies, but are not an end-to-end model or agent test. **Offline validation:** the user reports all tests passing on the engineering branch after fixing the assertion that incorrectly required absence of a zero-count key in `defaultdict(int)`. Before correction, the recorded full-suite run was 133 passed, 1 failed, 7 warnings, with syntax checks passing. The final all-pass run's exact count and warning output were not supplied. This establishes offline regression compatibility, not live-agent effectiveness.

From `agent/apps/miroflow-agent/`:

```bash
python -m pytest tests/test_duplicate_query_recovery.py tests/test_answer_generator_recovery.py tests/test_finalization.py -q -o addopts=
python -m pytest tests/ -q -o addopts=
python -m py_compile src/core/orchestrator.py src/core/answer_generator.py src/core/finalization.py src/llm/providers/openai_client.py
git diff --check
```

If the installed environment uses `uv`, prepend `uv run --no-sync` to the Python invocation.

## Evaluation claims and provenance

The frozen Method B GAIA12 results belong to commit `6880ee24` and remain **sync 1/12, async 2/12**, with one confirmed contaminated async pass. The partial post-merge four-task experiment belongs to merge commit `4c0c913`. Neither run used this patch. There is no validated GAIA accuracy improvement attributable to this engineering branch.

The offline regression prerequisite has been met according to the user. If a targeted live comparison is later warranted, record the exact commit and preserve all retrieval flags. No expensive GAIA experiment is required for the present implementation-validation milestone.


## Live follow-up: two genuine GAIA tasks (commit `cd37f5c5`)

The user ran a targeted two-task sync/async validation on the engineering code. **Both arms scored 0/2 Pass@1.** The Google-search duplication fix demonstrably prevented repeated executed queries in the sync source website task (five executed, all distinct; seven rejected-query corrective prompts delivered). The concise robust final-answer prompt activated and recovered completed boxed responses in both modes on source website, but they were incorrect insufficient-evidence answers. The reasoning task still truncated all six generations per mode at 2,048 output tokens, with no boxed answer and no compaction. The async source website task was blocked by reader access failures and repeated scrape-website attempts, which the Google-only fix intentionally does not intercept.

See [GAIA2_ENGINEERING_FIX_LIVE_RESULTS.md](GAIA2_ENGINEERING_FIX_LIVE_RESULTS.md) for complete task-level counts, provenance, interpretation and remaining limitations. **Do not claim a GAIA accuracy improvement.**
