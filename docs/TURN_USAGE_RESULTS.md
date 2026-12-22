# How the agent used its turns

With a 10-turn limit, most tasks stop at the turn limit rather than at the context limit. This note checks whether those turns were making progress, which decides whether a larger turn budget would help.

## Setup

One async-compaction run on 8 GAIA validation text tasks: 16,384-token context, compaction trigger at 10,000 tokens, 10 main-agent turns, constrained SLM decoding.

## Results

| Task | Ended by | Tool calls | Searches | Pages opened | Files downloaded | Python runs | Repeated searches executed | Compacted at turn |
|---|---|---|---|---|---|---|---|---|
| 16d825ff | turn limit | 10 | 4 | 1 | 3 | 1 | 0 | 10 |
| 305ac316 | turn limit | 10 | 10 | 0 | 0 | 0 | 0 | 6 |
| 4fc2f1ae | model finished | 6 | 6 | 0 | 0 | 0 | 1 | — |
| case_11 | turn limit | 10 | 4 | 0 | 2 | 3 | 0 | — |
| case_06 | turn limit | 10 | 8 | 2 | 0 | 0 | 1 | 8 |
| 7b5377b0 | turn limit | 10 | 10 | 0 | 0 | 0 | 2 | 7 |
| ad37a656 | model finished | 8 | 8 | 0 | 0 | 0 | 0 | 6 |
| case_08 | turn limit | 11 | 11 | 0 | 0 | 0 | 3 | 6 |
| **Total** | 6 of 8 at turn limit | **75** | **61 (81%)** | **3** | 5 | 4 | 7 | |

"Pages opened" counts `scrape_website` calls. "Repeated searches executed" counts identical queries that ran again, ignoring case.

## Progress within the turn budget

| Pattern | Tasks | Evidence | Would more turns help? |
|---|---|---|---|
| Steady progress | 16d825ff, case_11 | Found a source PDF, downloaded it, extracted data with Python, then looked for the next document | Likely |
| Slow progress | 305ac316 | Identified the needed entity by the 4th search, then refined with 6 more searches; answered correctly without opening a page | Already answered |
| Search loop | 7b5377b0, case_08 | 10–11 searches that reword one query; no page or file opened; one drifted to the wrong software version | No |
Context never limited these tasks: it peaked at about 12K of 16K tokens, and each task compacted at most once (between turns 6 and 10).

## Repeated searches and compaction

Duplicate-query rollbacks occurred 5 times across the 8 tasks. **4 of the 5 happened before any compaction**, while the full history, including the earlier identical search, was visible to the model. Repeated searching is a model behaviour, not a loss of history from compaction.

Three tasks also passed a URL to `google_search` as the query (5 times in total) instead of opening it with `scrape_website`.

## Interpretation

- **Raising the turn limit** helps tasks that are making steady progress (2 of 8 here).
- **Search loops need a different remedy:** more turns only add searches. The opt-in source-reading prompt (`MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=1`) targets this by telling the model to open promising results with `scrape_website`.
- **Compaction is not the cause of repeated searching** in this run.

## Limitations

One run, 8 tasks, live web search. The progress classification was made by reading each task's tool-call sequence.

## Source data

Run `gaia-validation-text-103_2026-12-17_17-49-34`. Tool calls from `context_traces/.../tool_calls_*.jsonl`; endings and rollbacks from the task logs; compaction turns from `compaction_events.jsonl`.
