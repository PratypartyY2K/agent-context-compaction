# Final-answer mode: original vs robust

When the turn or context budget runs out, MiroFlow asks the main model to write its final answer in `\boxed{}`, with up to three attempts. In `original` mode all three attempts use greedy decoding on identical input, so a failed attempt is repeated exactly. `robust` mode (`MIRO_FINALIZATION_MODE=robust`) samples on attempts 2 and 3, and replaces the dropped last tool result with a notice that no tools remain. This note compares the two modes.

## Setup

| Setting | Value |
|---|---|
| Tasks | 8 GAIA validation text tasks |
| Compaction | `off` (no compaction) |
| Main model | MiroThinker-v1.0-8B, 4-bit NF4 |
| Context budget | 16,384 tokens; off-mode input limit 13,900 |
| Turns | 10 main-agent turns |
| Output cap per call | 2,048 tokens |
| Robust sampling | `temperature=1.0`, `top_p=0.95` on attempts 2 and 3 |

One run per mode. The `original` run kept task logs for 7 of its 8 tasks, so the per-task figures for `original` cover 7 tasks.

## Results

| Final-answer step | original | robust |
|---|---|---|
| Tasks whose first attempt had no boxed answer | 4 of 7 | 5 of 8 |
| …recovered by a later attempt | **0** | **2** (both on sampled attempt 2) |
| Tasks ending without any boxed answer | 4 of 7 | 3 of 8 |
| Final attempts stopped by the 2,048-token cap | 6 | 4 |
| Tasks whose last final answer still contained a tool call | 2 | 3 |
| GAIA accuracy (pass@1, run summary) | 2/8 | 3/8 |

In `original` mode, every task whose first attempt failed failed all three, in the same way each time. Two tasks hit the token cap on all three attempts; the other two never produced a boxed answer. Greedy retries on identical input cannot recover. In `robust` mode, sampling produced a boxed answer on attempt 2 for two tasks whose first, greedy attempt had none.

All three async-compaction runs used `robust`, and 6–7 of 8 tasks per run ended with a boxed answer.

## Interpretation

- **Sampled retries work:** sampling on retries turns some no-answer outcomes into answers. Greedy retries cannot.
- **The placeholder had no measurable effect:** replacing the dropped tool result with a "no further tool calls" notice did not reduce tool calls in final answers (2 vs 3). Reasoning models still try to call a tool in this phase.
- **Accuracy:** the difference (2/8 vs 3/8) is one task, within run-to-run variation from live web search.

## Limitations

- **Sample size:** one run per mode, 8 tasks; one `original` task log missing.
- **Trajectories differ:** live search results change between runs, so the two modes reach the final-answer step from different histories. Only the final-answer behaviour itself is compared here.

## Source data

| Mode | Benchmark results |
|---|---|
| original | `big8-off-20261217-0100.log` and its task logs |
| robust | `gaia-validation-text-103_2026-12-17_02-18-18` |

Figures come from the task logs' final-answer steps: `Boxed answer found on attempt N`, `No boxed answer on attempt N`, `Attempt N samples`, `Server Token Cap Reached`, and the final answer content.
