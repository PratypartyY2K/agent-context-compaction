# CSE597 prompt-only finalization diagnostic

**Selected-failure follow-up**, not a revision of the frozen 60-condition study.

Changes only the final system/user formatting instructions. Uses the same saved evidence contexts and strict final-answer scoring. No compaction runs. No results have been merged into original accuracy rates.

Main-model generation limit: 1024 tokens

| Policy | History | Context origin | Completed | Correct | Finish reason |
|---|---|---|---|---|---|
| revised_sync | documents_v03 | repaired_intervention_4_commits | True | True | stop |
| revised_sync | scheduling_v00 | original_robustness_4_commits | True | True | stop |
| revised_sync | scheduling_v02 | original_robustness_4_commits | True | True | stop |
| revised_sync | scheduling_v04 | original_robustness_4_commits | True | True | stop |
| revised_async | documents_v03 | repaired_intervention_4_commits | True | True | stop |
| revised_async | scheduling_v00 | original_robustness_4_commits | True | True | stop |
| revised_async | scheduling_v02 | original_robustness_4_commits | True | True | stop |
| revised_async | scheduling_v04 | original_robustness_4_commits | True | True | stop |

## Summary

- revised_sync: 4/4 fully correct; 4/4 completed
- revised_async: 4/4 fully correct; 4/4 completed

## Interpretation

- These four cases per policy were selected after prior failures; this is not unbiased accuracy.
- A truncated completion is always a failed task even if JSON appears inside unfinished reasoning.
- The intervention tests a prompt-only formatting hypothesis; it does not guarantee model thinking is disabled.
- The documents_v03 context comes from the prior SLM-retry intervention and is not an original protocol-valid result.
- The scheduling_v04 case is a control that succeeded at 2048 tokens in the earlier diagnostic.
