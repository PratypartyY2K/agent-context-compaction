# CSE597 targeted intervention

This is a **separate follow-up diagnostic**, not a modification of the original 60-condition study.

| Intervention | Policy | Successful / 2 or 3 |
|---|---|---:|
| structured_slm_retry | revised_sync | 0/2 correct |
| structured_slm_retry | revised_async | 0/2 correct |
| saved_context_2048 | revised_sync | 1/3 correct |
| saved_context_2048 | revised_async | 1/3 correct |

## Per-condition outcomes

| Policy | History | Intervention | Commits | Source-backed | Completed | Correct | Failure |
|---|---|---|---:|---|---|---|---|
| revised_sync | documents_v03 | structured_slm_retry | 4/4 | True | False | False |  |
| revised_sync | financial_v01 | structured_slm_retry | 3/4 | False | False | False | RuntimeError: Sync compaction at C4 did not commit |
| revised_async | documents_v03 | structured_slm_retry | 4/4 | True | False | False |  |
| revised_async | financial_v01 | structured_slm_retry | 3/4 | False | False | False | RuntimeError: Async compaction launched at C4 did not commit |
| revised_sync | scheduling_v00 | saved_context_2048 | 4/4 | True | False | False |  |
| revised_sync | scheduling_v02 | saved_context_2048 | 4/4 | True | False | False |  |
| revised_sync | scheduling_v04 | saved_context_2048 | 4/4 | True | True | True |  |
| revised_async | scheduling_v00 | saved_context_2048 | 4/4 | True | False | False |  |
| revised_async | scheduling_v02 | saved_context_2048 | 4/4 | True | False | False |  |
| revised_async | scheduling_v04 | saved_context_2048 | 4/4 | True | True | True |  |

## Interpretation

- A valid compaction requires all four commits; invalid cases are failures regardless of later behavior.
- JSON recovered from an unfinished reasoning response is not scored as successful.
- The SLM retry uses the same snapshot and the unchanged evidence validator.
- The saved-context 2048 test changes only the main-model generation budget, not the context.
- Results are diagnostics on selected prior failures, not unbiased overall task accuracy.
