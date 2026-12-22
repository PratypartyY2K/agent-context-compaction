# CSE 597 robustness evaluation: 15 histories across three new workloads

This is a **new follow-up study**, not part of the frozen six-history primary evaluation.

## Overall results

| Policy | Valid commits | Completed | Correct | Source-backed 6/6 histories | Distinct source literals | Mean context tokens |
|---|---:|---:|---:|---:|---:|---:|
| off | 15/15 | 15/15 | 15/15 | 15/15 | 89/89 | 2313.47 |
| legacy_sync | 13/15 | 0/15 | 0/15 | 0/15 | 26/77 | 323.54 |
| revised_sync | 13/15 | 10/15 | 10/15 | 13/15 | 77/77 | 260.69 |
| revised_async | 13/15 | 10/15 | 10/15 | 13/15 | 77/77 | 260.69 |

## By workload

### Documents

| Policy | Valid | Correct | Fully cited | Mean tokens |
|---|---:|---:|---:|---:|
| off | 5/5 | 5/5 | 5/5 | 2310.8 |
| legacy_sync | 4/5 | 0/5 | 0/5 | 297.75 |
| revised_sync | 4/5 | 4/5 | 4/5 | 275.25 |
| revised_async | 4/5 | 4/5 | 4/5 | 275.25 |

### Financial

| Policy | Valid | Correct | Fully cited | Mean tokens |
|---|---:|---:|---:|---:|
| off | 5/5 | 5/5 | 5/5 | 2325.8 |
| legacy_sync | 5/5 | 0/5 | 0/5 | 325.4 |
| revised_sync | 4/5 | 4/5 | 4/5 | 280.75 |
| revised_async | 4/5 | 4/5 | 4/5 | 280.75 |

### Scheduling

| Policy | Valid | Correct | Fully cited | Mean tokens |
|---|---:|---:|---:|---:|
| off | 5/5 | 5/5 | 5/5 | 2303.8 |
| legacy_sync | 4/5 | 0/5 | 0/5 | 347.0 |
| revised_sync | 5/5 | 2/5 | 5/5 | 233.0 |
| revised_async | 5/5 | 2/5 | 5/5 | 233.0 |

## Method and qualification

- Same five observation blocks and ground truth per history across policy arms.
- Four scheduled compactions at C1, C2, C3, C4 for all compacted arms; noncommitting conditions count as invalid.
- Final answer scoring requires `finish_reason` not `length`, valid JSON, and all five fields correct.
- Six source-backed checks per history include identifiers, original and current amended values, calculation operand, and final marker.
- Arithmetic varies by family: multiplication, addition, and subtraction.
- All output contexts are checked against the *original* source lines, never accepted merely because the SLM says they are verified.
- The archived original-policy implementation and revised implementation have separate source provenance.
- These are synthetic tasks with templated structure. Do not call them independent real-world tool-using agent trajectories.
- `off` is a control, not a sixth compaction baseline.

## Evidence-count caveat

The six nominal source checks for `scheduling_v03` include the original and revised `ApprovedDay`, but both happen to equal 21. The JSON `source_checks` object therefore contains five *distinct* keys for that history. The table denominators now count the actual distinct checked literals (89 for all off histories; 77 for each 13-condition protocol-valid compacted arm), rather than assuming six unique keys per history. The original condition records and complete-history coverage flags are unchanged. This history does **not** test an actual date amendment, which limits workload diversity.

## Reproducibility

The output folder retains the input histories, truth, source hashes, original-policy source snapshot, individual compaction traces, and model outputs.
