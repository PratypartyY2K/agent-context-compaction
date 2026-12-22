# Frozen results: CSE 597 asynchronous context compaction

The existing Nov 26, 2026 four-mode GAIA evaluation remains the **frozen
exploratory baseline**. Subsequent 12K-context, retrieval-prompt, native-policy,
and finalization experiments were diagnostic only, not improvements included
in the baseline.

| Metric | Off | Native | Sync | Async |
|---|---:|---:|---:|---:|
| Pass@1 | 0/10 | 0/10 | 0/10 | 2/10 |
| Main input tokens | 199,496 | 124,370 | 471,457 | 453,039 |
| Main output tokens | 32,788 | 64,213 | 116,586 | 44,511 |
| Main total tokens | 232,284 | 188,583 | 588,043 | 497,550 |
| Approx. elapsed | 37m51s | 59m18s | 124m49s | 44m37s |

| Metric | Sync | Async |
|---|---:|---:|
| SLM launches | 72 | 54 |
| SLM commits | 69 | 46 |
| Failures | 3 | 3 |
| Unmatched terminal launches | 0 | 5 |
| Launches skipped | 0 | 3 |
| Average SLM latency | 6067.01 ms | 5192.21 ms |
| Average merge wait | 6072.97 ms | 2439.86 ms |
| Sum merge waits | 419.03 s | 112.23 s |
| Mean context reduction | 32.67% | 24.06% |
| SLM tokens in commits | 189,731 | 115,569 |

The standalone audit found 16 event files and 250 events: 126 launches,
115 commits, six failures, and three skipped launches. Reconciliation leaves
five unmatched launches of unknown final status. These data are from different
execution trajectories; do **not** infer that lower blocking is causally due
only to async scheduling, or that the GPU executes two model kernels in parallel.

Observed 59.8% reduction in average *per-commit* merge blocking time is a
descriptive comparison. The low GAIA accuracy is strongly affected by context
limits, retrieval quality, bounded tool results, and finalization failures.

See `FINAL_REPORT_DRAFT.md` and `README.md` for an honest evaluation plan.
