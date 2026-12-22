# CSE 597: Asynchronous Small-Model Context Compaction for a Single-GPU Agent

*Working draft. Replace the bracketed fields with measured values before submission.*

## Research question

Can deferred context compaction using a small language model reduce the time
that a tool-using agent waits for summarization, while preserving usable
conversation context on a single commodity GPU?

## System design

The system uses a MiroThinker-v1.0-8B main agent in 4-bit NF4 and a
Qwen2.5-1.5B summarization model on an RTX A4500 (~20 GiB). The MiroFlow
agent uses local OpenAI-compatible inference endpoints and Google Search,
reader, and Python tools. The implementation supports four modes: `off`
(no compaction), `native` (original MiroFlow context policy), `sync` (SLM
compaction before the agent continues), and `async` (launch SLM compaction,
allow one further full-context main-agent turn, and merge the summary with
messages generated after the snapshot).

The implementation records JSONL compaction events with launch and snapshot
metadata, completion latency, merge wait, token reduction, SLM usage, and
validation information. Both models use the same GPU. Asynchronous execution
means the workflow can issue overlapped requests, not necessarily that CUDA
kernels run simultaneously.

## Experimental method

The exploratory end-to-end dataset consists of ten GAIA text tasks evaluated
once in each of four modes (40 executions total), using the original 8,192-token
context setting. Agent trajectories, tool behavior, and compaction counts differ
among modes. These observations therefore characterize system behavior but do
not isolate the causal effect of scheduling.

For a more controlled timing comparison, a fixed-compute microbenchmark submits
identical main-model and SLM prompts under sequential versus concurrently
issued requests on the same servers; trial order alternates. This isolates
request-scheduling behavior under a fixed computational workload, but it does
not reproduce a true agent context merge. GPU utilization is sampled at 500 ms
intervals, which cannot demonstrate kernel-level concurrent execution.

Optional synthetic fact-retention tests measure exact-string recall by the SLM
using short histories with planted factual values. This is a proxy, not a
production-merge correctness guarantee.

## Frozen end-to-end results

| Metric | Off | Native | Sync | Async |
|---|---:|---:|---:|---:|
| GAIA Pass@1 | 0/10 | 0/10 | 0/10 | 2/10 |
| Main-model total tokens | 232,284 | 188,583 | 588,043 | 497,550 |
| Approx. end-to-end elapsed | 37m51s | 59m18s | 124m49s | 44m37s |

| Compaction metric | Sync | Async |
|---|---:|---:|
| SLM launches | 72 | 54 |
| Successful commits | 69 | 46 |
| Failed events | 3 | 3 |
| Unmatched launches | 0 | 5 |
| Mean SLM duration | 6,067.01 ms | 5,192.21 ms |
| Mean merge/blocking wait | 6,072.97 ms | 2,439.86 ms |
| Sum recorded blocking time | 419.03 s | 112.23 s |
| Mean context reduction | 32.67% | 24.06% |
| Total recorded SLM tokens from commits | 189,731 | 115,569 |

Observed mean per-commit blocking time was 59.8% lower for async than sync.
Because these were **different trajectories with different compaction counts**,
that descriptive contrast is not a matched causal estimate.

The 126 launches reconcile to 115 commits, six failure events, and five
unmatched terminal launches; three additional `slm_launch_skipped` events are
not launches. Those five outstanding launches are **not classified as canceled**
without explicit lifecycle evidence.

## Controlled experiment results [fill after short tests]

| Metric | Sequential requests | Concurrent requests |
|---|---:|---:|
| Mean fixed-workload wall time | [ms] | [ms] |
| Mean agent compaction blocking | [ms] | [ms] |
| Mean SLM request latency | [ms] | [ms] |
| Mean main request latency | [ms] | [ms] |
| Mean overlapping HTTP request duration | [ms] | [ms] |

Peak sampled GPU memory: [MiB]. Average sampled utilization: [%].
The empirical result should indicate whether concurrency reduces end-to-end
wall time, merely shifts waiting into the merge checkpoint, or increases
contention on this particular GPU.

Synthetic SLM exact-string retention (optional): [retained facts]/[total]
with [number] completely preserved cases. Production merge validation:
[verified/unverified with details].

## Limitations

GAIA task accuracy was low in all modes, so these tests do not establish
answer-quality preservation or improvement. Separate experiments identified
premature context stops in the original off/native configurations, irrelevant
search results, invalid tool-server requests, loss of source evidence through
1,500-token tool-result truncation, and finalization attempts that generated
more tool calls instead of boxed answers. The results of prompt and context
experiments are not mixed into the frozen four-mode benchmark.

Different end-to-end tool trajectories, small sample size, shared-GPU
contention, and unclassified terminal SLM launches limit stronger claims.
The scheduler microbenchmark does not verify actual asynchronous agent
merge correctness; validation evidence and source-level tests remain necessary.

## Conclusion

The single-GPU implementation demonstrates a feasible deferred SLM compaction
workflow, and exploratory measurements show substantially lower recorded
agent blocking in async mode than sync. The cost includes extra full-context
continuation and the difficulty of preserving state during delayed merges.
The project makes a systems contribution in measuring these tradeoffs under
constrained hardware. It **does not** claim improved GAIA accuracy, equal
agent trajectories, or simultaneous CUDA execution without profiler evidence.
