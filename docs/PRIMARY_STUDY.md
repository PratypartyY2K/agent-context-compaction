# Primary study: repeated context compaction

This study measures the information retained by successive summaries of **fixed tool-observation histories**. It uses the production MiroFlow compactor and Qwen2.5-1.5B-Instruct summarizer, with MiroThinker-8B for answer evaluation. Both models ran on one RTX A4500; the main and SLM endpoints were `127.0.0.1:61002/v1` and `127.0.0.1:61003/v1`.

## Experimental design

Two synthetic workload templates, **shipment certification** and **laboratory audit**, each have three deterministic variants. Every history contains five ordered observation blocks and five target answers: four directly recorded values and one calculation using recorded operands. The same observations and ground truth are used for each matched condition.

| Compactions (`k`) | Checkpoints |
|---:|---|
| 0 | None |
| 1 | C4 |
| 2 | C1, C4 |
| 3 | C1, C2, C4 |
| 4 | C1, C2, C3, C4 |

Six uncompacted controls plus 24 sync and 24 async conditions give **54 conditions**, all protocol-valid. The compacted conditions made **120 successful SLM commits** in total. The replay deliberately sets the compaction trigger to one estimated token to enforce the scheduled checkpoints; normal agent operation uses a higher threshold. Production validation and token-budget guards remain active.

Sync replaces the working history with the original task and SLM summary. Async summarizes a saved snapshot and commits the summary with the post-snapshot delta after its merge checks. **The replay uses prescribed observations rather than live agent-generated turns**, so it is not an async-throughput benchmark.

## Measurements

- **Direct-fact visibility:** exact target-value string in the final active context. Denominator: four directly recorded answers per history, or **24 per mode/depth**.
- **Source-quotation proxy:** directly recorded facts still present in quoted tool-evidence text. This does not verify the truth of the original tool output.
- **Calculated-answer availability:** both required operand values visible in the retained context. The calculated result itself is *not* counted as a missing literal fact.
- **Fact probes:** five independent model questions per final context; record completion separately from completed-and-correct answers. Incomplete output (`finish_reason=length`) is not evidence of an incorrect factual belief.
- **Final-task success:** fully parsed final JSON with all five target answers correct within a 1,024-token output budget. Fact probes used 256 output tokens.
- **Context size:** estimated tokens in the final active history, **not** cumulative inference tokens or GPU cost. Post-commit snapshots and separate timing fields were saved for inspection.

## Corrected results

Each row represents **six histories per mode**. Sync and async had identical reported aggregates, so they share a row; these are not pooled counts across both modes.

| `k` | Direct facts | Quotation proxy | Operand pairs | Probes completed | Final tasks correct | Mean tokens |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 24/24 | 24/24 | 6/6 | 20/30 | 6/6 | 3,417.5 |
| 1 | 18/24 | 6/24 | 3/6 | 2/30 | 1/6 | 432.5 |
| 2 | 15/24 | 6/24 | 3/6 | 1/30 | 0/6 | 422.5 |
| 3 | 15/24 | 6/24 | 3/6 | 0/30 | 1/6 | 417.2 |
| 4 | 16/24 | 6/24 | 4/6 | 0/30 | 0/6 | 355.2 |

The main tradeoff is an **87–90% smaller active context** with reduced literal retention and final-task success. Exact retention fell after compaction but was **not strictly decreasing** from `k=1` to `k=4`. In the laboratory pilot, two early identifiers survived an initial C1 compaction but disappeared at C2; this illustrates a repeat-summary failure in that history, not a general law about compaction count.

### Limits of interpretation

The six histories are related variants of two templates, with one run per condition. Compaction depth also changes checkpoint placement and input content. Literal presence does not establish semantic recoverability; the quotation proxy is not independent source verification. Many factual probes exhausted their generation budget, and the composite task score includes format and completion failures. Identical sync/async scores do **not** establish equal real-world latency or scheduling performance. These findings describe a controlled case study, not all agent workloads.
