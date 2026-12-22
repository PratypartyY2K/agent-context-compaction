# Tool-error detection in the evidence guard

The evidence guard keeps verbatim tool-result quotes as evidence in SLM summaries, and lists tool failures separately as short error excerpts. A result classed as a failure is excluded from evidence. This note compares two ways of deciding what counts as a failure.

| Check | Rule |
|---|---|
| **Keyword** | Any result containing a word such as `error`, `exception`, `timeout`, `forbidden`, or the numbers `403`/`404`/`500`, anywhere in its text |
| **Structural** (`tool_error_excerpt`) | The tool itself reports a failure: the result starts with `[ERROR]` (MCP servers), a tool-manager or argument-validation error prefix; or it is a Python result whose error field is not `None`; or it is a reader result whose header reports a failed page load |

## Results

Both checks were applied to every tool result kept in the final message histories of six GAIA runs (8 tasks each; off, sync and async modes).

| | Count |
|---|---|
| Tool results examined | 150 |
| Classed as failures by the keyword check | 27 |
| …that are real failures (also found by the structural check) | 6 |
| …that are **not** failures | **21 (78%)** |
| Real failures missed by the structural check | 0 |

The 21 false failures:

| Kind of result | Count | Example of the matched text |
|---|---|---|
| Successful Python output | **8 of 8** (every Python result) | Every E2B result ends in `Error: None` |
| Search results | 7 | A snippet mentioning "Error while creating…" |
| Page text | 6 | "…approximately 2,000 square km (500,000 acres)…" (`500`) |

## Effect on summaries

Because the keyword check excluded every successful Python output from evidence, computed results never reached the summary as evidence:

- Python output that extracted values from a downloaded PDF appeared in the summary under "Observed tool errors or warnings" as a 150-character fragment.
- In another task, the agent's Python analysis of a ridership report was reduced to an "error excerpt". The summary kept generic search snippets instead, and the final answer was not supported by the extracted data.

With the structural check, the same outputs are eligible as evidence, and the error section lists only real failures, such as an invalid sandbox id or a missing required argument.

## Limitations

- **Tied to known formats:** the structural check recognises the error formats of MiroFlow's tool servers, the tool manager, MCP argument validation, the E2B Python result and the Jina reader. A new tool that reports failures differently would have them treated as normal content, which fails toward keeping text as evidence.
- **Retrieved pages count as content:** a page that loads successfully but says "not found" in its body is treated as content.
- **Partial histories:** only results still present in each run's final history were examined. Results already replaced by a compaction summary were not, and the six runs share the same 8 tasks.

## Source

`src/core/evidence_guard.py` (`tool_error_excerpt`); offline tests in `tests/test_tool_error_detection.py`.
