# Engineering Guide

This guide describes the **implemented MiroFlow integration**, its execution model, configuration/provenance, event telemetry, failure handling, and reproducibility. For component-level diagrams, see [Architecture](ARCHITECTURE.md).

## 1. Deployment and boundaries

The evaluated deployment hosts two independent OpenAI-compatible model servers on one RTX A4500:

| Service | Model | Evaluated local endpoint | Role |
|---|---|---|---|
| Main inference | MiroThinker-v1.0-8B, NF4 | `http://127.0.0.1:61002/v1` | Tool-using agent reasoning |
| SLM inference | Qwen2.5-1.5B | `http://127.0.0.1:61003/v1` | Summarize historical context |

The agent, the tool servers, and the inference services are different processes. **`asyncio` permits request-level overlap, not guaranteed simultaneous CUDA kernel execution**. Both inference processes compete for the same device.

The compaction-specific source is located under:

```text
agent/apps/miroflow-agent/src/core/context_compactor.py
```

The integration point is:

```text
agent/apps/miroflow-agent/src/core/orchestrator.py
```

Other important files:

| File | Responsibility |
|---|---|
| `src/core/answer_generator.py` | Final-answer generation and retries; not the compactor itself |
| `src/core/finalization.py` | `MIRO_FINALIZATION_MODE`. `original` (default, set by the run script) keeps MiroFlow's behaviour: the last tool result is removed before the final-answer prompt, and every retry decodes greedily. `robust` replaces that tool result with a notice that no tools remain, and makes retries after the first attempt sample with the configured `temperature` and `top_p` (`inference/miro_server.py` samples only when a request sets `do_sample`). |
| `src/core/evidence_guard.py` | Validates and renders SLM summaries from verbatim tool-result quotes. A tool result counts as a failure only when the tool reports one: it starts with `[ERROR]` (MCP servers), a tool-manager or argument-validation error prefix, or it is a Python result whose error field is not `None`, or a reader result whose header reports a failed page load. Words such as "error" or "500" inside page text or program output do not make a result a failure. |
| `src/core/tool_executor.py` | Executes the agent's tool calls |
| `src/core/tool_result_processor.py` | Enforces bounded tool-result text (`bound_tool_result`) |
| `src/llm/providers/openai_client.py` | Main-model OpenAI-compatible client and native budget behavior |
| `src/config/settings.py` | Tool configuration and MCP registration |
| `src/utils/parsing_utils.py` | Parses model tool calls. Rewrites a call that names a listed tool on the wrong server to that tool's server (logged as `Corrected server_name for tool …`). Unknown tool names and tools offered by more than one server are left unchanged. |

All relative source paths in this guide start from `agent/apps/miroflow-agent/` unless otherwise noted.

## 2. Runtime algorithm

### 2.1 Threshold and eligible checkpoints

At supported checkpoints, the compactor estimates input-context size. In the evaluated configuration, **SLM summarization becomes eligible at approximately 4,200 tokens**. `count(history) < threshold` returns without compaction. The threshold is a size trigger, **not** “compact after turn N.” Other guards determine whether to launch and whether a candidate is safe to commit.

Original comparison settings:

| Control | Frozen value |
|---|---:|
| Agent context setting | 8,192 tokens |
| Main generation reserve / cap | 2,048 tokens |
| SLM trigger | 4,200 estimated tokens |
| SLM summary target | 768 tokens |
| Hard input limit | 7,800 tokens |
| Tool-result guard | 1,500 tokens |
| Maximum main-agent turns | 10 |

The original `off` mode also used a 5,752-token input budget. Actual knobs are distributed between the orchestrator, compactor, client configuration, and benchmark launchers; inspect the checked-out branch rather than assuming a particular environment-variable name.

### 2.2 What is summarized

The SLM receives a snapshot of the current agent message history, containing the original user task, prior assistant messages, tool calls, bounded tool results, and potentially earlier compacted summaries. The main-model system prompt is managed separately and injected by `openai_client.py` when constructing inference requests.

Compaction does not modify the system prompt. Instead, it replaces accumulated historical messages with an SLM-generated summary while retaining the original user task.

Tool results may have already been truncated by `bound_tool_result()` before they enter the model's history. Compaction cannot recover evidence absent from that history.

### 2.3 Synchronous mode

`compact_sync(history, turn, version)`:

1. Returns unchanged if below the threshold
2. Deep-copies the current history for summarization
3. Awaits the SLM summarizer, blocking the agent
4. Builds `[original_user_task, user_role_summary_message]`
5. Rejects candidates that fail minimum-savings or context-limit checks
6. Commits the shorter candidate and logs timing/token metadata

### 2.4 Asynchronous mode

The compactor tracks a single `pending` snapshot and associated task. `launch(history, turn, version)` saves the snapshot and starts the SLM work. The main agent completes **one more full-context turn**. At the following checkpoint, `commit_after_extra_turn(history, turn, version)` attempts to merge.

The SLM request only runs while the agent is awaiting something, so `async` and `truly_async` use the non-blocking main-model client (`base_client.py` forces `llm.async_client=true` in both modes). The SLM then runs during main-model generation as well as tool calls. With the blocking client it could run only during tool calls, and `merge_wait_ms` approached the full SLM latency.

The merge logic, as source-reviewed:

```python
pending = self.pending
if pending is None or turn != pending['launch_after_turn'] + 1:
    return history, None

delta = copy.deepcopy(history[pending['boundary']:])
if history[:pending['boundary']] != pending['snapshot'] or not delta:
    pending['task'].cancel()
    return history, None

result = await asyncio.wait_for(pending['task'], timeout=self.timeout)
candidate = [
    copy.deepcopy(history[0]),
    {'role': 'user', 'content': MARKER + '\n' + result['summary']},
    *delta,
]
```

The candidate is checked for minimum token savings before it is accepted. The current implementation also enforces `after + output_reserve <= hard_limit` within `commit_after_extra_turn()`, ensuring that an oversized compacted candidate is rejected before it replaces the active history.

This additional asynchronous commit safeguard was introduced after the frozen November 26 evaluation. The original benchmark implementation relied on the surrounding orchestrator-level context-budget checks.

**Important invariants:**

- A modified snapshot prefix causes a discard rather than an unsafe positional merge
- New messages in `delta` are deep-copied and preserved in order
- Failed summarization or a rejected candidate returns the original working history
- Event `snapshot_version` records which snapshot was summarized; do not assume the integer alone enforces stale-merge rejection. The observed guard compares the actual saved prefix
- The source-level checks do **not** prove semantic completeness of the summary

## 3. Failure and lifecycle handling

### Observed event types

| JSONL event | Meaning |
|---|---|
| `slm_launch` | Compaction task was started or submitted |
| `slm_committed` | Summary passed checks and replaced the working history |
| `slm_failed` | Summarization or commit attempt raised an error |
| `slm_launch_skipped` | A guard blocked the attempt before launch |
| `slm_discarded` | A launched summary was not accepted (supported by implementation paths) |
| `slm_terminal_discarded` | An uncommitted pending compaction task is discarded during shutdown; records cancellation status |

Relevant `slm_committed` fields include `run_id`, `turn`, `snapshot_version`, `snapshot_tokens`, `before_tokens`, `after_tokens`, `slm_latency_ms`, `merge_wait_ms`, `delta_messages`, `slm_usage`, and `validation`.

The source-reviewed `shutdown()` cancels an unfinished pending task and clears the reference. The **frozen evaluation did not emit a dedicated terminal event** for completed-but-uncommitted or canceled pending work. Consequently, five launches from the final agent turn remain historically **unmatched**, not provably canceled.

JSON-format failures and truncated structured SLM responses were observed. The compactor fails closed rather than treating those as successful summaries.

### Post-evaluation lifecycle improvements

The current implementation includes three post-evaluation improvements: a pre-commit asynchronous hard-limit check, suppression of SLM launches after the final permitted agent turn, and explicit terminal-discard telemetry during shutdown.

The repository also includes six offline regression tests against the production compactor, covering delta preservation, unsafe merge rejection, hard-limit rejection, and shutdown behavior.

These improvements and tests were added after the November 26, 2026 evaluation. The original five unmatched terminal launches remain historical observations and cannot be retrospectively classified using the new instrumentation.

## 4. Setup and runbook

### 4.1 Check repository provenance

```bash
git branch --show-current
git status --short
git log -1 --oneline
```

The final release source (originally developed on `cse597-final-submission`) contains both the original asynchronous compaction implementation and subsequent safety, lifecycle, testing, and documentation improvements. It should therefore not be treated as an exact snapshot of the code used during the frozen November 26 benchmark.

The original measurements remain documented in `evaluation/closeout/`. Any new experiment should record its exact Git commit, configuration, dataset selection, and model deployment details.

See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the documented experimental configuration and reproduction limitations.

### 4.2 Activate the installed MiroFlow environment

On the university machine, an existing deployment used:

```bash
cd /absolute/path/to/public-checkout/agent/apps/miroflow-agent
source .venv/bin/activate
```

This path is **machine-specific**, not a portable installation requirement. Set up dependencies according to the MiroFlow environment and launcher files checked into your repository.

### 4.3 Confirm local inference endpoints

```bash
curl -fsS http://127.0.0.1:61002/v1/models
curl -fsS http://127.0.0.1:61003/v1/models
```

These commands assume the servers are already running and expose `/v1/models`; adjust if your local server does not implement that route. The endpoints do not install, download, or launch the models.

### 4.4 Review evaluated configuration

From the MiroFlow app directory:

The `run_cse597_reproduction.sh` launcher provides a configuration-aligned reproduction of the documented 10-task, 10-turn GAIA experiment. It supports the `off`, `native`, `sync`, `async` and `truly_async` compaction modes. `MIRO_MAX_TURNS` sets the main-agent turn budget (default 10, the historical value). `MIRO_SEARCH_TO_DOCUMENT_GUIDANCE=1` adds prompt guidance to open sources with `scrape_website` instead of repeating searches (off by default).

The script requires the original GAIA subset through `GAIA_DATA_DIR`, the configured MCP tool credentials, and running main-model and SLM inference endpoints.

A new execution does not constitute an exact reproduction of the November 26 results unless the original dataset, model artifacts, source revision, and deployment environment are also matched. Later diagnostic modifications are excluded through the configured feature flags.

Use the checked-in GAIA launcher to reproduce the appropriate mode; **do not mix the later 12K context/native-policy/retrieval/finalization experiments into the frozen 8K comparison**. Set API credentials through environment variables, not Git-tracked files. The Serper search tool requires `SERPER_API_KEY`; local model endpoint credentials depend on its deployment.

### 4.5 Post-process existing traces (no GPU required)

From the checked-in `evaluation/closeout/` directory, if available:

```bash
python -B audit_compaction.py /path/to/context_traces \
  --output compaction_audit.json

python -B analyze_lifecycle.py /path/to/context_traces \
  --output lifecycle_report.json --csv matched_commits.csv
```

The lifecycle analyzer pairs known commits with launches using run/snapshot identifiers. Failure matching may be inferred only when the pending candidate is unique. Unknown terminal states must remain unknown.

### 4.6 Controlled timing and standalone retention

```bash
python -B bench_overlap.py --warmup 1 --trials 3 \
  --output overlap_trials.csv

python -B fact_retention_probe.py --cases 20 \
  --output fact_retention.json
```

The timing script compares identical model-specific inputs under sequential and concurrent HTTP request submission, **not** the entire MiroFlow agent. The retention probe plants and checks exact facts in synthetic history text; it **does not execute the production merge**.

GPU sampling during short experiments:

```bash
nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,memory.free,power.draw \
  --format=csv -lms 500 > gpu_samples.csv
```

## 5. Measurements and interpretation

### Event timing

- **SLM latency:** time spent satisfying the summarization request
- **Merge wait:** measured time from the async merge checkpoint until a usable summary is available and the commit attempt completes; sync blocks directly on summarization
- **Hidden-latency proxy:** per successful commit, `clamp(1 - merge_wait_ms / slm_latency_ms, 0, 1)`. This is not a CUDA concurrency measurement
- **Context reduction:** `100 × (before_tokens - after_tokens) / before_tokens`, with both counts measured at the commit point

### Final observations

- GAIA: mean merge wait 6,072.97 ms (sync) versus 2,439.86 ms (async), a **59.8% lower descriptive average** across unequal trajectories
- Fixed scheduling: 10,545.56 ms versus 9,296.98 ms mean wall time, **11.84% improvement** across three paired trials
- Standalone synthetic retention: **100 of 100** planted exact facts
- GPU: 125 samples, **54.58% mean utilization**, **10,967 MiB used**, **133.66 W mean power**

Keep the uncontrolled GAIA observations, controlled HTTP scheduling results, and synthetic fact-retention proxy **separate** in publications and presentations.

## 6. Minimal validation and repository hygiene

Offline tests and syntax checks (no model servers or GPU needed):
```bash
# From the repository root
cd agent/apps/miroflow-agent

# Offline regression tests (no model servers needed)
uv run --no-sync python -m pytest \
  tests/test_context_compactor.py \
  tests/test_repeated_compaction.py \
  tests/test_evidence_only_renderer.py \
  tests/test_multicompaction_provenance.py \
  tests/test_targeted_compactor_budget.py \
  tests/test_targeted_evidence_preservation.py \
  tests/test_truly_async.py \
  tests/test_tool_server_name_fix.py \
  tests/test_finalization.py \
  tests/test_tool_error_detection.py \
  -q -o addopts=

# Syntax validation
python -m py_compile \
  src/core/context_compactor.py \
  src/core/orchestrator.py \
  src/core/answer_generator.py \
  src/core/finalization.py \
  inference/miro_server.py

# Reproduction launcher syntax
bash -n run_cse597_reproduction.sh
```

## 7. Known limitations

- Low GAIA accuracy and output-format failure are properties of the tested overall agent, not evidence that context compaction alone caused failures
- Tool-result clipping can remove evidence before summarization begins
- The async merge is position-based and protects itself with saved-prefix equality; this was source-reviewed, not formally proved
- Fixed-compute concurrency showed per-request slowdowns from shared-GPU contention
- GPU telemetry is coarse and aggregate; CUDA-kernel overlap was not profiled
- Exactly three fixed-workload pairs and ten tasks per GAIA mode limit broader claims

## December 2026 consolidated Method B integration and report provenance

PR #17 (historical private PR) merged the corrected evidence-key field matcher with the structural tool-error detector and optional robust finalization on December 18, 2026 (merge commit `4c0c913`). The user verified the integration locally with **122 passing pytest tests** and seven deprecation warnings. This establishes regression compatibility, **not** a measured GAIA accuracy improvement.

The prior 12-task paired Method B study used the **older** commit `6880ee24`, with official Pass@1 of sync 1/12 and async 2/12. One async success involved reading a public GAIA answer key. See [GAIA12_METHOD_B_ACCURACY_RESULTS.md](GAIA12_METHOD_B_ACCURACY_RESULTS.md). A later four-task post-merge run enabled `MIRO_FINALIZATION_MODE=robust`; only the first two failed sync tasks have been diagnosed so far in the available partial trace. See [POSTMERGE_ACCURACY_AND_HANDOFF.md](POSTMERGE_ACCURACY_AND_HANDOFF.md).

The retrieval loop and repeated 2,048-token generation truncation are observed, unresolved agent-execution bottlenecks; proposed repairs are in the handoff, not yet implemented or measured in the documented runs. Preserve exact commit and flags for each result.


## December 18, 2026 engineering follow-up (offline-tested; GAIA-unvalidated)

The isolated branch `fix/retrieval-truncation-recovery` contains source changes and offline tests for two post-merge execution failures. See [RETRIEVAL_AND_TRUNCATION_RECOVERY.md](RETRIEVAL_AND_TRUNCATION_RECOVERY.md) for the exact observed traces, implementation scope and test commands.

- Google search duplicates are preflighted using the existing orchestrator duplicate-query cache, rejected before executing a tool batch, and followed by one-shot corrective model feedback not committed as source evidence. Exhausting the rollback threshold stops the loop rather than executing a known duplicate. Other tool types retain their historical duplicate behavior.
- In robust finalization only, `finish_reason=length` selects a concise no-tools, boxed-answer recovery prompt on the next attempt; retry counts and the 2,048-token configured output budget are unchanged. The second main-agent truncation recovery now uses a distinct concise prompt.
- The OpenAI client logging displays the actual request output budget instead of incorrectly calling 1,024 tokens the server limit.
- **Offline tests:** user reports the entire pytest suite passing after correcting a test expectation involving an unexecuted, zero-count `defaultdict(int)` key (fix commit `a069852`). The preceding run was 133 passed, 1 failed, 7 warnings; the user did not supply an exact count for the final passing run. Syntax validation passed on the preceding run. These results validate the offline regression suite, not live retrieval or GAIA accuracy. Frozen studies remain attributed to their original commits.


## Optional inference prefix reuse

See [prefix-cache integration](PREFIX_CACHE_INTEGRATION.md) for server startup, request overrides, supported versions and memory limits. Keep MIRO_PREFIX_CACHE=0 for historical cache-disabled studies. See the [evaluation index](EVALUATION_INDEX.md) for the later experiments; the original configuration in this guide is not a universal default.
