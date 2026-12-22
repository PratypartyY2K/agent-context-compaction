# Architecture and Execution Flow

This document describes the **source files and control flow actually discussed and reviewed for the CSE 597 implementation**. Mermaid diagrams are editable, render in GitHub Markdown, and do not depend on the earlier generated infographic.

All `src/...` paths below are relative to `agent/apps/miroflow-agent/` in the GitHub repository.

## 1. System architecture

```mermaid
flowchart LR
    subgraph ENTRY["Entrypoint and configuration"]
        RUN["GAIA runner / MiroFlow entrypoint"]
        CFG["src/config/settings.py<br/>agent, MCP tools, endpoints"]
    end

    subgraph AGENT["agent/apps/miroflow-agent"]
        ORCH["src/core/orchestrator.py<br/>main agent loop"]
        ANSWER["src/core/answer_generator.py<br/>final response"]
        TOOL_EXEC["src/core/tool_executor.py<br/>tool dispatch"]
        TOOL_BOUND["src/core/tool_result_processor.py<br/>bounded tool results"]
        CLIENT["src/llm/providers/openai_client.py<br/>main-model client"]
        COMP["src/core/context_compactor.py<br/>threshold, snapshot, SLM, merge"]
    end

    subgraph SERVICES["Local services on one RTX A4500"]
        MAIN["MiroThinker-v1.0-8B<br/>OpenAI-compatible :61002"]
        SLM["Qwen2.5-1.5B<br/>OpenAI-compatible :61003"]
        TOOLS["MCP tools<br/>Google Search / reader / configured tools"]
    end

    subgraph OUTPUTS["Evaluation artifacts"]
        EVENTS["JSONL events and task traces"]
        ANALYSIS["Lifecycle, timing,<br/>fact-retention, GPU analysis"]
    end

    RUN --> ORCH
    CFG --> ORCH
    ORCH -->|model request| CLIENT --> MAIN
    MAIN -->|assistant output| CLIENT --> ORCH
    ORCH -->|tool call| TOOL_EXEC --> TOOLS
    TOOLS -->|tool result| TOOL_BOUND --> ORCH
    ORCH -->|eligible history snapshot| COMP
    COMP -->|summarization request| SLM
    SLM -->|structured summary| COMP
    COMP -->|sync replacement or async merge| ORCH
    ORCH --> ANSWER
    ORCH --> EVENTS
    COMP --> EVENTS
    EVENTS --> ANALYSIS

    classDef focal fill:#e8f2ff,stroke:#3767ab,stroke-width:2px,color:#173963
    class ORCH,COMP focal
```

[Editable diagram source](diagrams/architecture.mmd)

**Interpretation:** `orchestrator.py` owns the tool-using agent's turn loop. The main model is accessed through `openai_client.py`; tool calls return through the tool integration and bounded-result path. `context_compactor.py` is invoked at eligible checkpoints and interacts with the separate Qwen SLM service. The compactor does **not** replace the inference servers or tool pipeline.

The endpoint ports were deployment-specific choices in the experiments. The main and SLM servers share a physical GPU but are separate processes.

## 2. Responsibilities by file

| File | Core function in the system |
|---|---|
| `src/core/orchestrator.py` | Dispatches agent turns, tool interactions, compaction triggers and checkpoints, main-agent termination. |
| `src/core/context_compactor.py` | Tracks threshold and pending SLM task; implements `launch()`, `compact_sync()`, `commit_after_extra_turn()`, and `shutdown()`. |
| `src/core/tool_executor.py` | Executes requested tools, handles tool-related errors and orchestration handoff. |
| `src/core/tool_result_processor.py` | Bounds tool-result messages before they enter the model history. |
| `src/core/answer_generator.py` | Final response generation; separate from the compaction pipeline. |
| `src/llm/providers/openai_client.py` | Sends requests to the main-model endpoint and implements the original native context-budget policy. |
| `src/config/settings.py` | Loads tool integrations and configuration, including available MCP services. |
| `evaluation/closeout/*.py` | Offline event audits, lifecycle analysis, fixed-workload overlap test, standalone retention test; not part of agent inference. |

File roles are based on the project's reviewed code and benchmark discussion. The repository may include additional upstream MiroFlow modules and local launch scripts; they are deliberately omitted from the **core compaction** dependency diagram rather than guessed.

## 3. Context composition

The key design decision is **summarize the historical conversation**, not just tool output. The selected history snapshot can include the task, assistant reasoning and tool calls, tool responses, and earlier compaction summaries. The original system message remains distinct from the new SLM summary.

### Synchronous mode

```text
Synchronous compaction:

Before:
[original user task, assistant turns, tool calls, tool results]

After:
[original user task, SLM summary]

Effective LLM input:
[system prompt, original user task, SLM summary]
```

The agent waits for compaction before proceeding. A failed summary or a candidate not satisfying safety conditions is not committed.

### Asynchronous mode

```text
Asynchronous compaction:

Snapshot:
[original user task, previous assistant/tool messages]

While the SLM summarizes the snapshot:
[one additional assistant/tool turn] -> delta

After merge:
[original user task, SLM summary, *delta]

Effective LLM input:
[system prompt, original user task, SLM summary, *delta]
```

`delta` is copied from `history[pending['boundary']:]`, and `history[:pending['boundary']]` must equal the saved `pending['snapshot']`. This check protects against merging a summary into a history that was rolled back or otherwise rewritten.

The system prompt is managed separately by `openai_client.py` and injected into each main-model request. The compactor replaces the historical portion of `message_history` while retaining the original task. In asynchronous mode, messages generated after the snapshot are additionally preserved in their original order.

**This is a replacement, not an appended summary alongside the full old history.** The old historical messages are removed from the new working context, while the async post-snapshot delta is preserved.

## 4. Asynchronous lifecycle sequence

```mermaid
sequenceDiagram
    autonumber
    participant O as Orchestrator
    participant C as Context Compactor
    participant S as SLM Server
    participant M as Main LLM
    participant T as MCP Tools

    Note over O,C: Token threshold reached
    O->>C: Launch compaction with current history
    C->>C: Save history snapshot and boundary
    C->>S: Start asynchronous summary request
    Note over O,S: SLM request is pending while the agent continues
    O->>M: Run one extra turn with original history
    M-->>O: Agent response
    opt Tool calls requested
        O->>T: Execute tool calls
        T-->>O: Return bounded tool results
    end
    O->>C: Commit after extra turn
    C->>C: Check snapshot prefix and collect new messages
    alt Snapshot changed or no new messages
        C-->>O: Preserve original history
    else Snapshot valid with new messages
        C->>C: Await pending summary task if needed
        S-->>C: Return summary result
        alt Summary valid and token checks pass
            C->>C: Combine original task and summary and new messages
            C-->>O: Return compacted working history
        else Failed summary or rejected candidate
            C-->>O: Preserve original history
        end
    end
    Note over O,C: Shutdown may discard an uncommitted pending summary
```

[Editable sequence diagram](diagrams/async_lifecycle.mmd)

The sequence diagram shows **logical overlap of outstanding requests and agent continuation**. It does not assert that CUDA kernels run simultaneously. Tool calls happen through the orchestrator's tool-execution machinery; the model does not directly call MCP servers as shown in the simplified sequence diagram.

## 5. Decision flow, thresholds, and safety

```mermaid
flowchart TD
    A["Compaction checkpoint"] --> B{"mode?"}
    B -->|off| N["No SLM compaction"]
    B -->|native| I["Existing MiroFlow history / budget policy"]
    B -->|sync| S{"estimated tokens >= threshold?"}
    B -->|async| Y{"eligible and no pending compaction?"}

    S -->|No| N
    S -->|Yes| Z["Summarize snapshot and wait for SLM"]
    Z --> Z1{"Valid summary, sufficient savings, and within limit?"}
    Z1 -->|No| KEEP["Keep original context"]
    Z1 -->|Yes| S_COMMIT["New history = original task + summary"]

    Y -->|No| N
    Y -->|Yes| LAUNCH["Snapshot history and launch SLM task"]
    LAUNCH --> TURN["Main model executes one extra full-context turn"]
    TURN --> PREFIX{"Snapshot prefix unchanged and delta nonempty?"}
    PREFIX -->|No| KEEP
    PREFIX -->|Yes| WAIT["Await pending summary at checkpoint"]
    WAIT --> TEST{"Valid summary and enough token savings?"}
    TEST -->|No| KEEP
    TEST -->|Yes| LIMIT{"Async hard-limit safeguard passes?"}
    LIMIT -->|No| KEEP
    LIMIT -->|Yes| A_COMMIT["New history = original task + summary + delta"]

    S_COMMIT --> NEXT["Continue agent with new context"]
    A_COMMIT --> NEXT
    KEEP --> NEXT

    classDef focus fill:#e8f2ff,stroke:#3767ab,stroke-width:2px,color:#173963
    class S_COMMIT,A_COMMIT focus

```

[Editable flowchart source](diagrams/merge_flow.mmd)

**Implementation version and experimental provenance:** The current `cse597-final-submission` branch includes post-evaluation improvements to the original asynchronous compaction implementation. These include a hard-context-limit check before committing a compacted summary, suppression of unnecessary SLM launches after the final permitted agent turn, and explicit shutdown telemetry for pending compaction tasks.

These improvements were introduced after the November 26, 2026 GAIA evaluation. Consequently, the reported benchmark results describe the earlier implementation and must not be interpreted as measurements of every subsequent code change. The original experimental measurements remain unchanged.

## 6. Lifecycle and telemetry

For each successful commit, telemetry includes the snapshot version, input/output token counts, SLM duration, merge wait, and size of the preserved delta. Important events include `slm_launch`, `slm_committed`, `slm_failed`, `slm_launch_skipped`, and discard paths.

The historical event audit recorded **126 launches, 115 commits, six failures, and five unmatched terminal launches**, plus three pre-launch skips. Unmatched does not mean failed or canceled; they lacked a logged final disposition in the frozen run.

## 7. Design tradeoffs and limits

1. **Blocking vs. contention:** Sync waits for SLM completion. Async can hide some of this delay but adds work while both model servers compete for one GPU.
2. **History compression vs. evidence loss:** Summaries are shorter, but can omit important information; tool-result guards can truncate material before compaction.
3. **Safe delayed merge:** The prefix-equality guard prevents known unsafe positional merges. The repository now includes six offline regression tests targeting the production `src/core/context_compactor.py` implementation. These cover delta preservation, changed-prefix rejection, empty-delta rejection, hard-limit rejection, and shutdown behavior. These tests do not establish complete semantic correctness or replace an end-to-end agent evaluation.
4. **Research interpretation:** The 11.84% wall-time improvement comes from a controlled *HTTP request-scheduling* microbenchmark; the 59.8% lower blocking time is an exploratory GAIA observation across different agent trajectories.
5. **Task completion:** Better scheduling does not guarantee better GAIA answers, and a model-only 100/100 synthetic retention result does not prove all real task facts survive compaction.
