"""Offline repeated-compaction regression tests for the production MiroFlow code.

These tests use deterministic SLM stubs. They exercise the real production
AsyncSLMCompactor state transitions and real evidence_guard validation logic,
without starting model servers, changing production code, or requiring a GPU.

From agent/apps/miroflow-agent:
    python -m pytest tests/test_repeated_compaction.py -q -o addopts=
"""

import copy
import importlib.util
import json
from pathlib import Path

import pytest

CORE_DIR = Path(__file__).resolve().parents[1] / "src" / "core"


def _load_production_module(name, filename):
    spec = importlib.util.spec_from_file_location(name, CORE_DIR / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


compactor_module = _load_production_module(
    "repeated_compaction_production", "context_compactor.py"
)
evidence_guard = _load_production_module(
    "repeated_compaction_evidence_guard", "evidence_guard.py"
)
AsyncSLMCompactor = compactor_module.AsyncSLMCompactor
ContextRecorder = compactor_module.ContextRecorder
MARKER = compactor_module.MARKER


class FakeLLMClient:
    keep_tool_result = -1

    def _remove_tool_result_from_messages(self, messages, keep):
        return messages


@pytest.fixture
def compactor(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    # Force small synthetic histories to be eligible. The deliberately relaxed
    # savings check applies only to these transition tests, not experiment runs.
    monkeypatch.setenv("MIRO_ASYNC_SLM_TRIGGER_TOKENS", "1")
    monkeypatch.setenv("MIRO_ASYNC_SLM_HARD_INPUT_LIMIT", "100000")
    monkeypatch.setenv("MIRO_ASYNC_SLM_OUTPUT_RESERVE", "100")
    monkeypatch.setenv("MIRO_ASYNC_SLM_MIN_SAVING_TOKENS", "-100000")
    recorder = ContextRecorder("repeated-compaction-offline", FakeLLMClient(), "System")
    return AsyncSLMCompactor(recorder)


def _original_history():
    return [
        {"role": "user", "content": "Find the approved shipment and report its ID."},
        {"role": "assistant", "content": "Searching the ledger."},
        {"role": "user", "content": "Tool result: ShipmentID=SHIP-4172; approver=Hale."},
    ]


def _stub_result(summary):
    return {
        "summary": summary,
        "validation": {"policy": "deterministic-offline-stub"},
        "latency_ms": 1.0,
        "usage": {"prompt_tokens": 10, "completion_tokens": 6},
        "model": "stub-slm",
    }


def _events(compactor, tmp_path):
    path = (
        tmp_path
        / "async_slm"
        / compactor.rec.task_id
        / "compaction_events.jsonl"
    )
    return [json.loads(line) for line in path.read_text().splitlines()]


@pytest.mark.asyncio
async def test_two_sync_commits_recompact_previous_summary(compactor, tmp_path):
    """The second sync snapshot must consume the first committed summary."""
    snapshots = []

    async def fake_summarize(snapshot):
        snapshots.append(copy.deepcopy(snapshot))
        return _stub_result(f"SYNC_PASS_{len(snapshots)}: SHIP-4172")

    compactor._summarize = fake_summarize
    original = _original_history()
    original_copy = copy.deepcopy(original)

    first, first_commit = await compactor.compact_sync(original, turn=1, version=1)
    assert first_commit is not None and first_commit["event"] == "slm_committed"
    assert snapshots[0] == original
    assert original == original_copy  # No in-place rewrite of caller history.
    assert len(first) == 2
    assert first[1]["content"] == f"{MARKER}\nSYNC_PASS_1: SHIP-4172"

    later = {"role": "user", "content": "Tool result: amendment A-90 supersedes draft."}
    second_input = first + [later]
    second, second_commit = await compactor.compact_sync(
        second_input, turn=2, version=2
    )

    assert second_commit is not None and second_commit["event"] == "slm_committed"
    assert snapshots[1] == second_input
    assert snapshots[1][1] == first[1]  # Prior summary was consumed.
    assert snapshots[1][2] == later
    assert all("approver=Hale" not in str(m) for m in snapshots[1])
    assert second == [original[0], {"role": "user", "content": f"{MARKER}\nSYNC_PASS_2: SHIP-4172"}]
    assert second_input == first + [later]
    assert [e["event"] for e in _events(compactor, tmp_path)] == [
        "slm_launch", "slm_committed", "slm_launch", "slm_committed"
    ]


@pytest.mark.asyncio
async def test_two_async_commits_recompact_summary_and_preserve_each_delta(compactor, tmp_path):
    """Two complete async launch/extra-turn/merge cycles preserve each delta once."""
    snapshots = []

    async def fake_summarize(snapshot):
        snapshots.append(copy.deepcopy(snapshot))
        return _stub_result(f"ASYNC_PASS_{len(snapshots)}: SHIP-4172")

    compactor._summarize = fake_summarize
    original = _original_history()
    original_copy = copy.deepcopy(original)

    assert compactor.launch(original, turn=1, version=1)
    first_delta = [
        {"role": "assistant", "content": "Checking the first amendment."},
        {"role": "user", "content": "Tool result: amendment AMEND-51 is pending."},
    ]
    first, first_commit = await compactor.commit_after_extra_turn(
        original + first_delta, turn=2, version=2
    )

    assert first_commit is not None and first_commit["event"] == "slm_committed"
    assert first_commit["delta_messages"] == len(first_delta)
    assert snapshots[0] == original
    assert first[0] == original[0]
    assert first[1]["content"] == f"{MARKER}\nASYNC_PASS_1: SHIP-4172"
    assert first[2:] == first_delta
    assert compactor.pending is None

    assert compactor.launch(first, turn=3, version=3)
    second_delta = [
        {"role": "assistant", "content": "Checking the revised approval."},
        {"role": "user", "content": "Tool result: amendment AMEND-62 was approved."},
    ]
    second, second_commit = await compactor.commit_after_extra_turn(
        first + second_delta, turn=4, version=4
    )

    assert second_commit is not None and second_commit["event"] == "slm_committed"
    assert second_commit["delta_messages"] == len(second_delta)
    assert snapshots[1] == first  # Includes old summary AND previous delta.
    assert snapshots[1][1]["content"].startswith(f"{MARKER}\nASYNC_PASS_1")
    assert snapshots[1][2:] == first_delta
    assert second[0] == original[0]
    assert second[1]["content"] == f"{MARKER}\nASYNC_PASS_2: SHIP-4172"
    assert second[2:] == second_delta  # Not duplicated or reordered.
    assert not any("AMEND-51" in str(m) for m in second)
    assert original == original_copy
    assert compactor.pending is None
    assert [e["event"] for e in _events(compactor, tmp_path)] == [
        "slm_launch", "slm_committed", "slm_launch", "slm_committed"
    ]


def test_prior_summary_cannot_be_cited_as_fresh_tool_evidence():
    """Characterize current validator policy; do not 'fix' it in this test.

    A fact available only in a previous SLM summary is visible in the prompt,
    but that summary is excluded as an eligible tool-evidence quotation.
    """
    old_fact = "ShipmentID=SHIP-4172"
    snapshot = [
        {"role": "user", "content": "Find the approved shipment."},
        {"role": "user", "content": f"{MARKER}\nEarlier tool observation: {old_fact}"},
        {"role": "user", "content": "Tool result: BatchID=BATCH-7788; status=ready."},
    ]

    assert old_fact in evidence_guard.build_prompt(snapshot)
    observed_tools = evidence_guard.tool_results(snapshot)
    assert 1 not in observed_tools  # The previous SLM summary is not a tool.
    assert 2 in observed_tools

    attempted_quote = json.dumps(
        {
            "tool_observations": [
                {"source_message_index": 1, "quote": old_fact}
            ],
            "unverified_claims": [],
            "remaining_work": [],
        }
    )
    rendered, validation = evidence_guard.validate_and_render(
        attempted_quote, snapshot
    )

    assert validation["rejected_tool_quotes"] == 1
    assert old_fact not in rendered
    assert "BATCH-7788" in rendered  # Legitimate newer tool fallback.
    assert validation["accepted_tool_quotes"] == 1

