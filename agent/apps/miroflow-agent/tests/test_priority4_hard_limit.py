"""Offline Priority 4 fault-injection tests. No GPU or network required."""

import copy
import json
from pathlib import Path

import pytest

from src.core.context_compactor import AsyncSLMCompactor


class Recorder:
    task_id = "priority4-hard-limit"
    run_id = "priority4-offline"

    def tokens(self, value):
        return len(str(value))

    def effective(self, history):
        return history


@pytest.fixture
def compactor(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("MIRO_ASYNC_SLM_TRIGGER_TOKENS", "1")
    monkeypatch.setenv("MIRO_ASYNC_SLM_HARD_INPUT_LIMIT", "150")
    monkeypatch.setenv("MIRO_ASYNC_SLM_OUTPUT_RESERVE", "30")
    return AsyncSLMCompactor(Recorder())


def events(tmp_path):
    file = tmp_path / "async_slm" / Recorder.task_id / "compaction_events.jsonl"
    return [json.loads(line) for line in file.read_text().splitlines()]


@pytest.mark.asyncio
async def test_repeated_sync_failures_preserve_history_and_ledger(compactor, tmp_path):
    original = [
        {"role": "user", "content": "Find SHIP-4172"},
        {"role": "user", "content": "Authoritative tool result: SHIP-4172"},
    ]
    assert compactor.count(original) + compactor.output_reserve <= compactor.hard_limit
    compactor.trusted_evidence = [{"quote": "SHIP-4172", "key": "source1"}]
    original_ledger = copy.deepcopy(compactor.trusted_evidence)

    async def failed_summary(_snapshot):
        raise ValueError("invalid SLM JSON")

    compactor._summarize = failed_summary
    for turn in range(1, 4):
        before = copy.deepcopy(original)
        unchanged, commit = await compactor.compact_sync(original, turn, turn)
        assert commit is None
        assert unchanged == before == original
        assert compactor.trusted_evidence == original_ledger

    assert [event["event"] for event in events(tmp_path)] == [
        "slm_launch", "slm_failed",
        "slm_launch", "slm_failed",
        "slm_launch", "slm_failed",
    ]


@pytest.mark.asyncio
async def test_repeated_failures_then_hard_limit_preflight(compactor, tmp_path):
    original = [{"role": "user", "content": "Task: " + "x" * 30}]
    async def failed_summary(_snapshot):
        raise ConnectionError("SLM unavailable")
    compactor._summarize = failed_summary

    history = copy.deepcopy(original)
    for turn in range(1, 4):
        history, commit = await compactor.compact_sync(history, turn, turn)
        assert commit is None
        history.append({"role": "user", "content": "evidence " + "y" * 9})

    # The guard must classify the history as unsafe without dropping evidence.
    assert compactor.exceeds_hard_limit(history) == (
        compactor.count(history) + compactor.output_reserve > compactor.hard_limit
    )
    if not compactor.exceeds_hard_limit(history):
        history.append({"role": "user", "content": "z" * 150})
    assert compactor.exceeds_hard_limit(history)
    assert original[0] == history[0]


def test_boundary_is_strict_and_non_destructive(compactor):
    # Below limit and exactly at limit should be allowed, above rejected.
    compactor.threshold = 1
    compactor.hard_limit = 150
    compactor.output_reserve = 30
    history = [{"role": "user", "content": "x" * 110}]
    cost = compactor.count(history)
    compactor.hard_limit = cost + compactor.output_reserve
    assert not compactor.exceeds_hard_limit(history)
    before = copy.deepcopy(history)
    compactor.hard_limit -= 1
    assert compactor.exceeds_hard_limit(history)
    assert history == before


@pytest.mark.asyncio
async def test_async_launch_skip_does_not_start_slm(compactor, tmp_path):
    history = [{"role": "user", "content": "x" * 160}]
    assert compactor.exceeds_hard_limit(history)
    assert compactor.launch(history, turn=1, version=1) is False
    assert compactor.pending is None
    assert events(tmp_path)[-1]["reason"] == "hard_input_limit"
