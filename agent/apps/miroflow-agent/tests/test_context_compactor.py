"""Offline tests for the actual MiroFlow compactor, not async_slm_bundle.

Run from agent/apps/miroflow-agent:
    uv run --no-sync python -m pytest tests/test_context_compactor.py -q -o addopts=
"""

import asyncio
import json
import importlib.util
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "core"
    / "context_compactor.py"
)


spec = importlib.util.spec_from_file_location(
    "production_context_compactor",
    MODULE_PATH,
)

assert spec is not None and spec.loader is not None

module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

AsyncSLMCompactor = module.AsyncSLMCompactor
ContextRecorder = module.ContextRecorder
MARKER = module.MARKER

class FakeLLMClient:
    keep_tool_result = -1

    def _remove_tool_result_from_messages(self, messages, keep):
        return messages


@pytest.fixture
def compactor(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("MIRO_ASYNC_SLM_TRIGGER_TOKENS", "1")
    monkeypatch.setenv("MIRO_ASYNC_SLM_HARD_INPUT_LIMIT", "100000")
    monkeypatch.setenv("MIRO_ASYNC_SLM_OUTPUT_RESERVE", "100")
    monkeypatch.setenv("MIRO_ASYNC_SLM_MIN_SAVING_TOKENS", "-100000")
    rec = ContextRecorder("offline-test", FakeLLMClient(), "Test system prompt")
    return AsyncSLMCompactor(rec)


def history():
    return [
        {"role": "user", "content": "Find the source."},
        {"role": "assistant", "content": "Calling search."},
        {"role": "user", "content": "Tool result: example.org"},
    ]


def events(compactor, tmp_path):
    event_file = tmp_path / "async_slm" / compactor.rec.task_id / "compaction_events.jsonl"
    return [json.loads(line) for line in event_file.read_text().splitlines()]


async def summary_stub(snapshot):
    return {
        "summary": "Search observed example.org. Check the page before answering.",
        "latency_ms": 1,
        "usage": {"prompt_tokens": 20, "completion_tokens": 10},
        "model": "test-slm",
        "validation": {"policy": "offline-test"},
    }


@pytest.mark.asyncio
async def test_async_merge_preserves_new_messages_exactly_once(compactor):
    compactor._summarize = summary_stub
    initial = history()
    assert compactor.launch(initial, turn=3, version=3)

    delta = [
        {"role": "assistant", "content": "Calling the reader."},
        {"role": "user", "content": "Reader returned the relevant text."},
    ]
    full_history = initial + delta
    compacted, event = await compactor.commit_after_extra_turn(
        full_history, turn=4, version=4
    )

    assert event is not None and event["event"] == "slm_committed"
    assert compacted[0] == initial[0]  # Original task is retained.
    assert compacted[1]["role"] == "user"
    assert MARKER in compacted[1]["content"]
    assert compacted[2:] == delta  # Same order and content, exactly once.
    assert len(compacted) == 2 + len(delta)
    assert event["delta_messages"] == len(delta)
    assert compactor.pending is None
    assert full_history == initial + delta  # The caller's history was not rewritten.


@pytest.mark.asyncio
async def test_changed_snapshot_prefix_is_discarded(compactor, tmp_path):
    compactor._summarize = summary_stub
    original = history()
    assert compactor.launch(original, turn=3, version=3)
    await asyncio.sleep(0)  # Let the no-I/O stub finish before discard.

    modified = history()
    modified[1]["content"] = "A rollback replaced this older message."
    modified.append({"role": "assistant", "content": "New turn."})
    retained, event = await compactor.commit_after_extra_turn(
        modified, turn=4, version=4
    )
    assert retained is modified
    assert event is None
    assert compactor.pending is None
    assert events(compactor, tmp_path)[-1]["reason"] == "history_changed_or_empty_delta"


@pytest.mark.asyncio
async def test_empty_delta_is_discarded(compactor, tmp_path):
    compactor._summarize = summary_stub
    original = history()
    assert compactor.launch(original, turn=3, version=3)
    await asyncio.sleep(0)

    retained, event = await compactor.commit_after_extra_turn(
        original, turn=4, version=4
    )
    assert retained is original
    assert event is None
    assert events(compactor, tmp_path)[-1]["reason"] == "history_changed_or_empty_delta"


@pytest.mark.asyncio
async def test_rejects_candidate_over_hard_limit(compactor, tmp_path):
    compactor._summarize = summary_stub
    original = history()
    assert compactor.launch(original, turn=3, version=3)
    compactor.hard_limit = 1  # Lower the limit *after* a valid launch.
    retained, event = await compactor.commit_after_extra_turn(
        original + [{"role": "assistant", "content": "New message."}],
        turn=4,
        version=4,
    )
    assert retained[-1]["content"] == "New message."
    assert event is None
    assert events(compactor, tmp_path)[-1]["reason"] == "compacted_context_over_limit"


@pytest.mark.asyncio
async def test_shutdown_cancels_running_slm_and_records_disposition(compactor, tmp_path):
    started = asyncio.Event()
    wait_forever = asyncio.Event()

    async def slow_summary(snapshot):
        started.set()
        await wait_forever.wait()
        return await summary_stub(snapshot)

    compactor._summarize = slow_summary
    assert compactor.launch(history(), turn=10, version=10)
    await started.wait()
    await compactor.shutdown()

    assert compactor.pending is None
    terminal = events(compactor, tmp_path)[-1]
    assert terminal["event"] == "slm_terminal_discarded"
    assert terminal["after_turn"] == 10
    assert terminal["snapshot_version"] == 10
    assert terminal["cancelled"] is True


@pytest.mark.asyncio
async def test_shutdown_records_completed_but_uncommitted_slm(compactor, tmp_path):
    compactor._summarize = summary_stub
    assert compactor.launch(history(), turn=9, version=9)
    await asyncio.sleep(0)
    assert compactor.pending["task"].done()
    await compactor.shutdown()

    assert compactor.pending is None
    terminal = events(compactor, tmp_path)[-1]
    assert terminal["event"] == "slm_terminal_discarded"
    assert terminal["after_turn"] == 9
    assert terminal["cancelled"] is False

