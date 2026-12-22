"""Offline tests for the truly_async compaction path (commit_when_ready).

Run from agent/apps/miroflow-agent:
    uv run --no-sync python -m pytest tests/test_truly_async.py -q -o addopts=
"""

import asyncio
import importlib.util
import json
from pathlib import Path

import pytest

MODULE_PATH = (
    Path(__file__).resolve().parents[1] / "src" / "core" / "context_compactor.py"
)
spec = importlib.util.spec_from_file_location("truly_async_context_compactor", MODULE_PATH)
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
    rec = ContextRecorder("truly-async-test", FakeLLMClient(), "Test system prompt")
    return AsyncSLMCompactor(rec)


def history():
    return [
        {"role": "user", "content": "Find the source."},
        {"role": "assistant", "content": "Calling search."},
        {"role": "user", "content": "Tool result: example.org"},
    ]


def turn(n):
    return [
        {"role": "assistant", "content": f"Turn {n} call."},
        {"role": "user", "content": f"Turn {n} tool result."},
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


def gated_summary(release):
    async def slow(snapshot):
        await release.wait()
        return await summary_stub(snapshot)
    return slow


@pytest.mark.asyncio
async def test_not_ready_at_next_turn_then_commits_later(compactor, tmp_path):
    release = asyncio.Event()
    compactor._summarize = gated_summary(release)
    base = history()
    assert compactor.launch(base, turn=3, version=3, mode="truly_async")

    # Turn 4 finishes before the SLM: no wait, no commit, still pending.
    h4 = base + turn(4)
    same, event = await compactor.commit_when_ready(h4, turn=4, version=4)
    assert same is h4 and event is None
    assert compactor.pending is not None

    # SLM finishes during turn 5; turn 5's commit merges both later turns.
    release.set()
    await asyncio.wait([compactor.pending["task"]])
    h5 = h4 + turn(5)
    merged, event = await compactor.commit_when_ready(h5, turn=5, version=5)
    assert event is not None and event["event"] == "slm_committed"
    assert event["mode"] == "truly_async"
    assert event["turns_overlapped"] == 2
    assert event["forced_wait"] is False
    assert MARKER in merged[1]["content"]
    assert merged[2:] == turn(4) + turn(5)
    assert compactor.pending is None
    assert events(compactor, tmp_path)[0]["mode"] == "truly_async"  # launch event


@pytest.mark.asyncio
async def test_never_commits_on_launch_turn(compactor):
    compactor._summarize = summary_stub
    base = history()
    assert compactor.launch(base, turn=3, version=3, mode="truly_async")
    await asyncio.sleep(0)
    same, event = await compactor.commit_when_ready(base, turn=3, version=3)
    assert same is base and event is None
    assert compactor.pending is not None


@pytest.mark.asyncio
async def test_wait_true_blocks_and_marks_forced_wait(compactor):
    release = asyncio.Event()
    compactor._summarize = gated_summary(release)
    base = history()
    assert compactor.launch(base, turn=3, version=3, mode="truly_async")
    h4 = base + turn(4)

    async def release_soon():
        await asyncio.sleep(0.01)
        release.set()

    releaser = asyncio.create_task(release_soon())
    merged, event = await compactor.commit_when_ready(h4, turn=4, version=4, wait=True)
    await releaser
    assert event is not None and event["event"] == "slm_committed"
    assert event["forced_wait"] is True
    assert merged[2:] == turn(4)


@pytest.mark.asyncio
async def test_late_commit_discarded_if_prefix_changed(compactor, tmp_path):
    compactor._summarize = summary_stub
    base = history()
    assert compactor.launch(base, turn=3, version=3, mode="truly_async")
    await asyncio.sleep(0)
    changed = history()
    changed[1]["content"] = "A rollback replaced this older message."
    changed += turn(4) + turn(5)
    retained, event = await compactor.commit_when_ready(changed, turn=5, version=5)
    assert retained is changed and event is None
    assert compactor.pending is None
    last = events(compactor, tmp_path)[-1]
    assert last["reason"] == "history_changed_or_empty_delta"
    assert last["mode"] == "truly_async"


@pytest.mark.asyncio
async def test_failed_summary_is_logged_and_cleared(compactor, tmp_path):
    async def boom(snapshot):
        raise ValueError("SLM structured summary truncated; refusing to commit")

    compactor._summarize = boom
    base = history()
    assert compactor.launch(base, turn=3, version=3, mode="truly_async")
    await asyncio.sleep(0)
    h4 = base + turn(4)
    retained, event = await compactor.commit_when_ready(h4, turn=4, version=4)
    assert retained is h4 and event is None
    assert compactor.pending is None
    assert events(compactor, tmp_path)[-1]["event"] == "slm_failed"


@pytest.mark.asyncio
async def test_shutdown_labels_truly_async_pending(compactor, tmp_path):
    release = asyncio.Event()
    compactor._summarize = gated_summary(release)
    assert compactor.launch(history(), turn=3, version=3, mode="truly_async")
    await compactor.shutdown()
    terminal = events(compactor, tmp_path)[-1]
    assert terminal["event"] == "slm_terminal_discarded"
    assert terminal["mode"] == "truly_async"


@pytest.mark.asyncio
async def test_async_mode_events_unchanged(compactor, tmp_path):
    # The original "async" path must not gain a mode field on launch.
    compactor._summarize = summary_stub
    assert compactor.launch(history(), turn=3, version=3)
    assert "mode" not in events(compactor, tmp_path)[0]
    assert "mode" not in compactor.pending
    await compactor.shutdown()
    assert events(compactor, tmp_path)[-1]["mode"] == "async"
