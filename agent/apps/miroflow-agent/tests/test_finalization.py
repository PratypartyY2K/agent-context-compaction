"""Offline tests for final-answer history preparation (MIRO_FINALIZATION_MODE).

Run from agent/apps/miroflow-agent:
    uv run --no-sync python -m pytest tests/test_finalization.py -q -o addopts=
"""

import importlib.util
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "core" / "finalization.py"
spec = importlib.util.spec_from_file_location("finalization_under_test", MODULE_PATH)
assert spec is not None and spec.loader is not None
finalization = importlib.util.module_from_spec(spec)
spec.loader.exec_module(finalization)

TASK = {"role": "user", "content": "What is the answer?"}
CALL = {"role": "assistant", "content": "<think>x</think><use_mcp_tool>...</use_mcp_tool>"}
RESULT = {"role": "user", "content": "page text"}
SUMMARY = {"role": "user", "content": "[compacted summary] facts so far"}
ANSWER = {"role": "assistant", "content": "\\boxed{42}"}


def history(*msgs):
    return [dict(m) for m in msgs]


def test_original_drops_last_tool_result():
    out = finalization.prepare_final_history(history(TASK, CALL, RESULT), robust=False)
    assert out == [TASK, CALL]


def test_original_drops_task_when_it_is_the_only_message():
    # Unchanged MiroFlow behaviour, kept for the frozen runs.
    out = finalization.prepare_final_history(history(TASK), robust=False)
    assert out == []


def test_robust_replaces_tool_result_with_placeholder():
    out = finalization.prepare_final_history(history(TASK, CALL, RESULT), robust=True)
    assert out[:2] == [TASK, CALL]
    assert out[2] == {"role": "user", "content": finalization.TOOL_RESULT_PLACEHOLDER}


def test_robust_keeps_task_when_it_is_the_only_message():
    out = finalization.prepare_final_history(history(TASK), robust=True)
    assert out == [TASK]


def test_robust_keeps_compaction_summary():
    out = finalization.prepare_final_history(history(TASK, SUMMARY), robust=True)
    assert out == [TASK, SUMMARY]


def test_last_assistant_message_is_unchanged_in_both_modes():
    for robust in (False, True):
        out = finalization.prepare_final_history(history(TASK, ANSWER), robust=robust)
        assert out == [TASK, ANSWER]


def test_mode_defaults_to_original(monkeypatch):
    monkeypatch.delenv("MIRO_FINALIZATION_MODE", raising=False)
    assert finalization.finalization_mode() == "original"
    assert not finalization.is_robust()


def test_mode_robust(monkeypatch):
    monkeypatch.setenv("MIRO_FINALIZATION_MODE", " Robust ")
    assert finalization.is_robust()
