"""Offline tests for Priority 3 retrieval and answer trace audit."""
import importlib.util
import json
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "analyze_priority3_agent_failure.py"
spec = importlib.util.spec_from_file_location("priority3_audit", PATH)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


def _save(directory, turn, phase, history, tokens=1000):
    path = directory / f"test_turn_{turn:03d}_{phase}.json"
    path.write_text(json.dumps({
        "active_message_history": history,
        "estimated_effective_tokens": tokens,
        "active_context_version": 0,
    }), encoding="utf-8")


def test_audit_identifies_visible_repetition_and_reference_loss(tmp_path):
    task = {"role": "user", "content": "What time did the train arrive?"}
    query = (
        '<use_mcp_tool>{"tool_name":"google_search",'
        '"arguments":{"q":"Tri-Rail schedule 2019"}}</use_mcp_tool>'
    )
    tool = {"role": "user", "content": "Search returned 6:41 PM"}
    history1 = [
        task, {"role": "assistant", "content": query}, tool,
        {"role": "assistant", "content": query},
    ]
    history2 = [
        task, {"role": "user", "content": "[SLM COMPACTED CONTEXT]\nGeneric title"}
    ]
    _save(tmp_path, 1, "after_tools", history1, 1800)
    _save(tmp_path, 2, "after_merge", history2, 1000)
    (tmp_path / "compaction_events.jsonl").write_text(
        json.dumps({"event": "slm_launch"}) + "\n"
        + json.dumps({"event": "slm_committed", "before_tokens": 1800,
                       "after_tokens": 1000}) + "\n",
        encoding="utf-8"
    )
    result = audit.audit_trace(tmp_path, reference="6:41 PM")
    assert result["turns_observed"] == 2
    assert result["compaction_commits"] == 1
    assert result["reference_in_longest_saved_history"] is True
    assert result["reference_in_last_saved_history"] is False
    assert result["repeated_queries_visible_in_saved_history"] == [
        {"query": "Tri-Rail schedule 2019", "count": 2}
    ]


def test_audit_handles_no_compaction_and_no_searches(tmp_path):
    _save(tmp_path, 1, "before", [
        {"role": "user", "content": "When did the train arrive?"}
    ])
    result = audit.audit_trace(tmp_path, reference="6:41 PM")
    assert result["compaction_commits"] == 0
    assert result["repeated_queries_visible_in_saved_history"] == []
    assert result["reference_in_last_saved_history"] is False
