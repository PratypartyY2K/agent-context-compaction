"""Offline tests for Method B evidence-retention audit.

These tests do not require model endpoints or GAIA dataset access.
"""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "analyze_method_b_evidence_retention.py"
spec = importlib.util.spec_from_file_location("retention_audit", SCRIPT)
audit_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit_module)


def commit(turn, summary, *, omitted=(), duplicates=None, required=2):
    return {
        "event": "slm_committed",
        "turn": turn,
        "summary": summary,
        "validation": {
            "task_view_omitted_source_ids": list(omitted),
            "presentation_duplicate_source_ids": duplicates or {},
            "required_tool_quotes": required,
        },
    }


def summary(*source_lines):
    return (
        "Preserved verbatim excerpts from original tool-result messages "
        "(with source labels, not independent verification):\n"
        "Other recorded tool observations:\n"
        + "\n".join("- Original tool-result " + value for value in source_lines)
    )


def test_recovers_omitted_quote_from_previous_commit():
    events = [
        commit(1, summary("v1/m1/quote: Schedule states 6:41 PM",
                          "v1/m2/title: Generic train listing")),
        commit(2, summary("v1/m2/title: Generic train listing"),
               omitted=["v1/m1/quote"]),
    ]
    result = audit_module.audit(events, "6:41 PM")
    omission = result["final_omissions"][0]
    assert omission["status"] == "recovered_from_prior_commit"
    assert omission["quote"] == "Schedule states 6:41 PM"
    assert omission["has_time"] is True
    assert omission["mentions_reference_answer"] is True
    assert result["final_summary_mentions_reference"] is False


def test_unseen_omission_is_unresolved_not_invented():
    events = [
        commit(1, summary("v1/m2/title: Generic train listing"),
               omitted=["v3/m8/quote"]),
    ]
    result = audit_module.audit(events, "6:41 PM")
    omission = result["final_omissions"][0]
    assert omission["quote"] is None
    assert omission["status"] == "unresolved"
    assert omission["mentions_reference_answer"] is None
    assert result["final_omissions_unresolved"] == 1


def test_exact_duplicate_alias_can_be_resolved():
    events = [
        commit(1, summary("v1/m2/title: Tri Rail schedules")),
        commit(2, summary("v1/m2/title: Tri Rail schedules"),
               duplicates={"v1/m2/title": ["v2/m4/title"]}),
        commit(3, summary("v3/m1/quote: Train route entry"),
               omitted=["v2/m4/title"]),
    ]
    result = audit_module.audit(events)
    assert result["final_omissions"][0]["quote"] == "Tri Rail schedules"
    assert result["final_omissions_unresolved"] == 0


def test_preserves_conflicting_values_as_separate_sources():
    events = [
        commit(1, summary("v1/m1/quote: Train at 6:41 PM",
                          "v1/m2/quote: Train at 11:15 AM")),
        commit(2, summary("v1/m2/quote: Train at 11:15 AM"),
               omitted=["v1/m1/quote"]),
    ]
    result = audit_module.audit(events, "6:41 PM")
    assert result["final_omissions"][0]["mentions_reference_answer"]
    assert result["final_view_quotes"] == 1
