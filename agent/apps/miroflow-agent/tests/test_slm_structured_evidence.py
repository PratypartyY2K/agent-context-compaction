"""Offline tests for constrained SLM JSON and bounded evidence retention.

No GPU or network is required. Uses the existing test-only package shim.
"""
import importlib.util
import json
from pathlib import Path

import pytest

CORE = Path(__file__).resolve().parents[1] / "src" / "core"


def _module(name, filename):
    spec = importlib.util.spec_from_file_location(name, CORE / filename)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_strict_json_opt_in_only(monkeypatch):
    contract = _module("slm_contract_offline", "slm_json_contract.py")
    body = {"model": "test", "temperature": 0}
    monkeypatch.delenv("MIRO_SLM_STRUCTURED_JSON", raising=False)
    assert contract.add_contract(body) == body
    monkeypatch.setenv("MIRO_SLM_STRUCTURED_JSON", "1")
    sent = contract.add_contract(body)
    assert "response_format" not in body
    assert sent["response_format"]["type"] == "json_schema"
    schema = sent["response_format"]["json_schema"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {
        "tool_observations", "unverified_claims", "remaining_work",
    }


def test_json_shape_and_provenance_are_separate(monkeypatch):
    contract = _module("slm_contract_check_offline", "slm_json_contract.py")
    good = {
        "tool_observations": [{
            "source_message_index": 1,
            "quote": "ShipmentId=SHIP-4172",
        }],
        "unverified_claims": [],
        "remaining_work": [],
    }
    assert contract.check_shape(json.dumps(good)) == good
    with pytest.raises(ValueError, match="valid JSON"):
        contract.check_shape('{"tool_observations": [')
    with pytest.raises(ValueError, match="required summary keys"):
        contract.check_shape(json.dumps({"tool_observations": []}))
    invalid = dict(good, tool_observations=[{
        "source_message_index": True,
        "quote": "ShipmentId=SHIP-4172",
    }])
    with pytest.raises(ValueError, match="source observation"):
        contract.check_shape(json.dumps(invalid))

    # Syntactically correct JSON is not permission to fabricate a citation.
    guard = _module("slm_guard_offline", "evidence_guard.py")
    snapshot = [
        {"role": "user", "content": "Find the shipment ID."},
        {"role": "user", "content": "ShipmentId=SHIP-4172"},
    ]
    forged = dict(good, tool_observations=[{
        "source_message_index": 1,
        "quote": "ShipmentId=SHIP-9999",
    }])
    # The guard may independently restore observed evidence, but must never
    # print the fabricated quote as source-backed.
    summary, audit = guard.validate_and_render(json.dumps(forged), snapshot)
    assert "ShipmentId=SHIP-9999" not in summary
    assert audit["rejected_tool_quotes"] == 1


def test_relevant_structured_quote_survives_bounded_view():
    guard = _module("slm_guard_rank_offline", "evidence_guard.py")
    relevant = "2023 shipment audit report: approved total 17 units."
    irrelevant = "Generic business news without the requested records."
    source = "v1/m1/u0/quote"
    summary = (
        "Preserved source-backed tool excerpts (not independently verified):\n"
        "Other recorded tool observations:\n"
        f"- Original tool-result {source}: {relevant}\n"
        f"- Original tool-result v1/m2/u0/quote: {irrelevant}"
    )
    task = [{"role": "user", "content":
             "Find the 2023 shipment audit report and approved total."}]
    ledger = [{"source_id": source, "quote": relevant, "key": "structured_quote"}]
    only_relevant = (
        "Preserved source-backed tool excerpts (not independently verified):\n"
        "Other recorded tool observations:\n"
        f"- Original tool-result {source}: {relevant}"
    )
    compacted, audit = guard._task_aware_bounded_view(
        summary, task, ledger, max_chars=len(only_relevant) + 3,
    )
    assert relevant in compacted
    assert irrelevant not in compacted
    assert audit["task_view_required_quotes"] == 1


def test_mandatory_structured_quote_is_not_silently_truncated():
    guard = _module("slm_guard_budget_offline", "evidence_guard.py")
    quote = "2023 shipment audit report: approved total 17 units."
    source = "v1/m1/u0/quote"
    summary = (
        "Other recorded tool observations:\n"
        f"- Original tool-result {source}: {quote}"
    )
    task = [{"role": "user", "content":
             "Find the 2023 shipment audit report and approved total."}]
    ledger = [{"source_id": source, "quote": quote, "key": "structured_quote"}]
    with pytest.raises(guard.EvidenceBudgetExceeded):
        guard._task_aware_bounded_view(summary, task, ledger, max_chars=20)


def test_source_evidence_survives_second_compaction_without_original_tool_message():
    """Previously verified quotes survive even if the new SLM emits empty arrays."""
    guard = _module("slm_guard_repeated_offline", "evidence_guard.py")
    task = {"role": "user", "content":
            "Find the original shipment total and give the supporting report."}
    source = {"role": "user",
              "content": "OriginalShipmentTotal=17; shipment report 2023."}
    empty_json = json.dumps({
        "tool_observations": [], "unverified_claims": [], "remaining_work": [],
    })
    first_summary, first_audit = guard.validate_and_render(
        empty_json, [task, source], max_summary_chars=900,
        collapse_identical_evidence=True, task_aware_bounded_view=True,
    )
    assert "OriginalShipmentTotal=17" in first_summary
    # This ledger entry is created from the original tool-result, not from
    # the summary, and must retain immutable provenance across subsequent turns.
    ledger = [{
        "source_id": "v1/m1", "quote": source["content"],
        "key": "OriginalShipmentTotal",
    }]
    second_snapshot = [
        task,
        {"role": "user",
         "content": "[SLM COMPACTED CONTEXT]\\n" + first_summary},
    ]
    second_summary, second_audit = guard.validate_and_render(
        empty_json, second_snapshot, max_summary_chars=900,
        trusted_prior_evidence=ledger,
        collapse_identical_evidence=True, task_aware_bounded_view=True,
    )
    assert "OriginalShipmentTotal=17" in second_summary
    assert "Original tool-result v1/m1" in second_summary
    assert second_audit["task_view_required_quotes"] >= 1


def test_task_field_survives_overlapping_bounded_excerpt():
    """A shortened verified excerpt with the same source keeps required status."""
    guard = _module("slm_guard_field_overlap", "evidence_guard.py")
    task = [{"role": "user", "content": "Find the approved units."},
            {"role": "user", "content":
             "Status approved_units=17 units. Verified by the inventory report."}]
    quote = "approved_units=17 units."
    summary = (
        "Other recorded tool observations:\n"
        f"- Tool-result message 1: {quote}\n"
        "- Tool-result message 2: Unrelated business headline."
    )
    required_only = (
        "Preserved source-backed tool excerpts (not independently verified):\n"
        "Other recorded tool observations:\n"
        f"- Tool-result message 1: {quote}"
    )
    bounded, audit = guard._task_aware_bounded_view(
        summary, task, trusted_prior_evidence=(),
        max_chars=len(required_only) + 2,
    )
    assert quote in bounded
    assert "Unrelated business" not in bounded
    assert audit["task_view_required_quotes"] == 1


def test_bounded_view_rejects_too_many_required_facts():
    """Never claim preserved evidence if the mandatory facts do not fit."""
    guard = _module("slm_guard_overflow", "evidence_guard.py")
    quote = "approved_units=17"
    task = [{"role": "user", "content": "Find the approved units."},
            {"role": "user", "content": "approved_units=17"}]
    summary = (
        "Other recorded tool observations:\n"
        f"- Tool-result message 1: {quote}"
    )
    with pytest.raises(guard.EvidenceBudgetExceeded):
        guard._task_aware_bounded_view(
            summary, task, trusted_prior_evidence=(), max_chars=30,
        )
