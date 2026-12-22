"""Failure-only diagnostics must never change the evidence validation behavior."""
import asyncio
import json

import pytest

from src.core import context_compactor as mod


def test_failed_slm_diagnostic_default_redacts_raw(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.delenv("MIRO_ASYNC_SLM_LOG_FAILED_RAW", raising=False)
    mod.record_slm_generation_failure(
        "test-task", "test-run", raw='{"secret": "value",',
        finish_reason="stop", usage={"completion_tokens": 32},
        model="local-slm-1.5b", summary_max=512,
        error=ValueError("SLM did not return valid JSON"),
    )
    file = tmp_path / "async_slm" / "test-task" / "compaction_events.jsonl"
    event = json.loads(file.read_text().strip())
    assert event["event"] == "slm_generation_diagnostic"
    assert event["finish_reason"] == "stop"
    assert event["slm_usage"]["completion_tokens"] == 32
    assert event["raw_chars"] == len('{"secret": "value",')
    assert "raw_output" not in event
    assert "secret" not in file.read_text()


def test_failed_slm_diagnostic_opt_in_captures_raw_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("MIRO_ASYNC_SLM_LOG_FAILED_RAW", "1")
    raw = "X" * 9000
    mod.record_slm_generation_failure(
        "test-task", "test-run", raw=raw,
        finish_reason="length", usage={}, model="local-slm-1.5b",
        summary_max=512, error=ValueError("truncated"),
    )
    file = tmp_path / "async_slm" / "test-task" / "compaction_events.jsonl"
    event = json.loads(file.read_text())
    assert len(event["raw_output"]) == 8192
    assert event["raw_output_truncated"] is True
    assert file.stat().st_mode & 0o077 == 0


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [{"message": {"content": '{"tool_observations": ['},
                         "finish_reason": "stop"}],
            "usage": {"completion_tokens": 25},
        }


class FakeClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, *args, **kwargs):
        return FakeResponse()


def test_summarize_invalid_json_remains_rejected_and_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(mod.httpx, "AsyncClient", FakeClient)

    class Recorder:
        task_id = "test-task"
        run_id = "test-run"

    compactor = mod.AsyncSLMCompactor(Recorder())
    snapshot = [{"role": "user", "content": "What is the answer?"}]
    with pytest.raises(ValueError, match="SLM did not return valid JSON"):
        asyncio.run(compactor._summarize(snapshot))
    file = tmp_path / "async_slm" / "test-task" / "compaction_events.jsonl"
    assert json.loads(file.read_text())["event"] == "slm_generation_diagnostic"


def test_prompt_limits_repetition_without_changing_validator():
    from src.core.evidence_guard import build_prompt
    prompt = build_prompt([{"role": "user", "content": "Answer the question"}])
    assert "at most 3 distinct tool observations" in prompt
    assert "8 to 160 characters" in prompt
    assert "Never repeat a phrase" in prompt


def test_evidence_budget_reports_required_size(tmp_path, monkeypatch):
    from src.core.evidence_guard import (
        EvidenceBudgetExceeded, validate_and_render,
    )
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    raw = json.dumps({
        "tool_observations": [],
        "unverified_claims": [],
        "remaining_work": [],
    })
    evidence = [{
        "source_id": "v1/m1",
        "quote": "Verified observation: " + ("x" * 190),
        "key": "ridership",
    }]
    snapshot = [{"role": "user", "content": "Which train?"}]
    with pytest.raises(EvidenceBudgetExceeded) as caught:
        validate_and_render(
            raw, snapshot, max_summary_chars=80,
            trusted_prior_evidence=evidence,
        )
    error = caught.value
    assert error.required_chars > error.budget_chars == 80
    assert error.required_quotes == 1


def test_evidence_budget_diagnostic_records_counts(tmp_path, monkeypatch):
    from src.core.evidence_guard import EvidenceBudgetExceeded
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.delenv("MIRO_ASYNC_SLM_LOG_FAILED_RAW", raising=False)
    exc = EvidenceBudgetExceeded(
        "Required evidence exceeds summary budget",
        required_chars=1720, budget_chars=1536,
        required_quotes=5, required_error_excerpts=1,
    )
    mod.record_slm_generation_failure(
        "test-task", "test-run", raw="{}",
        finish_reason="stop", usage={}, model="local-slm-1.5b",
        summary_max=512, error=exc,
    )
    event_file = tmp_path / "async_slm" / "test-task" / "compaction_events.jsonl"
    event = json.loads(event_file.read_text())
    assert event["required_chars"] == 1720
    assert event["budget_chars"] == 1536
    assert event["required_quotes"] == 5
    assert event["required_error_excerpts"] == 1
    assert "raw_output" not in event


def test_independent_evidence_and_rendered_token_budgets(monkeypatch):
    class Recorder:
        task_id = "budget-task"
        run_id = "budget-run"

    monkeypatch.setenv("MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS", "512")
    monkeypatch.setenv("MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS", "2500")
    monkeypatch.setenv("MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS", "800")
    compactor = mod.AsyncSLMCompactor(Recorder())
    assert compactor.summary_max == 512
    assert compactor.evidence_max_chars == 2500
    assert compactor.rendered_max_tokens == 800


def test_budget_defaults_preserve_previous_behavior(monkeypatch):
    class Recorder:
        task_id = "budget-task"
        run_id = "budget-run"

    monkeypatch.setenv("MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS", "512")
    monkeypatch.delenv("MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS", raising=False)
    monkeypatch.delenv("MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS", raising=False)
    compactor = mod.AsyncSLMCompactor(Recorder())
    assert compactor.evidence_max_chars == 1536
    assert compactor.rendered_max_tokens == 512


def test_evidence_renderer_accepts_larger_explicit_budget():
    from src.core.evidence_guard import validate_and_render
    raw = json.dumps({
        "tool_observations": [],
        "unverified_claims": [],
        "remaining_work": [],
    })
    evidence = [{
        "source_id": "v1/m1",
        "quote": "Verified observation: " + ("x" * 1800),
        "key": "ridership",
    }]
    snapshot = [{"role": "user", "content": "Which train?"}]
    result, audit = validate_and_render(
        raw, snapshot, max_summary_chars=2500,
        trusted_prior_evidence=evidence,
    )
    assert "Verified observation:" in result
    assert len(result) <= 2500
    assert audit["required_tool_quotes"] == 1


def test_nonpositive_evidence_budget_rejected(monkeypatch):
    class Recorder:
        task_id = "budget-task"
        run_id = "budget-run"

    monkeypatch.setenv("MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS", "0")
    with pytest.raises(ValueError, match="EVIDENCE_MAX_CHARS"):
        mod.AsyncSLMCompactor(Recorder())


def test_summarize_accepts_evidence_larger_than_legacy_char_limit(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("MIRO_ASYNC_SLM_SUMMARY_MAX_TOKENS", "512")
    monkeypatch.setenv("MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS", "2500")
    monkeypatch.setenv("MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS", "800")

    class Recorder:
        task_id = "large-evidence"
        run_id = "test-run"

        def tokens(self, value):
            return max(1, len(value) // 4)

    class ValidResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{
                    "message": {"content": json.dumps({
                        "tool_observations": [],
                        "unverified_claims": [],
                        "remaining_work": [],
                    })},
                    "finish_reason": "stop",
                }],
                "usage": {"completion_tokens": 30},
            }

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            assert kwargs["json"]["max_tokens"] == 512
            return ValidResponse()

    monkeypatch.setattr(mod.httpx, "AsyncClient", Client)
    compactor = mod.AsyncSLMCompactor(Recorder())
    evidence = [{
        "source_id": "v1/m1",
        "quote": "Confirmed source: " + ("x" * 1800),
        "key": "ridership",
    }]
    monkeypatch.setattr(compactor, "_method_b_sources", lambda _snapshot: evidence)
    result = asyncio.run(compactor._summarize([
        {"role": "user", "content": "Which train?"}
    ]))
    assert len(result["summary"]) > 1536
    assert result["validation"]["evidence_max_chars"] == 2500
    assert result["validation"]["rendered_max_tokens"] == 800


def test_summarize_still_rejects_token_overrun(tmp_path, monkeypatch):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setenv("MIRO_ASYNC_SLM_EVIDENCE_MAX_CHARS", "2500")
    monkeypatch.setenv("MIRO_ASYNC_SLM_RENDERED_MAX_TOKENS", "512")

    class Recorder:
        task_id = "token-limit-test"
        run_id = "test-run"

        def tokens(self, value):
            return 700

    class ValidResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {
                "choices": [{
                    "message": {"content": json.dumps({
                        "tool_observations": [],
                        "unverified_claims": [],
                        "remaining_work": [],
                    })},
                    "finish_reason": "stop",
                }],
                "usage": {},
            }

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return ValidResponse()

    monkeypatch.setattr(mod.httpx, "AsyncClient", Client)
    compactor = mod.AsyncSLMCompactor(Recorder())
    monkeypatch.setattr(compactor, "_method_b_sources", lambda _: [{
        "source_id": "v1/m1", "quote": "Confirmed source text", "key": "train"
    }])
    with pytest.raises(ValueError, match="Rendered summary exceeds budget"):
        asyncio.run(compactor._summarize([
            {"role": "user", "content": "Which train?"}
        ]))


def test_identical_quotes_collapse_only_in_opt_in_presentation():
    from src.core.evidence_guard import validate_and_render
    raw = json.dumps({
        "tool_observations": [],
        "unverified_claims": [],
        "remaining_work": [],
    })
    quote = "Tri Rail Most Passengers May 27 Pompano Beach"
    trusted = [
        {"source_id": "v1/m2/u0/title", "quote": quote, "key": "structured_title"},
        {"source_id": "v2/m3/u0/title", "quote": quote, "key": "structured_title"},
        {"source_id": "v3/m4/u0/quote", "quote": "Other train arrives 6:41 PM",
         "key": "structured_quote"},
    ]
    snapshot = [{"role": "user", "content": "When does the train arrive?"}]
    normal, normal_audit = validate_and_render(
        raw, snapshot, trusted_prior_evidence=trusted,
    )
    dedup, audit = validate_and_render(
        raw, snapshot, trusted_prior_evidence=trusted,
        collapse_identical_evidence=True,
    )
    assert normal.count(quote) == 2
    assert dedup.count(quote) == 1
    assert "Other train arrives 6:41 PM" in dedup
    assert audit["required_tool_quotes"] == normal_audit["required_tool_quotes"] == 3
    assert audit["presentation_exact_duplicates_removed"] == 1
    assert audit["presentation_duplicate_source_ids"] == {
        "v1/m2/u0/title": ["v2/m3/u0/title"]
    }


def test_dedup_can_fit_budget_without_dropping_distinct_evidence():
    from src.core.evidence_guard import (
        EvidenceBudgetExceeded, validate_and_render,
    )
    raw = json.dumps({
        "tool_observations": [],
        "unverified_claims": [],
        "remaining_work": [],
    })
    quote = "Verified document title repeated in different snapshots"
    trusted = [
        {"source_id": f"v{i}/m2/title", "quote": quote, "key": "structured_title"}
        for i in range(5)
    ]
    trusted.append({
        "source_id": "v6/m2/quote",
        "quote": "The final report shows arrival time 6:41 PM",
        "key": "structured_quote",
    })
    snapshot = [{"role": "user", "content": "What time was arrival?"}]
    summary, audit = validate_and_render(
        raw, snapshot, max_summary_chars=450,
        trusted_prior_evidence=trusted,
        collapse_identical_evidence=True,
    )
    assert len(summary) <= 450
    assert summary.count(quote) == 1
    assert "6:41 PM" in summary
    assert audit["required_tool_quotes"] == 6
    assert audit["presentation_exact_duplicates_removed"] == 4
    with pytest.raises(EvidenceBudgetExceeded):
        validate_and_render(
            raw, snapshot, max_summary_chars=450,
            trusted_prior_evidence=trusted,
        )


def test_dedup_preserves_conflicting_or_near_duplicate_observations():
    from src.core.evidence_guard import validate_and_render
    raw = json.dumps({
        "tool_observations": [],
        "unverified_claims": [],
        "remaining_work": [],
    })
    trusted = [
        {"source_id": "v1/m1/quote",
         "quote": "Train arrival observed at 6:41 PM",
         "key": "arrival"},
        {"source_id": "v2/m1/quote",
         "quote": "Train arrival observed at 6:42 PM",
         "key": "arrival"},
    ]
    result, audit = validate_and_render(
        raw, [{"role": "user", "content": "Arrival time?"}],
        trusted_prior_evidence=trusted,
        collapse_identical_evidence=True,
    )
    assert "6:41 PM" in result and "6:42 PM" in result
    assert audit["presentation_exact_duplicates_removed"] == 0


def test_dedup_is_off_by_default_for_method_b(monkeypatch):
    class Recorder:
        task_id = "test-task"
        run_id = "test-run"

    monkeypatch.setenv("MIRO_ASYNC_SLM_METHOD_B_ENABLED", "1")
    monkeypatch.delenv("MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP", raising=False)
    assert mod.AsyncSLMCompactor(Recorder()).exact_evidence_dedup is False
    monkeypatch.setenv("MIRO_ASYNC_SLM_EXACT_EVIDENCE_DEDUP", "1")
    assert mod.AsyncSLMCompactor(Recorder()).exact_evidence_dedup is True
    monkeypatch.setenv("MIRO_ASYNC_SLM_METHOD_B_ENABLED", "0")
    assert mod.AsyncSLMCompactor(Recorder()).exact_evidence_dedup is False


def test_task_aware_view_keeps_critical_and_ranks_optional():
    from src.core.evidence_guard import validate_and_render
    raw = json.dumps({
        "tool_observations": [], "unverified_claims": [], "remaining_work": [],
    })
    trusted = [
        {"source_id": "v1/m1/title",
         "quote": "Generic social media discussion about commuter trains",
         "key": "structured_title"},
        {"source_id": "v2/m1/quote",
         "quote": "Tri-Rail Pompano Beach arrival recorded as 6:41 PM",
         "key": "structured_quote"},
        {"source_id": "v3/m1/quote",
         "quote": "Unrelated sports and celebrity magazine article",
         "key": "structured_quote"},
    ]
    view, audit = validate_and_render(
        raw, [{"role": "user",
               "content": "What was the Tri-Rail Pompano Beach arrival time?"}],
        trusted_prior_evidence=trusted,
        max_summary_chars=250,
        collapse_identical_evidence=True,
        task_aware_bounded_view=True,
    )
    assert "6:41 PM" in view
    assert "Unrelated sports" not in view
    assert audit["task_view_omitted_quotes"] >= 1
    assert audit["required_tool_quotes"] == len(trusted)


def test_task_aware_view_keeps_task_critical_field_even_if_over_budget():
    from src.core.evidence_guard import EvidenceBudgetExceeded, validate_and_render
    raw = json.dumps({
        "tool_observations": [], "unverified_claims": [], "remaining_work": [],
    })
    required = [{
        "source_id": "v0/m2",
        "quote": "TrackingToken=TRK-7319; " + ("X" * 240),
        "key": "TrackingToken",
    }]
    snapshot = [{"role": "user", "content": "Report TrackingToken."}]
    with pytest.raises(EvidenceBudgetExceeded, match="Required task-field"):
        validate_and_render(
            raw, snapshot, trusted_prior_evidence=required,
            max_summary_chars=100,
            task_aware_bounded_view=True,
        )


def test_task_aware_view_does_not_change_default_behavior():
    from src.core.evidence_guard import validate_and_render
    raw = json.dumps({
        "tool_observations": [], "unverified_claims": [], "remaining_work": [],
    })
    evidence = [{
        "source_id": f"v{i}/m2/title",
        "quote": f"Distinct source-backed commuter observation number {i}",
        "key": "structured_title",
    } for i in range(5)]
    snapshot = [{"role": "user", "content": "When does the train arrive?"}]
    legacy, _ = validate_and_render(
        raw, snapshot, trusted_prior_evidence=evidence,
        collapse_identical_evidence=True,
    )
    explicit_off, _ = validate_and_render(
        raw, snapshot, trusted_prior_evidence=evidence,
        collapse_identical_evidence=True,
        task_aware_bounded_view=False,
    )
    assert legacy == explicit_off


def test_task_aware_view_flag_only_applies_to_method_b(monkeypatch):
    class Recorder:
        task_id = "test-task"
        run_id = "test-run"

    monkeypatch.setenv("MIRO_ASYNC_SLM_TASK_AWARE_VIEW", "1")
    monkeypatch.setenv("MIRO_ASYNC_SLM_METHOD_B_ENABLED", "1")
    assert mod.AsyncSLMCompactor(Recorder()).task_aware_bounded_view
    monkeypatch.setenv("MIRO_ASYNC_SLM_METHOD_B_ENABLED", "0")
    assert not mod.AsyncSLMCompactor(Recorder()).task_aware_bounded_view
