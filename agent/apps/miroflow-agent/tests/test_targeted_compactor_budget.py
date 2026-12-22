"""Offline guard/compactor integration checks. No GPU or HTTP requests.

Run from agent/apps/miroflow-agent:
    python -m pytest tests/test_targeted_compactor_budget.py -q -o addopts=
"""
import json
import importlib.util
from pathlib import Path

import pytest

# Load the production compactor directly so offline tests do not import
# MiroFlow's full package dependency graph.
MODULE_PATH = Path(__file__).resolve().parents[1] / 'src' / 'core' / 'context_compactor.py'
spec = importlib.util.spec_from_file_location('targeted_compactor_budget_module', MODULE_PATH)
assert spec is not None and spec.loader is not None
context_compactor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(context_compactor)
# Relative evidence_guard imports resolve through the test-only package shim.
context_compactor.__package__ = 'src.core'
AsyncSLMCompactor = context_compactor.AsyncSLMCompactor


class FakeRecorder:
    task_id = "targeted-compactor-budget-test"
    run_id = "targeted-compactor-budget-offline"

    def tokens(self, content):
        return max(1, len(str(content)) // 4)


class FakeResponse:
    def __init__(self, finish_reason="stop"):
        self.finish_reason = finish_reason

    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [{"message": {"content": json.dumps({
                "tool_observations": [], "unverified_claims": [],
                "remaining_work": [],
            })}, "finish_reason": self.finish_reason}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1},
        }


class FakeHttpClient:
    def __init__(self, response):
        self.response = response

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def post(self, *args, **kwargs):
        return self.response


def snapshot():
    return [
        {"role": "user", "content": "Report TrackingToken, current ApprovedUnits, "
                                    "and final FinalReceipt."},
        {"role": "user", "content": "[TOOL RESULT B0] TrackingToken=TRK-7319; ApprovedUnits=42."},
        {"role": "user", "content": "[TOOL RESULT B1] ApprovedUnits=37 is CURRENT, "
                                    "superseding ApprovedUnits=42."},
        {"role": "user", "content": "[TOOL RESULT B2] FinalReceipt=RCPT-8804."},
    ]


@pytest.mark.asyncio
async def test_over_budget_summary_is_rejected_before_commit(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(
        context_compactor.httpx, "AsyncClient",
        lambda **kwargs: FakeHttpClient(FakeResponse()),
    )
    compactor = AsyncSLMCompactor(FakeRecorder())
    # Evidence-budget validation is controlled by evidence_max_chars,
    # not the independent SLM generation token cap (summary_max).
    compactor.evidence_max_chars = 30
    with pytest.raises(ValueError, match="Required evidence exceeds summary budget"):
        await compactor._summarize(snapshot())


@pytest.mark.asyncio
async def test_source_attributed_summary_fits_and_reports_budget(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(
        context_compactor.httpx, "AsyncClient",
        lambda **kwargs: FakeHttpClient(FakeResponse()),
    )
    compactor = AsyncSLMCompactor(FakeRecorder())
    compactor.evidence_max_chars = 2304
    compactor.rendered_max_tokens = 768
    result = await compactor._summarize(snapshot())
    assert "TrackingToken=TRK-7319" in result["summary"]
    assert "ApprovedUnits=37" in result["summary"]
    assert "FinalReceipt=RCPT-8804" in result["summary"]
    assert result["validation"]["rendered_summary_estimated_tokens"] <= compactor.rendered_max_tokens
    assert result["validation"]["required_tool_quotes"] >= 3


@pytest.mark.asyncio
async def test_truncated_slm_json_rejected_before_render(monkeypatch, tmp_path):
    monkeypatch.setenv("MIRO_CONTEXT_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(
        context_compactor.httpx, "AsyncClient",
        lambda **kwargs: FakeHttpClient(FakeResponse(finish_reason="length")),
    )
    compactor = AsyncSLMCompactor(FakeRecorder())
    compactor.summary_max = 768
    with pytest.raises(ValueError, match="structured summary truncated"):
        await compactor._summarize(snapshot())
