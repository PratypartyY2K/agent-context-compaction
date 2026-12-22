import asyncio
import copy
import json

import pytest

from src.core import context_compactor


class Recorder:
    task_id = "method-b-offline"
    run_id = "method-b-test-run"

    def tokens(self, value):
        return max(1, len(str(value)) // 4)

    def effective(self, history):
        return history


class FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {
            "choices": [{
                "finish_reason": "stop",
                "message": {"content": json.dumps({
                    "tool_observations": [],
                    "unverified_claims": [],
                    "remaining_work": [],
                })},
            }],
            "usage": {},
        }


class FakeHTTPClient:
    def __init__(self, *args, **kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def post(self, *args, **kwargs):
        return FakeResponse()


def snapshot():
    distractors = [
        {
            "title": f"Journal of Botany 2022 impact report {i}",
            "snippet": (
                f"Journal of Botany 2022 citation metrics, ranking {i}."
            ),
        }
        for i in range(19)
    ]

    distractors.insert(12, {
        "title": "Journal of Botany: Articles in 2022",
        "snippet": (
            "Browse the 2022 archive. "
            "Filter by publication type: Article (731), Review (85)."
        ),
    })

    return [
        {
            "role": "user",
            "content": (
                "How many articles did Journal of Botany "
                "publish in 2022?"
            ),
        },
        {
            "role": "user",
            "content": json.dumps({"organic": distractors}),
        },
    ]


@pytest.mark.asyncio
async def test_method_b_commit_retains_source_evidence(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(
        "MIRO_ASYNC_SLM_METHOD_B_ENABLED", "1"
    )
    monkeypatch.setenv(
        "MIRO_ASYNC_SLM_MIN_SAVING_TOKENS", "-100000"
    )
    monkeypatch.setenv(
        "MIRO_CONTEXT_TRACE_DIR", str(tmp_path)
    )
    monkeypatch.setattr(
        context_compactor.httpx,
        "AsyncClient",
        FakeHTTPClient,
    )

    compactor = context_compactor.AsyncSLMCompactor(Recorder())
    initial = snapshot()

    assert compactor.trusted_evidence == []

    result = await compactor._summarize(initial)

    assert "Article (731)" in result["summary"]
    assert result["validation"]["method_b_enabled"]
    assert result["validation"]["method_b_new_source_records"] >= 1
    assert compactor.trusted_evidence == []

    # Simulate a completed asynchronous snapshot with one later turn.
    compactor.pending = {
        "snapshot": copy.deepcopy(initial),
        "boundary": len(initial),
        "launch_after_turn": 1,
        "snapshot_version": 1,
        "snapshot_tokens": 200,
        "task": asyncio.create_task(compactor._summarize(initial)),
    }

    updated_history = initial + [
        {
            "role": "assistant",
            "content": "Continuing the search.",
        }
    ]

    committed, event = await compactor.commit_when_ready(
        updated_history,
        turn=2,
        version=2,
        wait=True,
    )

    assert event is not None
    assert event["event"] == "slm_committed"
    assert "Article (731)" in committed[1]["content"]
    assert any(
        "Article (731)" in r["quote"]
        for r in compactor.trusted_evidence
    )


def test_feature_flag_defaults_off(monkeypatch):
    monkeypatch.delenv(
        "MIRO_ASYNC_SLM_METHOD_B_ENABLED",
        raising=False,
    )

    compactor = context_compactor.AsyncSLMCompactor(Recorder())

    assert compactor.method_b_enabled is False
    assert compactor._method_b_sources(snapshot()) == []


def test_no_assistant_claim_promotion(monkeypatch):
    monkeypatch.setenv(
        "MIRO_ASYNC_SLM_METHOD_B_ENABLED", "1"
    )

    compactor = context_compactor.AsyncSLMCompactor(Recorder())

    history = [
        {"role": "user", "content": "Find the count."},
        {
            "role": "assistant",
            "content": "The article count was 9999.",
        },
    ]

    assert compactor._method_b_sources(history) == []
