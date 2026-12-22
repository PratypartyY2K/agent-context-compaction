
"""Offline regression: evidence continuity across two compactions."""
import importlib.util
import json
from pathlib import Path

GUARD_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "core" / "evidence_guard.py"
)
spec = importlib.util.spec_from_file_location("evidence_guard_test", GUARD_PATH)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def compact(snapshot, trusted_prior_evidence=()):
    raw = json.dumps({
        "tool_observations": [],
        "unverified_claims": [],
        "remaining_work": [],
    })
    return guard.validate_and_render(
        raw,
        snapshot,
        trusted_prior_evidence=trusted_prior_evidence,
    )[0]

def test_evidence_survives_two_compactions():
    task = {
        "role": "user",
        "content": (
            "Audit the shipment. Report TrackingToken, "
            "LeadAuditor and FinalReceipt."
        ),
    }

    original = {
        "role": "user",
        "content": (
            "[TOOL RESULT B0] Intake ledger: "
            "TrackingToken=TRK-7319; LeadAuditor=AUD-RHEA-26."
        ),
    }

    # First compaction: original tool evidence is available.
    summary1 = compact([task, original])
    trusted_prior = [
        {
            "source_id": f"v1/m{idx}",
            "quote": quote,
            "key": key,
        }
        for idx, quote, key in
        guard.task_critical_tool_observations([task, original])
    ]
    assert "TrackingToken=TRK-7319" in summary1
    assert "LeadAuditor=AUD-RHEA-26" in summary1
    assert "[TOOL RESULT B0]" in summary1

    # Second compaction: original tool result is gone.
    # Only the first summary and a newer tool result remain.
    snapshot2 = [
        task,
        {
            "role": "user",
            "content": guard.MARKER + "\n" + summary1,
        },
        {
            "role": "user",
            "content": (
                "[TOOL RESULT B1] Final receipt: "
                "FinalReceipt=RCPT-8804."
            ),
        },
    ]

    # An old summary must not count as a new raw tool result.
    assert 1 not in guard.tool_results(snapshot2)

    summary2 = compact(snapshot2, trusted_prior_evidence=trusted_prior)

    # All previously observed evidence must remain available.
    assert "FinalReceipt=RCPT-8804" in summary2
    assert "TrackingToken=TRK-7319" in summary2
    assert "LeadAuditor=AUD-RHEA-26" in summary2

    # Preserve the original source identity, not just its values.
    assert "[TOOL RESULT B0]" in summary2

