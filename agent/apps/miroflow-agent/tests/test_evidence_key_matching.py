"""Regression checks for task-critical field matching in source-backed evidence.

Fixtures below are synthetic *unit tests only*, never GAIA benchmark tasks.
"""
import importlib.util
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "src" / "core" / "evidence_guard.py"
spec = importlib.util.spec_from_file_location("evidence_guard_whole_key_test", PATH)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def source(task, result):
    return [
        {"role": "user", "content": task},
        {"role": "user", "content": result},
    ]


def required_keys(task, result):
    return [key for _, _, key in guard.task_critical_tool_observations(
        source(task, result)
    )]


def test_url_language_parameter_is_not_required_evidence():
    keys = required_keys(
        "What is the minimum number of page links from The Lord of the Rings "
        "to A Song of Ice and Fire on English Wikipedia?",
        "https://en.wikipedia.org/wiki/The_Lord_of_the_Rings?hl=en&lang=en "
        "Result: title=The Lord of the Rings",
    )
    assert "hl" not in keys
    assert "lang" not in keys
    assert "title" not in keys


def test_whole_words_not_substrings():
    assert not guard._task_relevant_key("name", "Give the surname.", {"give", "the", "surname"})
    assert not guard._task_relevant_key("hl", "Which links?", {"which", "links"})
    assert not guard._task_relevant_key("lang", "Explain the language settings.", {"explain", "the", "language", "settings"})


def test_requested_snake_case_and_camel_case_fields_are_preserved():
    # Separate source messages avoid the production guard's intentional
    # one-quotation-per-identical-source-text deduplication.
    snapshot = [
        {"role": "user", "content":
         "Report the tracking token, approved units and FinalReceipt."},
        {"role": "user", "content": "TrackingToken=TRK-7319"},
        {"role": "user", "content": "approved_units=37"},
        {"role": "user", "content": "FinalReceipt=RCPT-8804"},
    ]
    keys = [key for _, _, key in guard.task_critical_tool_observations(snapshot)]
    assert set(keys) == {"TrackingToken", "approved_units", "FinalReceipt"}


def test_repeated_identical_source_quote_is_deduplicated():
    keys = required_keys(
        "Report the tracking token, approved units and FinalReceipt.",
        "TrackingToken=TRK-7319; approved_units=37; FinalReceipt=RCPT-8804.",
    )
    assert keys == ["TrackingToken"]


def test_exact_single_field_name_is_preserved():
    keys = required_keys("Find the approver name.", "name=Hale; hl=en")
    assert keys == ["name"]


def test_separated_multiword_field_does_not_match_unrelated_words():
    keys = required_keys(
        "The units are approved by the auditor.",
        "ApprovedUnits=42; source_id=abc",
    )
    assert keys == []
