"""Schema-constrained output contract for SLM context compaction.

Only server-side constrained decoding prevents malformed JSON tokens.
The validator still checks quote provenance and budget independently.
"""
import os

SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "tool_observations": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "source_message_index": {"type": "integer"},
                    "quote": {"type": "string", "minLength": 8, "maxLength": 160},
                },
                "required": ["source_message_index", "quote"],
                "additionalProperties": False,
            },
        },
        "unverified_claims": {
            "type": "array", "maxItems": 2,
            "items": {"type": "string", "maxLength": 120},
        },
        "remaining_work": {
            "type": "array", "maxItems": 2,
            "items": {"type": "string", "maxLength": 120},
        },
    },
    "required": ["tool_observations", "unverified_claims", "remaining_work"],
    "additionalProperties": False,
}


def enabled():
    return os.getenv("MIRO_SLM_STRUCTURED_JSON", "0").strip().lower() in (
        "1", "true", "yes", "on"
    )


def add_contract(body):
    """Create a new request body so caller state and test stubs are unchanged."""
    copied = dict(body)
    if enabled():
        copied["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "compacted_context",
                "strict": True,
                "schema": SUMMARY_SCHEMA,
            },
        }
    return copied


def check_shape(raw):
    """Validate the structural contract; evidence provenance is checked later."""
    import json
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError) as exc:
        raise ValueError("SLM did not return valid JSON") from exc
    if not isinstance(obj, dict) or set(obj) != set(SUMMARY_SCHEMA["required"]):
        raise ValueError("SLM JSON does not satisfy required summary keys")
    for key in ("unverified_claims", "remaining_work"):
        values = obj[key]
        if not isinstance(values, list) or len(values) > 2 or any(
            not isinstance(s, str) or len(s) > 120 for s in values
        ):
            raise ValueError(f"SLM JSON invalid {key}")
    observations = obj["tool_observations"]
    if not isinstance(observations, list) or len(observations) > 3:
        raise ValueError("SLM JSON invalid tool_observations")
    for item in observations:
        if (not isinstance(item, dict)
                or set(item) != {"source_message_index", "quote"}
                or type(item["source_message_index"]) is not int
                or not isinstance(item["quote"], str)
                or not 8 <= len(item["quote"]) <= 160):
            raise ValueError("SLM JSON invalid source observation")
    return obj
