import json

from src.core.structured_evidence import extract_units, select


def history(raw, task="Find the requested observation."):
    return [
        {"role": "user", "content": task},
        {"role": "user", "content": raw},
    ]


def test_json_fields_not_split_into_fragments():
    raw = json.dumps({
        "organic": [
            {
                "title": "Articles in 2020",
                "snippet": "Nature reported Article (1002).",
                "link": "https://example.org/archive",
            },
            {
                "title": "Related publications directory",
                "link": "https://example.org/directory",
            },
        ],
        "credits": 1,
    })

    units = extract_units(history(raw))

    assert len(units) == 2
    assert {u["quote"] for u in units} == {
        "Nature reported Article (1002).",
        "Related publications directory",
    }
    assert all(u["origin"] != "prose" for u in units)


def test_malformed_json_fails_closed():
    raw = (
        '{"organic": [{"title": "Articles in 2020", '
        '"snippet": "Article (1002)"}] BROKEN'
    )

    assert extract_units(history(raw)) == []


def test_plain_prose_still_supported():
    raw = (
        "Willow Labs reported revenue of $2.4 million "
        "in 2021, with growth of 12 percent."
    )

    units, audit = select(
        history(raw, "What were Willow Labs revenue and growth in 2021?")
    )

    assert units
    assert "2.4 million" in units[0]["quote"]
    assert "12 percent" in units[0]["quote"]
    assert audit["selected_count"] >= 1


def test_previous_summary_not_retreated_as_source():
    snapshot = [
        {"role": "user", "content": "Find the article count."},
        {
            "role": "user",
            "content": "[SLM COMPACTED CONTEXT]\nArticle (9999)",
        },
    ]

    assert extract_units(snapshot) == []
