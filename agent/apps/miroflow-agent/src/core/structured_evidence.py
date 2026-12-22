"""Experimental Method B: deterministic source-backed evidence selection.

This module is not connected to production compaction.
"""
import json
import re

from .evidence_guard import MARKER, tool_results

STOP = set("""
the and for are with what how many did was were published publish
in of to by on a an that which from this only their as is at it
its based report find use give determine current final
""".split())


def _terms(text):
    words = re.findall(r"[a-z]+|\d{4}", str(text).lower())
    return {
        w[:-1] if w.endswith("s") and len(w) > 4
        and not w.endswith("ss") else w
        for w in words if len(w) > 2 and w not in STOP
    }


def _verbatim(raw, value):
    if not isinstance(value, str) or not value:
        return ""
    if value in raw:
        return value
    for ascii_mode in (False, True):
        encoded = json.dumps(value, ensure_ascii=ascii_mode)[1:-1]
        if encoded in raw:
            return encoded
    return ""


def extract_units(snapshot):
    results = tool_results(snapshot)
    units = []

    for source, raw in results.items():
        seen = set()

        def add(title, quote, url="", origin="prose"):
            quote = _verbatim(raw, quote)
            if len(quote) < 8 or quote in seen:
                return
            seen.add(quote)
            units.append({
                "source": source,
                "title": _verbatim(raw, title),
                "quote": quote,
                "url": _verbatim(raw, url),
                "origin": origin,
            })

        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            parsed = None

        def visit(node, origin, depth=0):
            if depth > 10:
                return

            if isinstance(node, list):
                for i, item in enumerate(node):
                    visit(item, f"{origin}[{i}]", depth + 1)

            elif isinstance(node, dict):
                title = next((
                    node[k] for k in ("title", "name", "heading")
                    if isinstance(node.get(k), str)
                ), "")

                body = next((
                    node[k] for k in (
                        "snippet", "description", "summary",
                        "text", "content", "body"
                    )
                    if isinstance(node.get(k), str)
                ), None)

                url = next((
                    node[k] for k in ("link", "url")
                    if isinstance(node.get(k), str)
                ), "")

                if body:
                    add(title, body, url, origin)
                elif title and len(title.strip()) >= 8:
                    # Preserve a meaningful title-only record, but never
                    # fabricate a combined quotation from JSON fields.
                    add("", title, "", origin)

                for k, value in node.items():
                    if isinstance(value, (dict, list)):
                        visit(value, f"{origin}.{k}", depth + 1)

        if isinstance(parsed, (dict, list)):
            visit(parsed, "root")

        # Only plain prose may use passage splitting. Valid JSON
        # must be handled structurally. Malformed JSON-like output
        # is skipped rather than converted into arbitrary fragments.
        json_like = (
            raw.lstrip().startswith(("{", "[{"))
            or ('"organic"' in raw[:1000] and
                '"title"' in raw[:1000])
        )
        if parsed is None and not json_like:
            for line in raw.splitlines():
                sentences = re.split(
                    r"(?<=[.!?])\s+(?=[A-Z])", line
                )
                for sentence in sentences:
                    if len(sentence) <= 280:
                        add("", sentence)
                    else:
                        for start in range(0, len(sentence), 210):
                            add("", sentence[start:start + 280])

    return units


def _score(task, unit):
    wanted = _terms(task)

    score = (
        4 * len(wanted & _terms(unit["title"]))
        + 2 * len(wanted & _terms(unit["quote"]))
        + 0.4 * len(wanted & _terms(unit["url"]))
        + int(bool(re.search(r"\d", unit["quote"])))
    )

    # Penalize unrequested entity qualifiers such as a different
    # journal, product variant, organization, or publication.
    if "|" in unit["title"]:
        qualifier = unit["title"].rsplit("|", 1)[-1]
        score -= 6 * min(3, len(_terms(qualifier) - wanted))

    task_years = set(
        re.findall(r"\b(?:19|20)\d{2}\b", task)
    )
    evidence_years = set(
        re.findall(
            r"\b(?:19|20)\d{2}\b",
            unit["title"] + " " + unit["quote"]
        )
    )

    if task_years and evidence_years and not (
        task_years & evidence_years
    ):
        score -= 9

    return score


def format_unit(unit):
    prefix = f"Source m{unit['source']}: "
    pieces = []

    if unit["title"] and unit["title"] not in unit["quote"]:
        pieces.append(prefix + "title=" + unit["title"])

    pieces.append(prefix + "excerpt=" + unit["quote"])
    return "\n".join(pieces)


def select(snapshot, budget_chars=900, max_units=4):
    if budget_chars < 1 or max_units < 1:
        raise ValueError("Budget and max_units must be positive")

    task = next((
        m["content"] for m in snapshot
        if m.get("role") == "user"
        and isinstance(m.get("content"), str)
        and MARKER not in m["content"]
    ), "")

    if not task:
        return [], {"reason": "missing_task"}

    all_units = extract_units(snapshot)
    candidates = sorted(
        all_units,
        key=lambda u: (
            -_score(task, u), u["source"], u["origin"]
        )
    )

    selected = []
    covered = set()
    used = 0

    while candidates and len(selected) < max_units:
        best = None
        best_gain = float("-inf")

        for unit in candidates:
            if _score(task, unit) < 1:
                continue

            cost = len(format_unit(unit)) + 1
            if used + cost > budget_chars:
                continue

            overlap = (
                _terms(unit["title"] + " " + unit["quote"])
                & _terms(task)
            )
            new = overlap - covered

            # Distinct chronological observations must be preserved
            # when the task concerns original/final/amended values.
            chronology = (
                re.search(
                    r"\b(original|final|initial|amend|revis|"
                    r"supersed|replac|previous|updated|corrected)",
                    task, re.I
                )
                and re.search(
                    r"\b(initial|amend|revis|supersed|replac|"
                    r"previous|updated|corrected)",
                    unit["quote"], re.I
                )
            )

            # Two different numbers reported under the same record title
            # may be conflicting evidence rather than duplicates.
            same_entity_conflict = any(
                unit["title"]
                and unit["title"] == previous["title"]
                and set(re.findall(
                    r"\b\d+(?:\.\d+)?\b", unit["quote"]
                )) != set(re.findall(
                    r"\b\d+(?:\.\d+)?\b", previous["quote"]
                ))
                for previous in selected
            )

            if (
                selected and not new
                and not chronology
                and not same_entity_conflict
            ):
                continue

            gain = (
                _score(task, unit)
                + 1.5 * len(new)
                - 2 * len(overlap & covered)
            )

            if gain > best_gain:
                best = unit
                best_gain = gain

        if best is None:
            break

        selected.append(best)
        used += len(format_unit(best)) + 1
        covered |= (
            _terms(best["title"] + " " + best["quote"])
            & _terms(task)
        )
        candidates.remove(best)

    sources = tool_results(snapshot)

    if any(
        u["quote"] not in sources[u["source"]]
        or (
            u["title"]
            and u["title"] not in sources[u["source"]]
        )
        for u in selected
    ):
        raise ValueError("Source provenance violation")

    return selected, {
        "candidate_count": len(all_units),
        "selected_count": len(selected),
        "used_chars": used,
        "budget_chars": budget_chars,
        "unselected_candidates": len(candidates),
    }


def to_ledger(snapshot, selected, version):
    """Recheck quotations before transferring into trusted state."""
    sources = tool_results(snapshot)
    ledger = []

    for j, unit in enumerate(selected):
        raw = sources.get(unit["source"], "")

        for kind in ("title", "quote"):
            value = unit[kind]
            if not value:
                continue

            if value not in raw:
                raise ValueError(
                    "Cannot trust an unverified quotation"
                )

            if len(value) >= 8:
                ledger.append({
                    "source_id": (
                        f"v{version}/m{unit['source']}/"
                        f"u{j}/{kind}"
                    ),
                    "quote": value,
                    "key": f"structured_{kind}",
                })

    return ledger
