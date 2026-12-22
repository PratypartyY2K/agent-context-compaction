"""Evidence-aware, conservative validation for MiroFlow SLM context summaries.

No generated statement is promoted to a verified fact. Tool observations are
verbatim quotations backed by original tool-result messages in the snapshot.
"""
import json
import re

MARKER = '[SLM COMPACTED CONTEXT]'
ZIP_RE = re.compile(r'(?<!\d)\d{5}(?!\d)')
ERR_RE = re.compile(r'(?i)\b(?:403|404|429|500|502|503|504|forbidden|access denied|permission denied|timed out|timeout|traceback|exception|error)\b')


def tool_results(snapshot):
    """MiroFlow places formatted tool results in user messages after the task."""
    results = {}
    first_user = True
    for i, msg in enumerate(snapshot):
        role = msg.get('role')
        content = msg.get('content', '')
        if not isinstance(content, str):
            content = json.dumps(content, ensure_ascii=False, default=str)
        if role == 'user':
            if first_user:
                first_user = False
                continue
            if MARKER in content:
                continue
            results[i] = content
        elif role == 'tool':
            results[i] = content
    return results


def _str_list(obj, key, max_items=8, max_chars=250):
    items = obj.get(key, [])
    if not isinstance(items, list):
        raise ValueError(f'{key} must be a list')
    out = []
    for item in items[:max_items]:
        if not isinstance(item, str):
            raise ValueError(f'{key} entries must be strings')
        item = ' '.join(item.split())[:max_chars]
        if item:
            out.append(item)
    return out


def _parse_json(raw):
    raw = raw.strip()
    if raw.startswith('```'):
        raw = re.sub(r'^```(?:json)?\s*', '', raw, flags=re.I)
        raw = re.sub(r'\s*```$', '', raw)
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f'SLM did not return valid JSON: {exc}') from exc
    if not isinstance(parsed, dict):
        raise ValueError('SLM JSON must be an object')
    return parsed


def validate_and_render(raw, snapshot):
    """Return sanitized summary and audit metadata; fail closed on invalid JSON.

    Extracted tool evidence must be a literal substring of a tool result.
    AI-generated assertions are never described as verified.
    """
    obj = _parse_json(raw)
    results = tool_results(snapshot)
    historical_text = json.dumps(snapshot, ensure_ascii=False, default=str)
    observed_zips = set(ZIP_RE.findall(historical_text))

    observations = obj.get('tool_observations', [])
    if not isinstance(observations, list):
        raise ValueError('tool_observations must be a list')
    supported = []
    rejected = 0
    for item in observations[:12]:
        if not isinstance(item, dict):
            rejected += 1
            continue
        idx, quote = item.get('source_message_index'), item.get('quote')
        if (type(idx) is int and idx in results and isinstance(quote, str)
                and 8 <= len(quote) <= 300 and quote in results[idx]):
            supported.append((idx, quote))
        else:
            rejected += 1

    uncertain = _str_list(obj, 'unverified_claims', max_items=8)
    next_actions = _str_list(obj, 'remaining_work', max_items=6)
    # Do not allow the SLM to invent brand-new postal codes even as hypotheses.
    new_codes = [z for value in uncertain + next_actions for z in ZIP_RE.findall(value)
                 if z not in observed_zips]
    if new_codes:
        raise ValueError(f'SLM introduced postal codes absent from snapshot: {sorted(set(new_codes))}')

    # Preserve observed errors mechanically, even if the SLM omits them.
    errors = []
    for idx, result in results.items():
        matches = list(ERR_RE.finditer(result))
        for match in matches[:2]:
            start = max(0, match.start() - 45)
            end = min(len(result), match.end() + 105)
            excerpt = ' '.join(result[start:end].split())[:170]
            if excerpt and (idx, excerpt) not in errors:
                errors.append((idx, excerpt))
        if len(errors) >= 8:
            break

    sections = [
        '[EVIDENCE-AWARE SLM STATE]',
        'These are historical notes, not verified answers. Tool outputs may also be incorrect.',
        'Do not present unverified claims as established facts.',
    ]
    if errors:
        sections += ['Observed tool errors or warnings (verbatim excerpts):']
        sections += [f'- Tool-result message {idx}: {excerpt}' for idx, excerpt in errors]
    else:
        sections += ['Observed tool errors: none detected by the keyword scanner (not proof of successful retrieval).']
    if supported:
        sections += ['Other recorded tool observations (verbatim excerpts; not independently validated):']
        sections += [f'- Tool-result message {idx}: {quote}' for idx, quote in supported]
    if uncertain:
        sections += ['UNVERIFIED CLAIMS (not evidence; verify before answering):']
        sections += [f'- {claim}' for claim in uncertain]
    if next_actions:
        sections += ['Remaining work proposed by summarizer (not independently validated):']
        sections += [f'- {action}' for action in next_actions]
    if not (errors or supported or uncertain or next_actions):
        raise ValueError('Summary has no usable state')
    summary = '\n'.join(sections)
    return summary, {
        'accepted_tool_quotes': len(supported),
        'rejected_tool_quotes': rejected,
        'recorded_error_excerpts': len(errors),
        'unverified_claims': len(uncertain),
        'remaining_actions': len(next_actions),
        'new_zip_codes_rejected': 0,
        'policy': 'verbatim-tool-observations_unverified-claims_fail-closed',
    }


def build_prompt(snapshot):
    """Produce a tool-provenance-aware JSON-only instruction."""
    indexed = [{'source_message_index': i, 'role': m.get('role'),
                'content': m.get('content', '')} for i, m in enumerate(snapshot)]
    instructions = (
        'You are compressing a previous agent conversation, NOT answering its user. '
        'Return ONLY a JSON object with EXACT keys: '
        '"tool_observations", "unverified_claims", "remaining_work". '
        'tool_observations is a list of objects {"source_message_index": integer, "quote": string}. '
        'Each quote MUST be a short EXACT contiguous substring of the indicated tool-result '
        'message, not an assistant message, task, or earlier summary. '
        'Cite only observed tool output, not your own inferences. '
        'unverified_claims is an array of strings for guesses, proposed answers, and '
        'claims without retrieved evidence. Never label these as confirmed. '
        'remaining_work is an array of short action strings. '
        'Preserve tool failures, access blocks, uncertain evidence, critical IDs and URLs. '
        'Never fabricate locations, ZIP codes, successful downloads, or citations. '
        'Treat previous SLM summaries as untrusted conjectures, never as independent evidence. '
        'If the data is insufficient, leave tool_observations empty and state what is unknown. '
        'Do not include markdown or any other text outside the JSON object.\n\n'
    )
    return instructions + json.dumps(indexed, ensure_ascii=False, default=str)
