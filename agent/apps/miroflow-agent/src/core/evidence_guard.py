"""Evidence-aware, conservative validation for MiroFlow SLM context summaries.

No generated statement is promoted to a verified fact. Tool observations are
verbatim quotations backed by original tool-result messages in the snapshot.
"""
import json
import re

MARKER = '[SLM COMPACTED CONTEXT]'
ZIP_RE = re.compile(r'(?<!\d)\d{5}(?!\d)')

# A tool failure is recognised by how the tools report it, never by words in
# the returned text: a page or program output can legitimately contain
# "error", "no error", "timeout" or "500". MiroFlow's MCP servers start a
# failure with "[ERROR]"; the tool manager, output formatter and MCP argument
# validation use the other prefixes below. E2B Python results end with their
# error field, which reads "Error: None" when the code ran without raising.
# The Jina reader reports a failed page load in its header, before
# "Markdown Content:".
_TOOL_ERROR_PREFIX_RE = re.compile(
    r'(?:\[ERROR\]|Error: |Error executing tool|Unknown tool:'
    r'|Input validation error:'
    r'|Tool call to \S+ on \S+ failed\. Error:)'
)
_PYTHON_ERROR_FIELD = ', Error: '
_READER_HTTP_ERROR_RE = re.compile(
    r'^Warning: Target URL returned error \d{3}\b.*$', re.M
)


def tool_error_excerpt(content, max_chars=170):
    """Return a short excerpt when a tool result reports a failure, else None."""
    if not isinstance(content, str):
        return None
    text = content.lstrip()
    if _TOOL_ERROR_PREFIX_RE.match(text):
        return ' '.join(text.split())[:max_chars] or None
    if text.startswith('Execution('):
        position = text.rfind(_PYTHON_ERROR_FIELD)
        if position != -1:
            field = text[position + 2:]
            if not field.startswith('Error: None'):
                return ' '.join(field.split())[:max_chars] or None
    if text.startswith('Title:'):
        header = text.split('Markdown Content:', 1)[0]
        match = _READER_HTTP_ERROR_RE.search(header)
        if match:
            return ' '.join(match.group(0).split())[:max_chars]
    return None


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

def deterministic_evidence_fallback(
    snapshot,
    max_items=3,
    max_quote_chars=220,
):
    """Preserve bounded, exact tool-output excerpts.

    Quotes prove only what a tool returned, not factual correctness.
    """
    results = tool_results(snapshot)
    candidates = []

    value_pattern = re.compile(
        r'https?://[^\s<>"\']+'
        r'|(?<!\w)[A-Za-z][A-Za-z0-9_-]*-\d+[A-Za-z0-9_-]*'
        r'|(?<!\w)\d+(?:\.\d+)?(?!\w)'
    )

    for idx, content in results.items():
        if not isinstance(content, str) or not content.strip():
            continue

        if tool_error_excerpt(content):
            # Failures are retained separately as error excerpts.
            continue

        matches = list(value_pattern.finditer(content))
        if not matches:
            continue

        # Prefer evidence near the end of a long result rather
        # than blindly keeping its opening characters.
        match = matches[-1]

        half_window = max_quote_chars // 2
        start = max(0, match.start() - half_window)
        end = min(len(content), start + max_quote_chars)
        start = max(0, end - max_quote_chars)

        quote = content[start:end].strip()

        if len(quote) < 8:
            continue

        # Confirm exact provenance before accepting the quotation.
        if quote not in content:
            continue

        candidates.append((idx, quote))

    return candidates[-max_items:]


# Task-aware evidence is selected only from original source messages. The task
# is used to select field NAMES; ground-truth values are never consulted.
FIELD_ASSIGNMENT_RE = re.compile(
    r'(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_]{1,63})\s*=\s*'
    r'([A-Za-z0-9][A-Za-z0-9._:/-]*)'
)


def _task_text(snapshot):
    for message in snapshot:
        if message.get('role') != 'user':
            continue
        content = message.get('content', '')
        if isinstance(content, str) and MARKER not in content:
            return content
    return ''


def _field_words(value):
    """Tokenize snake_case, CamelCase and prose without collapsing boundaries."""
    spaced = re.sub(r'([a-z0-9])([A-Z])', r'\1 \2', str(value))
    spaced = re.sub(r'([A-Z])([A-Z][a-z])', r'\1 \2', spaced)
    return re.findall(r'[a-z]+|\d+', spaced.lower())


def _task_relevant_key(key, task, task_words):
    """Match complete requested fields, never URL fragments or short substrings.

    A single component such as 'name' must be an entire task word. Multiword
    labels such as ApprovedUnits match only adjacent task words ('approved
    units'), preventing accidental hits on unrelated words.
    """
    parts = _field_words(key)
    if not parts or len(''.join(parts)) < 4:
        return False
    words = _field_words(task)
    width = len(parts)
    return any(words[i:i + width] == parts
               for i in range(len(words) - width + 1))


def task_critical_tool_observations(snapshot, max_quote_chars=300):
    """Select literal, source-indexed field observations relevant to the task.

    Preserve multiple chronological values of a field, including amendments.
    Selection is keyed off the original task and observed key=value labels,
    not off known correct answers or a generated prior summary.
    """
    task = _task_text(snapshot)
    task_words = set(re.findall(r'[a-z]+', task.lower()))
    chosen = []
    for idx, content in tool_results(snapshot).items():
        if not content.strip() or tool_error_excerpt(content):
            continue
        seen_in_message = set()
        for match in FIELD_ASSIGNMENT_RE.finditer(content):
            key = match.group(1)
            if not _task_relevant_key(key, task, task_words):
                continue
            if len(content) <= max_quote_chars:
                quote = content
            else:
                start = max(0, match.start() - 75)
                end = min(len(content), start + max_quote_chars)
                quote = content[start:end]
            if quote not in seen_in_message:
                chosen.append((idx, quote, key))
                seen_in_message.add(quote)
    return chosen


class EvidenceBudgetExceeded(ValueError):
    """A validated required-evidence view cannot fit the summary char budget."""

    def __init__(self, message, *, required_chars, budget_chars,
                 required_quotes=None, required_error_excerpts=None):
        super().__init__(message)
        self.required_chars = required_chars
        self.budget_chars = budget_chars
        self.required_quotes = required_quotes
        self.required_error_excerpts = required_error_excerpts


def _validate_and_render_audited(raw, snapshot, max_summary_chars=None, *, trusted_prior_evidence=()):
    """Render only source-backed evidence, with mandatory task-field coverage.

    Require room for all observable task-critical source excerpts. Generated
    claims remain unverified; absent original observations are never invented.
    """
    obj = _parse_json(raw)
    results = tool_results(snapshot)
    historical_text = json.dumps(snapshot, ensure_ascii=False, default=str)
    observed_zips = set(ZIP_RE.findall(historical_text))

    observations = obj.get('tool_observations', [])
    if not isinstance(observations, list):
        raise ValueError('tool_observations must be a list')
    slm_supported = []
    rejected = 0
    for item in observations[:12]:
        if not isinstance(item, dict):
            rejected += 1
            continue
        idx, quote = item.get('source_message_index'), item.get('quote')
        if (type(idx) is int and idx in results and isinstance(quote, str)
                and 8 <= len(quote) <= 300 and quote in results[idx]):
            if (idx, quote) not in slm_supported:
                slm_supported.append((idx, quote))
        else:
            rejected += 1

    # Required evidence is independently re-extracted from the source snapshot.
    # It takes precedence over recency-based SLM snippets and speculative notes.
    mandatory = []
    relevant_keys = set()
    # Only the compactor may supply this ledger. These quotations
    # were checked against original tool results before an earlier
    # successful commit. Never reconstruct it from summary text.
    for entry in trusted_prior_evidence:
        if not isinstance(entry, dict):
            raise ValueError("Invalid trusted evidence record")

        source_id = entry.get("source_id")
        quote = entry.get("quote")
        key = entry.get("key")

        if not (
            isinstance(source_id, str) and source_id
            and isinstance(quote, str) and len(quote) >= 8
            and isinstance(key, str) and key
        ):
            raise ValueError("Malformed trusted evidence record")

        record = (source_id, quote)
        if record not in mandatory:
            mandatory.append(record)
        relevant_keys.add(key)

    for idx, quote, key in task_critical_tool_observations(snapshot):
        relevant_keys.add(key)
        if (idx, quote) not in mandatory:
            mandatory.append((idx, quote))

    restored = sum(
        not any(idx == supplied_idx and quote in supplied_quote
                for supplied_idx, supplied_quote in slm_supported)
        for idx, quote in mandatory
    )
    optional_quotes = [
        (idx, quote) for idx, quote in slm_supported
        if not any(idx == req_idx and quote in req_quote
                   for req_idx, req_quote in mandatory)
    ]
    if not mandatory and not optional_quotes:
        optional_quotes = deterministic_evidence_fallback(snapshot)
    optional_quotes = list(dict.fromkeys(optional_quotes))

    uncertain = _str_list(obj, 'unverified_claims', max_items=8)
    next_actions = _str_list(obj, 'remaining_work', max_items=6)
    new_codes = [z for value in uncertain + next_actions
                 for z in ZIP_RE.findall(value) if z not in observed_zips]
    if new_codes:
        raise ValueError(
            f'SLM introduced postal codes absent from snapshot: {sorted(set(new_codes))}'
        )

    errors = []
    for idx, result in results.items():
        excerpt = tool_error_excerpt(result)
        if excerpt:
            errors.append((idx, excerpt))
        if len(errors) >= 8:
            break

    def render(quotes, claims, actions):
        sections = [
            '[EVIDENCE-AWARE SLM STATE]',
            'These are historical notes, not verified answers. Tool outputs may also be incorrect.',
            'Do not present unverified claims as established facts.',
        ]
        if errors:
            sections += ['Observed tool errors or warnings (verbatim excerpts):']
            sections += [f'- Tool-result message {idx}: {excerpt}'
                         for idx, excerpt in errors]
        else:
            sections += [
                'Observed tool errors: none reported by the tools '
                '(not proof of successful retrieval).'
            ]
        if quotes:
            sections += [
                'Other recorded tool observations '
                '(verbatim excerpts; not independently validated):'
            ]
            sections += [
                (
                    f'- Tool-result message {idx}: {quote}'
                    if type(idx) is int
                    else f'- Original tool-result {idx}: {quote}'
                )
                for idx, quote in quotes]
        if claims:
            sections += ['UNVERIFIED CLAIMS (not evidence; verify before answering):']
            sections += [f'- {claim}' for claim in claims]
        if actions:
            sections += ['Remaining work proposed by summarizer (not independently validated):']
            sections += [f'- {action}' for action in actions]
        return '\n'.join(sections)

    if not (errors or mandatory or optional_quotes or uncertain or next_actions):
        raise ValueError('Summary has no usable state')

    if max_summary_chars is not None:
        if type(max_summary_chars) is not int or max_summary_chars < 1:
            raise ValueError('max_summary_chars must be a positive integer')
        # Optional claims must never crowd out required source observations.
        essential = render(mandatory, [], [])
        if len(essential) > max_summary_chars:
            raise EvidenceBudgetExceeded(
                'Required evidence exceeds summary budget',
                required_chars=len(essential),
                budget_chars=max_summary_chars,
                required_quotes=len(mandatory),
                required_error_excerpts=len(errors),
            )

    kept_optional = list(optional_quotes)
    kept_claims = list(uncertain)
    kept_actions = list(next_actions)
    summary = render(mandatory + kept_optional, kept_claims, kept_actions)
    if max_summary_chars is not None:
        for group in (kept_actions, kept_claims, kept_optional):
            while len(summary) > max_summary_chars and group:
                group.pop()
                summary = render(mandatory + kept_optional, kept_claims, kept_actions)
        if len(summary) > max_summary_chars:
            raise ValueError('Summary budget exceeded by required evidence')

    supported = mandatory + kept_optional
    return summary, {
        'accepted_tool_quotes': len(supported),
        'rejected_tool_quotes': rejected,
        'required_tool_quotes': len(mandatory),
        'required_source_fields': sorted(relevant_keys),
        'restored_tool_quotes': restored,
        'recorded_error_excerpts': len(errors),
        'unverified_claims': len(kept_claims),
        'remaining_actions': len(kept_actions),
        'dropped_optional_tool_quotes': len(optional_quotes) - len(kept_optional),
        'dropped_unverified_claims': len(uncertain) - len(kept_claims),
        'dropped_remaining_actions': len(next_actions) - len(kept_actions),
        'summary_chars': len(summary),
        'max_summary_chars': max_summary_chars,
        'new_zip_codes_rejected': 0,
        'policy': 'task-critical-source-excerpts_unverified-claims_fail-closed-v2',
    }



# CSE597 EVIDENCE-ONLY PRESENTATION PATCH v1
# Only validated source material is rendered to the main model.  The original
# validator retains control of all source checks and trusted-ledger handling.
def _source_evidence_view(validated_summary):
    """Extract ONLY the validated source-backed sections from rendered state.

    This operates on the output of _validate_and_render_audited, NOT the raw
    SLM response. It therefore cannot turn an SLM claim into new tool evidence.
    Labels and verbatim quotations survive unchanged.
    """
    observed = []
    errors = []
    section = None
    for line in validated_summary.splitlines():
        stripped = line.strip()
        if stripped.startswith((
            'Other recorded tool observations',
            'Preserved verbatim excerpts from original tool-result messages',
        )):
            section = 'observed'
            continue
        if stripped.startswith('Observed tool errors or warnings'):
            section = 'errors'
            continue
        if stripped.startswith((
            'UNVERIFIED CLAIMS', 'Remaining work proposed',
            'Observed tool errors: none', '[EVIDENCE-AWARE SLM STATE]',
        )):
            section = None
            continue
        if not stripped:
            continue
        if stripped.startswith('- ') and section == 'observed':
            observed.append(stripped)
        elif stripped.startswith('- ') and section == 'errors':
            errors.append(stripped)

    if not observed and not errors:
        raise ValueError('Summary has no usable source-backed evidence or tool errors')

    lines = []
    if observed:
        lines.append('Preserved verbatim excerpts from original tool-result messages '
                     '(with source labels, not independent verification):')
        # Keep the legacy heading so retention-audit parsers still recognize
        # source-quote lines without misclassifying them as SLM assertions.
        lines.append('Other recorded tool observations:')
        lines.extend(observed)
    if errors:
        lines.append('Observed tool errors or warnings (verbatim excerpts):')
        lines.extend(errors)
    return '\n'.join(lines)


def _collapse_identical_evidence_lines(summary):
    """Collapse exact duplicate observations only in the model-facing view.

    The trusted ledger remains intact; preserve distinct or conflicting quotes.
    """
    seen = {}
    kept = []
    duplicate_sources = {}
    in_observations = False
    for line in summary.splitlines():
        if line == 'Other recorded tool observations:':
            in_observations = True
            kept.append(line)
            continue
        if line.startswith('Observed tool errors or warnings'):
            in_observations = False
        match = re.match(
            r'^- (?:Original tool-result |Tool-result message )([^:]+): (.+)$',
            line,
        ) if in_observations else None
        if not match:
            kept.append(line)
            continue
        source_id, quote = match.groups()
        if quote not in seen:
            seen[quote] = source_id
            kept.append(line)
        else:
            duplicate_sources.setdefault(seen[quote], []).append(source_id)

    collapsed = '\n'.join(kept)
    audit = {
        'presentation_exact_duplicates_removed': sum(
            len(v) for v in duplicate_sources.values()
        ),
        'presentation_chars_saved': len(summary) - len(collapsed),
        'presentation_duplicate_source_ids': duplicate_sources,
    }
    return collapsed, audit

def _task_aware_bounded_view(summary, snapshot, trusted_prior_evidence,
                             max_chars):
    """Select a bounded view of validated source excerpts, without ledger edits.

    Required task fields and tool errors are never dropped. Optional excerpts
    are ranked deterministically using words in the original task.
    """
    if max_chars is None:
        return summary, {
            'task_view_selected_quotes': None,
            'task_view_omitted_quotes': 0,
        }

    task = _task_text(snapshot)
    terms = {
        word for word in re.findall(r'[a-z]{3,}|\d{4}', task.lower())
        if word not in {'what', 'which', 'when', 'where', 'with', 'from',
                        'were', 'that', 'this', 'have', 'does', 'into'}
    }
    # Keep task-field observations source-backed: a verified tool quote can
    # appear as a substring in a longer deduplicated/extracted line.
    critical = {
        (idx, quote)
        for idx, quote, _ in task_critical_tool_observations(snapshot)
    }
    # Protect at most two verified structured quotations whose text closely
    # overlaps the original task. Other structured records remain optional.
    critical_sources = set()
    structured_candidates = []
    for entry in trusted_prior_evidence:
        if not isinstance(entry, dict):
            continue
        source_id, quote, key = (
            entry.get('source_id'), entry.get('quote'), entry.get('key')
        )
        if not all(isinstance(v, str) for v in (source_id, quote, key)):
            continue
        record = (source_id, quote)
        if not key.startswith('structured_'):
            critical_sources.add(record)
            continue
        if key != 'structured_quote':
            continue
        words = set(re.findall(r'[a-z]{3,}|\d{4}', quote.lower()))
        match_count = len(terms & words)
        if match_count >= 2:
            structured_candidates.append((-match_count, source_id, quote))
    structured_candidates.sort()
    critical_sources.update(
        (source_id, quote)
        for _, source_id, quote in structured_candidates[:2]
    )

    observed = []
    error_lines = []
    section = None
    for line in summary.splitlines():
        if line == 'Other recorded tool observations:':
            section = 'observations'
            continue
        if line.startswith('Observed tool errors or warnings'):
            section = 'errors'
            continue
        if not line.startswith('- '):
            continue
        if section == 'errors':
            error_lines.append(line)
        elif section == 'observations':
            observed.append(line)

    if not observed and not error_lines:
        raise ValueError('Summary has no usable source-backed evidence or tool errors')

    mandatory = []
    optional = []
    for index, line in enumerate(observed):
        match = re.match(
            r'^- (?:Original tool-result |Tool-result message )([^:]+): (.*)$',
            line,
        )
        if not match:
            mandatory.append((index, line))
            continue
        source_id, quote = match.groups()
        # Preserve original task-field observations even when the final
        # view contains a shortened or overlapping verified passage. An
        # exact source index is required; never promote merely similar text.
        direct_critical = (
            source_id.isdecimal()
            and any(
                int(source_id) == idx
                and (quote in required or required in quote)
                for idx, required in critical
            )
        )
        is_critical = (
            (source_id, quote) in critical_sources
            or direct_critical
        )
        if is_critical:
            mandatory.append((index, line))
            continue

        words = set(re.findall(r'[a-z]{3,}|\d{4}', quote.lower()))
        overlap = len(terms & words)
        value_bonus = 3 if re.search(
            r'\b\d{1,2}:\d{2}\s*(?:am|pm)\b', quote, re.I
        ) else (1 if re.search(r'\d', quote) else 0)
        title_penalty = 2 if source_id.endswith('/title') else 0
        optional.append((
            -(4 * overlap + value_bonus - title_penalty),
            index, line, source_id,
        ))

    def render(lines):
        if not lines and not error_lines:
            return ''
        parts = []
        if lines:
            parts.extend([
                'Preserved source-backed tool excerpts (not independently verified):',
                'Other recorded tool observations:',
            ])
            parts.extend(lines)
        if error_lines:
            parts.append('Observed tool errors or warnings (verbatim excerpts):')
            parts.extend(error_lines)
        return '\n'.join(parts)

    chosen = list(mandatory)
    base = render([line for _, line in sorted(chosen)])
    if len(base) > max_chars:
        raise EvidenceBudgetExceeded(
            'Required task-field evidence exceeds bounded view budget',
            required_chars=len(base), budget_chars=max_chars,
            required_quotes=len(mandatory),
            required_error_excerpts=len(error_lines),
        )

    optional.sort()
    omitted = []
    for _neg_score, index, line, source_id in optional:
        trial = sorted(chosen + [(index, line)])
        candidate = render([part for _, part in trial])
        if len(candidate) <= max_chars:
            chosen = trial
        else:
            omitted.append(source_id)

    result = render([line for _, line in sorted(chosen)])
    if not result:
        raise ValueError('Bounded task-aware view has no usable evidence')
    return result, {
        'task_view_total_quotes': len(observed),
        'task_view_selected_quotes': len(chosen),
        'task_view_required_quotes': len(mandatory),
        'task_view_omitted_quotes': len(omitted),
        'task_view_omitted_source_ids': omitted,
        'task_view_chars_saved': len(summary) - len(result),
        'task_view_policy': 'relevance-ranked-verified-ledger-and-task-fields-v2',
    }


def validate_and_render(raw, snapshot, *args, **kwargs):
    """Validate source evidence before optional exact-text presentation dedup."""
    budget = kwargs.get('max_summary_chars', args[0] if args else None)
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError('max_summary_chars must be a positive integer')

    # Presentation-only option: never forward it to the source validator.
    collapse_exact = kwargs.pop('collapse_identical_evidence', False)
    if type(collapse_exact) is not bool:
        raise ValueError('collapse_identical_evidence must be a boolean')
    bounded_view = kwargs.pop('task_aware_bounded_view', False)
    if type(bounded_view) is not bool:
        raise ValueError('task_aware_bounded_view must be a boolean')

    audited_args = list(args)
    audited_kwargs = dict(kwargs)
    if (collapse_exact or bounded_view) and budget is not None:
        # The renderer's mandatory evidence guard operates on expanded lines.
        # Only the verified and deduplicated presentation must fit the budget.
        if audited_args:
            audited_args[0] = None
        if 'max_summary_chars' in audited_kwargs:
            audited_kwargs['max_summary_chars'] = None

    try:
        old_summary, audit = _validate_and_render_audited(
            raw, snapshot, *audited_args, **audited_kwargs
        )
    except ValueError as exc:
        # Preserve legacy fallback for warning-header overhead. The source
        # validator runs again without the presentation budget, not without
        # citation or content verification.
        reason = str(exc).lower()
        if budget is None or not any(token in reason for token in (
            'summary budget', 'summary limit', 'required evidence exceeds',
        )):
            raise
        retry_args = list(args)
        retry_kwargs = dict(kwargs)
        if retry_args:
            retry_args[0] = None
        if 'max_summary_chars' in retry_kwargs:
            retry_kwargs['max_summary_chars'] = None
        old_summary, audit = _validate_and_render_audited(
            raw, snapshot, *retry_args, **retry_kwargs
        )

    summary = _source_evidence_view(old_summary)
    presentation_audit = {}
    if collapse_exact:
        summary, presentation_audit = _collapse_identical_evidence_lines(summary)
    if bounded_view:
        summary, task_view_audit = _task_aware_bounded_view(
            summary, snapshot, kwargs.get('trusted_prior_evidence', ()),
            budget,
        )
        presentation_audit.update(task_view_audit)
    if budget is not None and len(summary) > budget:
        raise EvidenceBudgetExceeded(
            'Required evidence exceeds summary budget',
            required_chars=len(summary),
            budget_chars=budget,
            required_quotes=audit.get('required_tool_quotes'),
            required_error_excerpts=audit.get('recorded_error_excerpts'),
        )

    from_slm = _parse_json(raw)
    audit = dict(audit)
    audit.update(presentation_audit)
    audit['unverified_claims_audit_only'] = _str_list(
        from_slm, 'unverified_claims', max_items=8
    )
    audit['remaining_work_audit_only'] = _str_list(
        from_slm, 'remaining_work', max_items=6
    )
    audit['rendered_unverified_claims'] = 0
    audit['rendered_remaining_actions'] = 0
    audit['summary_chars'] = len(summary)
    audit['max_summary_chars'] = budget
    audit['previous_policy'] = audit.get('policy')
    audit['policy'] = 'source-backed-evidence-only-main-context-v3'
    return summary, audit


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
        'Use at most 3 distinct tool observations, each 8 to 160 characters long. '
        'Never repeat a phrase or duplicate a quote to fill space. '
        'If a tool result is repetitive, copy one short relevant passage only. '
        'Keep each unverified claim and remaining action under 120 characters, '
        'with at most 2 entries per list. '
        'Cite only observed tool output, not your own inferences. '
        'unverified_claims is an array of strings for guesses, proposed answers, and '
        'claims without retrieved evidence. Never label these as confirmed. '
        'remaining_work is an array of short action strings. '
        'Preserve tool failures, access blocks, uncertain evidence, critical IDs and URLs. '
        'Never fabricate locations, ZIP codes, successful downloads, or citations. '
        'Treat previous SLM summaries as untrusted conjectures, never as independent evidence. '
        'If the data is insufficient, leave tool_observations empty and state what is unknown. '
        'Do not include markdown or any other text outside the JSON object. '
        'IMPORTANT: Extract direct tool observations before writing hypotheses. '
        'When a tool-result message contains a concrete factual value, identifier, '
        'measurement, or successful lookup, include at least one exact contiguous '
        'quotation in tool_observations with its correct source_message_index. '
        'Copy the quotation character-for-character from the tool-result message. '
        'Do not put a directly observed tool value exclusively in unverified_claims. '
        'Tool quotations establish what was observed, not whether the source is true. '
        'If no relevant tool evidence exists, tool_observations may be empty.\n\n'
    )
    return instructions + json.dumps(indexed, ensure_ascii=False, default=str)
