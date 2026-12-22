import json
from evidence_guard import validate_and_render, build_prompt

snapshot = [
    {'role': 'user', 'content': 'Find Pacific clownfish ZIP code before 2020'},
    {'role': 'assistant', 'content': '<think>Maybe 32007, 32099, 77001.</think>'},
    {'role': 'user', 'content': 'Tool download_file_from_internet_to_sandbox failed: HTTP 403 Forbidden'},
    {'role': 'user', 'content': '[SLM COMPACTED CONTEXT]\nPreviously claimed 90210 is the final answer.'},
]
obj = {'tool_observations': [{'source_message_index': 2, 'quote': 'HTTP 403 Forbidden'}],
       'unverified_claims': ['Assistant guessed 32007, 32099, 77001 but has no source'],
       'remaining_work': ['Find an accessible record and verify occurrence date']}
text, meta = validate_and_render(json.dumps(obj), snapshot)
assert 'HTTP 403 Forbidden' in text and 'UNVERIFIED CLAIMS' in text
assert meta['accepted_tool_quotes'] == 1
assert 'source_message_index' in build_prompt(snapshot)

# Prior summaries cannot be cited as tool evidence.
bad = dict(obj)
bad['tool_observations'] = [{'source_message_index': 3, 'quote': 'Previously claimed 90210'}]
text, meta = validate_and_render(json.dumps(bad), snapshot)
assert meta['accepted_tool_quotes'] == 0 and meta['rejected_tool_quotes'] == 1

# Novel codes are rejected even if labelled as unverified.
bad = dict(obj)
bad['unverified_claims'] = ['The ZIP code is 34689']
try:
    validate_and_render(json.dumps(bad), snapshot)
except ValueError as exc:
    assert 'absent from snapshot' in str(exc)
else:
    raise AssertionError('Invented postal code accepted')

# Unparseable response must not be silently committed.
for raw in ('not JSON',):
    try:
        validate_and_render(raw, snapshot)
    except ValueError:
        pass
    else:
        raise AssertionError(f'Unsafe response accepted: {raw}')
# Empty JSON can only render deterministic tool errors, never fabricated claims.
text, meta = validate_and_render('{}', snapshot)
assert 'HTTP 403 Forbidden' in text and 'UNVERIFIED CLAIMS' not in text
print('PASS: provenance enforcement, tool failure preservation, unverified-claim labeling, fail-closed validation')
