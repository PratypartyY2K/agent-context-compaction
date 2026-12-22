import importlib.util
import os
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location('tool_result_processor', Path(__file__).with_name('tool_result_processor.py'))
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

with tempfile.TemporaryDirectory() as d:
    os.environ['MIRO_CONTEXT_TRACE_DIR'] = d
    os.environ['MIRO_TOOL_RESULT_GUARD_ENABLED'] = '1'
    os.environ['MIRO_TOOL_RESULT_MAX_TOKENS'] = '500'
    html = '<!DOCTYPE html><html><head><style>' + 'x'*15000 + '</style><script>' + 'y'*8000 + '</script></head><body><h1>Search results</h1><a href="https://example.org/record">Occurrence record</a><p>HTTP 403 from USGS</p></body></html>'
    text = "CommandResult(stderr='', stdout=" + repr(html) + ')'
    got = m.bound_tool_result({'type':'text','text':text}, task_id='task1',turn=8,tool_name='run_python_code')
    assert len(got['text']) < len(text)/4, len(got['text'])
    assert 'Occurrence record' in got['text'] and 'https://example.org/record' in got['text']
    assert 'HTTP 403 from USGS' in got['text']
    assert 'x'*100 not in got['text']
    err = 'ERROR: HTTP 403 permission denied'
    assert m.bound_tool_result({'type':'text','text':err},task_id='task1',turn=9,tool_name='download')['text'] == err
    assert len(list(Path(d).rglob('*.jsonl'))) == 1
    events = (list(Path(d).rglob('*.jsonl'))[0]).read_text().splitlines()
    assert len(events) == 2
print('PASS: HTML stripping, stdout extraction, URL preservation, errors, JSONL tracing, token cap')
