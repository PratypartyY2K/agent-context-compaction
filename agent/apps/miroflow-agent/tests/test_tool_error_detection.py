"""Offline tests: tool failures are detected by tool-reported structure, not words.

Run from agent/apps/miroflow-agent:
    uv run --no-sync python -m pytest tests/test_tool_error_detection.py -q -o addopts=
"""
import importlib.util
import json
from pathlib import Path

GUARD = Path(__file__).resolve().parents[1] / 'src/core/evidence_guard.py'
spec = importlib.util.spec_from_file_location('evidence_guard_error_test', GUARD)
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

# Formats copied from real tool output in GAIA runs.
PYTHON_OK = (
    "Execution(Results: [], Logs: Logs(stdout: ['Passengers 396,502 Operating "
    "Total 500,630\\nFound May 27? False\\n'], stderr: []), Error: None)"
)
PYTHON_OK_STDERR_MENTIONS_ERROR = (
    "Execution(Results: [], Logs: Logs(stdout: ['Extracted length: 6471\\n'], "
    "stderr: ['Use the check_extractable if you want to raise an error in "
    "this case\\n']), Error: None)"
)
PYTHON_FAILED = (
    "Execution(Results: [], Logs: Logs(stdout: [], stderr: []), "
    "Error: ExecutionError(name='NameError', value=\"name 'x' is not defined\", "
    "traceback='...'))"
)
SANDBOX_ERROR = (
    "[ERROR]: 'sandbox_1' is not a valid sandbox_id. Please create a real "
    "sandbox first using the create_sandbox tool."
)
SCRAPE_404 = "[ERROR]: Page Not Found (404): The page at 'https://x.example' does not exist."
FORMATTER_ERROR = "Tool call to scrape_website on tool-google-search failed. Error: boom"
MANAGER_ERROR = "Error: Failed to call tool 'google_search' (server: 'tool-google-search'): boom"
VALIDATION_ERROR = "Input validation error: 'code_block' is a required property"
EXECUTING_ERROR = (
    "Error executing tool scrape_website: 1 validation error for "
    "call[scrape_website]\nhl\n  Unexpected keyword argument"
)
READER_404 = (
    "Title: Industrial Refrigeration Consortium\n\n"
    "URL Source: https://irc.example/calculator.html\n\n"
    "Warning: Target URL returned error 404: Not Found\n\n"
    "Markdown Content:\n[Skip to main content](https://irc.example/#main)"
)
READER_OK_MENTIONS_404 = (
    "Title: HTTP status codes\n\nURL Source: https://docs.example/status\n\n"
    "Markdown Content:\nWarning: Target URL returned error 404 is a message "
    "some readers print when a page is missing."
)


def test_successful_python_output_is_not_an_error():
    assert guard.tool_error_excerpt(PYTHON_OK) is None
    assert guard.tool_error_excerpt(PYTHON_OK_STDERR_MENTIONS_ERROR) is None


def test_failed_python_output_is_an_error():
    excerpt = guard.tool_error_excerpt(PYTHON_FAILED)
    assert excerpt is not None and 'NameError' in excerpt


def test_tool_reported_failures_are_errors():
    for text in (SANDBOX_ERROR, SCRAPE_404, FORMATTER_ERROR, MANAGER_ERROR,
                 VALIDATION_ERROR, EXECUTING_ERROR, READER_404):
        assert guard.tool_error_excerpt(text), text


def test_reader_error_text_in_page_body_is_not_an_error():
    assert guard.tool_error_excerpt(READER_OK_MENTIONS_404) is None


def test_error_words_inside_content_are_not_errors():
    for text in (
        'No error was found in the 2019 report; 500 passengers boarded.',
        'Stack Overflow: I keep getting this error No module named model_selection',
        'Something went wrong! Show Error - HyperAI',
        '{"organic": [{"snippet": "Request timed out after 404 seconds"}]}',
        'Page text that mentions an exception to the rule.',
    ):
        assert guard.tool_error_excerpt(text) is None, text


def test_python_output_is_kept_as_evidence_not_error():
    response = json.dumps({
        'tool_observations': [], 'unverified_claims': [], 'remaining_work': [],
    })
    rendered, audit = guard.validate_and_render(response, [
        {'role': 'user', 'content': 'How many passengers on May 27?'},
        {'role': 'assistant', 'content': 'run code'},
        {'role': 'user', 'content': PYTHON_OK},
    ])
    assert audit['recorded_error_excerpts'] == 0
    assert '396,502' in rendered
