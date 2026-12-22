"""Offline tests for correcting misplaced server names in MCP tool calls.

Run from agent/apps/miroflow-agent:
    uv run --no-sync python -m pytest tests/test_tool_server_name_fix.py -q -o addopts=
"""

import importlib.util
import sys
import types
from pathlib import Path

# parsing_utils imports json_repair at module level; the minimal CI
# environment does not install it, and these tests never call it.
try:
    import json_repair  # noqa: F401
except ImportError:
    sys.modules["json_repair"] = types.SimpleNamespace(repair_json=lambda s, **_: s)

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "utils" / "parsing_utils.py"
spec = importlib.util.spec_from_file_location("tool_name_fix_parsing_utils", MODULE_PATH)
assert spec is not None and spec.loader is not None
parsing_utils = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parsing_utils)

# Same layout as generate_mcp_system_prompt() in src/utils/prompt_utils.py,
# with the servers of the miro_gaia_local_search agent.
SYSTEM_PROMPT = """
## Server name: tool-python
### Tool name: create_sandbox
Description: Create a sandbox.
### Tool name: run_python_code
Description: Run Python code.
## Server name: tool-reader
### Tool name: convert_to_markdown
Description: Read a public webpage.
## Server name: tool-google-search
### Tool name: google_search
Description: Google search.
### Tool name: scrape_website
Description: Scrape a website.
## Server name: task_planner
### Tool name: plan
Description: Plan the task.
"""


def call(server, tool, args='{"url": "https://en.wikipedia.org/wiki/A_Song_of_Ice_and_Fire"}'):
    return (
        "<think>\nRead the page.\n</think>\n\n<use_mcp_tool>\n"
        f"<server_name>{server}</server_name>\n"
        f"<tool_name>{tool}</tool_name>\n"
        f"<arguments>\n{args}\n</arguments>\n</use_mcp_tool>"
    )


def fix(text, prompt=SYSTEM_PROMPT):
    parsing_utils.set_tool_server_mapping(prompt)
    return parsing_utils.fix_server_name_in_text(text)


def test_mapping_covers_every_listed_tool():
    mapping = parsing_utils.parse_tool_server_mapping(SYSTEM_PROMPT)
    assert mapping == {
        "create_sandbox": "tool-python",
        "run_python_code": "tool-python",
        "convert_to_markdown": "tool-reader",
        "google_search": "tool-google-search",
        "scrape_website": "tool-google-search",
        "plan": "task_planner",
    }


def test_tool_on_two_servers_is_not_mapped():
    prompt = SYSTEM_PROMPT + "## Server name: tool-extra\n### Tool name: scrape_website\n"
    mapping = parsing_utils.parse_tool_server_mapping(prompt)
    assert "scrape_website" not in mapping
    assert mapping["google_search"] == "tool-google-search"


def test_observed_misplaced_scrape_website_calls_are_corrected():
    # Server names seen in GAIA runs (33d8ea3b) and in the legacy redirect case.
    for wrong in ("tool-scrape_website", "scrape_website", "tool-python"):
        fixed = fix(call(wrong, "scrape_website"))
        assert "<server_name>tool-google-search</server_name>" in fixed
        assert f"<server_name>{wrong}</server_name>" not in fixed


def test_correct_call_is_unchanged():
    text = call("tool-google-search", "scrape_website")
    assert fix(text) == text


def test_arguments_and_surrounding_text_are_preserved():
    text = call("tool-scrape_website", "scrape_website")
    fixed = fix(text)
    assert fixed == text.replace(
        "<server_name>tool-scrape_website</server_name>",
        "<server_name>tool-google-search</server_name>",
    )


def test_unknown_tool_is_left_unchanged():
    text = call("tool-scrape_website", "read_webpage")
    assert fix(text) == text


def test_ambiguous_tool_is_left_unchanged():
    prompt = SYSTEM_PROMPT + "## Server name: tool-extra\n### Tool name: scrape_website\n"
    text = call("tool-scrape_website", "scrape_website")
    assert fix(text, prompt) == text


def test_misplaced_call_is_fixed_even_if_another_call_is_correct():
    text = call("tool-google-search", "scrape_website") + "\n" + call("scrape_website", "scrape_website")
    fixed = fix(text)
    assert fixed.count("<server_name>tool-google-search</server_name>") == 2
    assert "<server_name>scrape_website</server_name>" not in fixed


def test_other_tools_are_corrected_to_their_own_servers():
    fixed = fix(call("tool-reader-server", "convert_to_markdown", '{"uri": "https://example.org"}'))
    assert "<server_name>tool-reader</server_name>" in fixed
    fixed = fix(call("search", "google_search", '{"q": "x"}'))
    assert "<server_name>tool-google-search</server_name>" in fixed


def test_python_tool_name_special_case_still_applies():
    fixed = fix(call("python", "python", '{"code": "print(1)"}'))
    assert "<tool_name>run_python_code</tool_name>" in fixed
    assert "<server_name>tool-python</server_name>" in fixed


def test_no_mapping_means_no_change():
    text = call("tool-scrape_website", "scrape_website")
    assert fix(text, prompt="no tool definitions here") == text
