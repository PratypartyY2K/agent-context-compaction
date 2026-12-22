"""Offline regression tests against orchestrator's real duplicate-query methods.

Methods are extracted via AST to avoid starting model/tool dependencies.
Run: python -m pytest tests/test_duplicate_query_recovery.py -q -o addopts=
"""
import ast
import asyncio
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest


SOURCE = Path(__file__).resolve().parents[1] / "src/core/orchestrator.py"
METHODS = {
    "_check_duplicate_query", "_record_query", "_preflight_google_queries",
    "_call_with_duplicate_feedback",
}


def load_production_methods():
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef)
               and n.name == "Orchestrator")
    methods = [n for n in cls.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
               and n.name in METHODS]
    assert len(methods) == len(METHODS)
    wrapper = ast.ClassDef(name="OrchestratorUnderTest", bases=[], keywords=[],
                           body=methods, decorator_list=[])
    namespace = {"defaultdict": defaultdict, "List": List, "Dict": Dict, "Any": Any}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(SOURCE), "exec"), namespace)
    return namespace["OrchestratorUnderTest"]


class DummyExecutor:
    def get_query_str_from_tool_call(self, name, args):
        return name + "_" + args.get("q", "") if name == "google_search" else None

    def fix_tool_call_arguments(self, name, args):
        return dict(args)


class DummyGenerator:
    def __init__(self):
        self.requests = []

    async def handle_llm_call(self, system, history, tools, step, purpose, **kwargs):
        self.requests.append([dict(m) for m in history])
        history.append({"role": "assistant", "content": "new query"})
        return "new query", False, [], history


def agent():
    obj = load_production_methods()()
    obj.used_queries = {}
    obj.MAX_CONSECUTIVE_ROLLBACKS = 5
    obj._pending_duplicate_search_feedback = {}
    obj.tool_executor = DummyExecutor()
    obj.answer_generator = DummyGenerator()
    obj.task_log = SimpleNamespace(log_step=lambda *args: None)
    return obj


def call(q):
    return {"tool_name": "google_search", "arguments": {"q": q},
            "server_name": "tool-google-search", "id": "id"}


def history():
    return [{"role": "user", "content": "Find Yuri papers"},
            {"role": "user", "content": "Search result: published paper listing"},
            {"role": "assistant", "content": "search again"}]


@pytest.mark.asyncio
async def test_repeated_search_rolls_back_without_executing():
    a = agent()
    await a._record_query("main_google_search", "google_search", {"q": "Yuri"})
    h = history()
    dup, rollback, turn, count, out = await a._check_duplicate_query(
        "google_search", {"q": "Yuri"}, "main_google_search",
        0, 4, 4, 210, h, "Main Agent")
    assert (dup, rollback, turn, count) == (True, True, 3, 1)
    assert out == h and out[-1]["role"] == "user"
    assert "Yuri" in a._pending_duplicate_search_feedback["Main Agent"]
    assert a.used_queries["main_google_search"]["google_search_Yuri"] == 1


@pytest.mark.asyncio
async def test_distinct_query_passes():
    a = agent()
    await a._record_query("main_google_search", "google_search", {"q": "Yuri"})
    out = await a._check_duplicate_query(
        "google_search", {"q": "different"}, "main_google_search",
        0, 4, 4, 210, history(), "Main Agent")
    assert out[:2] == (False, False)


@pytest.mark.asyncio
async def test_feedback_reaches_model_but_is_not_saved_as_evidence():
    a = agent()
    await a._record_query("main_google_search", "google_search", {"q": "Yuri"})
    h = history()
    await a._check_duplicate_query(
        "google_search", {"q": "Yuri"}, "main_google_search",
        0, 4, 4, 210, h, "Main Agent")
    original = [dict(x) for x in h]
    _, _, _, new_history = await a._call_with_duplicate_feedback(
        "Main Agent", "system", h, [], 5, "main", agent_type="main")
    sent = a.answer_generator.requests[0]
    assert sent[:len(original)] == original
    assert "Rejected repeated google_search" in sent[-1]["content"]
    assert new_history == original + [{"role": "assistant", "content": "new query"}]
    assert not a._pending_duplicate_search_feedback


@pytest.mark.asyncio
async def test_exhaustion_never_allows_duplicate():
    a = agent()
    await a._record_query("main_google_search", "google_search", {"q": "Yuri"})
    dup, rollback, turn, count, _ = await a._check_duplicate_query(
        "google_search", {"q": "Yuri"}, "main_google_search",
        4, 8, 8, 210, history(), "Main Agent")
    assert (dup, rollback, count) == (True, True, 5)
    assert "Main Agent" not in a._pending_duplicate_search_feedback


@pytest.mark.asyncio
async def test_batch_preflight_preserves_prior_evidence_before_any_tool_executes():
    a = agent()
    await a._record_query("main_google_search", "google_search", {"q": "seen"})
    h = history()
    # A new query before the duplicate must NOT be executed then lost.
    rollback, turn, count, out = await a._preflight_google_queries(
        [call("new"), call("seen")], "main_", 0, 5, 5, 210, h, "Main Agent")
    assert rollback and (turn, count) == (4, 1)
    assert out[1]["content"] == "Search result: published paper listing"
    assert a.used_queries["main_google_search"]["google_search_new"] == 0


@pytest.mark.asyncio
async def test_duplicate_queries_in_same_batch_rejected():
    a = agent()
    h = history()
    rollback, _, _, _ = await a._preflight_google_queries(
        [call("new"), call("new")], "main_", 0, 5, 5, 210, h, "Main Agent")
    assert rollback
    assert a.used_queries["main_google_search"]["google_search_new"] == 0


@pytest.mark.asyncio
async def test_separate_sub_agent_feedback_is_scoped():
    a = agent()
    a._pending_duplicate_search_feedback["SubA"] = "retry another query"
    a._pending_duplicate_search_feedback["Main Agent"] = "main feedback"
    await a._call_with_duplicate_feedback("SubA", "", history(), [], 1, "test")
    assert a._pending_duplicate_search_feedback == {"Main Agent": "main feedback"}
    assert "retry another query" in a.answer_generator.requests[-1][-1]["content"]


@pytest.mark.asyncio
async def test_previous_non_search_logic_unchanged():
    a = agent()
    a.tool_executor.get_query_str_from_tool_call = (
        lambda name, args: name + "_" + args.get("url", ""))
    a.used_queries["main_scrape_website"] = defaultdict(int, {"scrape_website_url": 1})
    result = await a._check_duplicate_query(
        "scrape_website", {"url": "url"}, "main_scrape_website",
        4, 5, 5, 210, history(), "Main Agent")
    assert result[:2] == (False, False)
