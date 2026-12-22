"""Offline tests of production finalization retry code via AST, without models."""
import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "src/core/answer_generator.py"
FINALIZATION = Path(__file__).resolve().parents[1] / "src/core/finalization.py"
FORMAT_ERROR = "No boxed answer"


def production_retry_method():
    source = ast.parse(SOURCE.read_text())
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef)
               and n.name == "AnswerGenerator")
    meth = next(n for n in cls.body if isinstance(n, ast.AsyncFunctionDef)
                and n.name == "generate_final_answer_with_retries")
    # Production implementation, with minimal stub dependencies.
    import importlib.util
    spec = importlib.util.spec_from_file_location("finalization_recovery_test", FINALIZATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    wrapper = ast.ClassDef(name="AnswerGeneratorUnderTest", bases=[], keywords=[],
                           body=[meth], decorator_list=[])
    ns = {"generate_agent_summarize_prompt": lambda task_description, agent_type: "SUMMARIZE " + task_description,
          "is_robust": lambda: True,
          "prepare_final_history": module.prepare_final_history,
          "TRUNCATED_FINAL_ANSWER_PROMPT": module.TRUNCATED_FINAL_ANSWER_PROMPT,
          "use_nonthinking_final_recovery": module.use_nonthinking_final_recovery,
          "FORMAT_ERROR_MESSAGE": FORMAT_ERROR,
          "Optional": __import__("typing").Optional,
          "List": __import__("typing").List,
          "Dict": __import__("typing").Dict,
          "Any": __import__("typing").Any,
          "Tuple": __import__("typing").Tuple}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[wrapper], type_ignores=[])),
                 str(SOURCE), "exec"), ns)
    return ns["AnswerGeneratorUnderTest"]


class FakeFormatter:
    def format_final_summary_and_log(self, content, client):
        boxed = "42" if r"\boxed{42}" in content else FORMAT_ERROR
        return content, boxed, "usage"


class FakeGenerator(production_retry_method()):
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []
        self.llm_client = SimpleNamespace(sample_override=False,
                                          nonthinking_final_override=False,
                                          model_name="mirothinker-8b",
                                          temperature=1.0, top_p=.95)
        self.task_log = SimpleNamespace(log_step=lambda *args: None)
        self.output_formatter = FakeFormatter()
        self.max_final_answer_retries = 3
        self.last_llm_finish_reason = None

    async def handle_llm_call(self, system, history, tools, step, purpose, agent_type):
        self.requests.append({"history": [dict(m) for m in history],
                              "sampling": self.llm_client.sample_override,
                              "nonthinking": self.llm_client.nonthinking_final_override,
                              "tools": list(tools)})
        content, finish = next(self.responses)
        self.last_llm_finish_reason = finish
        history.append({"role": "assistant", "content": content})
        return content, False, [], history


@pytest.mark.asyncio
async def test_length_recovery_is_distinct_and_preserves_task_evidence():
    a = FakeGenerator([("long reasoning", "length"), (r"\boxed{42}", "stop")])
    result = await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "original Yuri question"},
                {"role": "user", "content": "verified result: paper listing"}],
        [], 10, "original Yuri question")
    assert result[2] == "42"
    assert len(a.requests) == 2
    first, second = (r["history"] for r in a.requests)
    assert first[-1]["content"].startswith("SUMMARIZE")
    assert "ran out of output tokens" in second[-1]["content"]
    assert "original Yuri question" in str(second)
    assert "verified result" in str(second)
    assert "long reasoning" not in str(second)
    assert a.requests[1]["sampling"] is True
    assert a.llm_client.sample_override is False


@pytest.mark.asyncio
async def test_non_length_retry_uses_existing_prompt_and_sampling():
    a = FakeGenerator([("bad format", "stop"), (r"\boxed{42}", "stop")])
    result = await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert result[2] == "42"
    assert a.requests[1]["history"][-1]["content"] == "SUMMARIZE task"
    assert a.requests[1]["sampling"] is True


@pytest.mark.asyncio
async def test_length_retries_are_bounded():
    a = FakeGenerator([("a", "length"), ("b", "length"), ("c", "length")])
    result = await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert len(a.requests) == 3
    assert result[2] == FORMAT_ERROR
    assert all("No tools" in x["history"][-1]["content"]
               for x in a.requests[1:])


@pytest.mark.asyncio
async def test_boxed_answer_ends_immediately():
    a = FakeGenerator([(r"\boxed{42}", "stop")])
    result = await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert result[2] == "42"
    assert len(a.requests) == 1
    assert a.llm_client.sample_override is False


@pytest.mark.asyncio
async def test_nonthinking_recovery_only_after_length(monkeypatch):
    monkeypatch.setenv("MIRO_FINAL_ANSWER_NONTHINKING", "1")
    a = FakeGenerator([("thinking truncated", "length"), (r"\boxed{42}", "stop")])
    result = await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert result[2] == "42"
    assert [req["nonthinking"] for req in a.requests] == [False, True]
    assert [req["sampling"] for req in a.requests] == [False, False]
    assert a.llm_client.nonthinking_final_override is False
    assert a.llm_client.sample_override is False


@pytest.mark.asyncio
async def test_nonthinking_not_used_after_nonlength(monkeypatch):
    monkeypatch.setenv("MIRO_FINAL_ANSWER_NONTHINKING", "1")
    a = FakeGenerator([("invalid final format", "stop"), (r"\boxed{42}", "stop")])
    await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert all(not req["nonthinking"] for req in a.requests)
    assert a.requests[1]["sampling"] is True


@pytest.mark.asyncio
async def test_nonthinking_disabled_by_default(monkeypatch):
    monkeypatch.delenv("MIRO_FINAL_ANSWER_NONTHINKING", raising=False)
    a = FakeGenerator([("truncated", "length"), (r"\boxed{42}", "stop")])
    await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert all(not req["nonthinking"] for req in a.requests)
    assert a.requests[1]["sampling"] is True


@pytest.mark.asyncio
async def test_nonthinking_not_sent_to_other_model(monkeypatch):
    monkeypatch.setenv("MIRO_FINAL_ANSWER_NONTHINKING", "1")
    a = FakeGenerator([("truncated", "length"), (r"\boxed{42}", "stop")])
    a.llm_client.model_name = "other-provider-model"
    await a.generate_final_answer_with_retries(
        "sys", [{"role": "user", "content": "task"}], [], 0, "task")
    assert all(not req["nonthinking"] for req in a.requests)
