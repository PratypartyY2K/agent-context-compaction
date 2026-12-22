"""CPU-only source checks for experimental local-server reasoning control.

Do not import inference.miro_server: importing it loads an 8B model onto GPU.
"""
import ast
from pathlib import Path


SERVER = Path(__file__).resolve().parents[1] / "inference" / "miro_server.py"


def _class(tree, name):
    return next(node for node in tree.body
                if isinstance(node, ast.ClassDef) and node.name == name)


def _function(tree, name):
    return next(node for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == name)


def test_local_server_schema_defaults_to_existing_thinking_behavior():
    tree = ast.parse(SERVER.read_text(encoding="utf-8"))
    cls = _class(tree, "ChatRequest")
    annotations = {
        node.target.id: node
        for node in cls.body
        if isinstance(node, ast.AnnAssign)
        and isinstance(node.target, ast.Name)
    }

    thinking = annotations["enable_thinking"]
    assert isinstance(thinking.value, ast.Constant)
    assert thinking.value.value is True
    assert isinstance(thinking.annotation, ast.Name)
    assert thinking.annotation.id == "bool"

    # Deliberately keep original request budget: this is not the 3K pilot.
    budget = annotations["max_tokens"].value
    assert isinstance(budget, ast.Call)
    values = {x.arg: ast.literal_eval(x.value) for x in budget.keywords}
    assert values == {"default": 256, "ge": 1, "le": 2048}


def test_template_switch_is_per_request_and_leaves_decode_unchanged():
    tree = ast.parse(SERVER.read_text(encoding="utf-8"))
    endpoint = _function(tree, "chat_completion")
    delegates = [
        node for node in ast.walk(endpoint)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_complete_locked"
    ]
    assert len(delegates) == 1
    assert ast.unparse(delegates[0].args[0]) == "request"
    fn = _function(tree, "_complete_locked")
    templates = [
        node for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "apply_chat_template"
    ]
    assert len(templates) == 1
    args = {x.arg: x.value for x in templates[0].keywords}
    assert ast.unparse(args["enable_thinking"]) == "request.enable_thinking"
    assert ast.literal_eval(args["add_generation_prompt"]) is True
    assert ast.literal_eval(args["tokenize"]) is True

    # The switch must not change how many tokens are generated or disable EOS.
    generator = [
        node for node in ast.walk(fn)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "generate"
    ]
    assert len(generator) == 1
    generate_args = {x.arg: x.value for x in generator[0].keywords}
    assert ast.unparse(generate_args["max_new_tokens"]) == "request.max_tokens"
