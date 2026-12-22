"""Exercise actual server cache helpers without importing GPU model weights."""
import ast
from pathlib import Path

import pytest


class FakeCache:
    def __init__(self):
        self.length = 0

    def get_seq_length(self):
        return self.length

    def crop(self, length):
        self.length = min(self.length, length)


@pytest.fixture
def state():
    path = Path(__file__).resolve().parents[1] / "inference" / "miro_server.py"
    tree = ast.parse(path.read_text())
    names = {"_drop_cache", "_reuse_prefix"}
    helpers = [node for node in tree.body
               if isinstance(node, ast.FunctionDef) and node.name in names]
    ns = {"DynamicCache": FakeCache, "_prefix_cache": None, "_prefix_ids": []}
    exec(compile(ast.Module(body=helpers, type_ignores=[]), str(path), "exec"), ns)
    return ns


@pytest.mark.parametrize("incoming, expected", [
    ([1, 2, 3, 4, 5], 4),
    ([1, 2, 3, 4], 3),
    ([1, 2], 1),
    ([1, 9, 3, 4], 1),
    ([9, 2, 3, 4], 0),
    ([1], 0),
    ([], 0),
])
def test_prefix_matching(state, incoming, expected):
    old = FakeCache()
    old.length = 4
    state["_prefix_cache"] = old
    state["_prefix_ids"] = [1, 2, 3, 4]
    cache, reused = state["_reuse_prefix"](incoming)
    assert reused == expected
    assert cache.get_seq_length() == expected
    assert state["_prefix_ids"] == incoming[:expected]
    assert (cache is old) == bool(expected)


def test_inconsistent_cache_is_discarded(state):
    old = FakeCache()
    old.length = 2
    state["_prefix_cache"] = old
    state["_prefix_ids"] = [1, 2, 3]
    cache, reused = state["_reuse_prefix"]([1, 2, 3, 4])
    assert reused == 0
    assert cache is not old


def test_drop_cache(state):
    state["_prefix_cache"] = FakeCache()
    state["_prefix_ids"] = [1]
    state["_drop_cache"]()
    assert state["_prefix_cache"] is None
    assert state["_prefix_ids"] == []
