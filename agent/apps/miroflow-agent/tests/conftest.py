"""Offline test-only package shim for production evidence imports.

The compactor is deliberately loaded by path in unit tests, avoiding the
full MiroFlow runtime dependency graph. Its evidence guard imports must still
resolve to the actual production evidence_guard.py implementation.
This fixture never patches the production implementation or evidence policy.
"""
import importlib.util
from pathlib import Path
import sys
import types

import pytest


@pytest.fixture(autouse=True)
def _offline_evidence_module(monkeypatch):
    core_dir = Path(__file__).resolve().parents[1] / "src" / "core"
    # Do not import src/__init__.py: that requires full MiroFlow dependencies.
    src = types.ModuleType("src")
    src.__path__ = [str(core_dir.parent)]
    core = types.ModuleType("src.core")
    core.__path__ = [str(core_dir)]
    spec = importlib.util.spec_from_file_location(
        "src.core.evidence_guard", core_dir / "evidence_guard.py"
    )
    assert spec is not None and spec.loader is not None
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)
    src.core = core
    core.evidence_guard = guard
    monkeypatch.setitem(sys.modules, "src", src)
    monkeypatch.setitem(sys.modules, "src.core", core)
    monkeypatch.setitem(sys.modules, "src.core.evidence_guard", guard)
    yield
