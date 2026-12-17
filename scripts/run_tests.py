#!/usr/bin/env python3
"""Run tests/test_causal_edge.py without pytest (stubbed); non-zero exit on failure.

python scripts/run_tests.py
"""
from __future__ import annotations

import importlib.util
import inspect
import os
import sys
import types

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)


def _stub_pytest() -> None:
    """Minimal pytest shim: approx, fixture, mark."""
    stub = types.ModuleType("pytest")

    class _Approx:
        def __init__(self, value, rel=None, abs=None):
            self.value, self.rel, self.abs = value, rel, abs

        def __eq__(self, other):
            tol = self.abs if self.abs is not None else 1e-6
            rel = self.rel if self.rel is not None else 1e-6
            try:
                return abs(other - self.value) <= max(tol, rel * abs(self.value))
            except TypeError:  # sequences
                return all(abs(a - b) <= max(tol, rel * abs(b))
                           for a, b in zip(other, self.value))

        def __req__(self, other):
            return self.__eq__(other)

    stub.approx = lambda value, rel=None, abs=None: _Approx(value, rel, abs)

    def fixture(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f

    stub.fixture = fixture
    stub.raises = None
    stub.mark = types.SimpleNamespace(
        parametrize=lambda *a, **k: (lambda f: f),
        skip=lambda *a, **k: (lambda f: f),
    )
    sys.modules["pytest"] = stub


def main() -> int:
    try:
        import pytest  # noqa: F401
    except ImportError:
        _stub_pytest()

    path = os.path.join(HERE, "tests", "test_causal_edge.py")
    spec = importlib.util.spec_from_file_location("test_causal_edge", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    from causal_edge import Params
    p = Params()

    tests = sorted((n, f) for n, f in vars(mod).items()
                   if n.startswith("test_") and callable(f))
    ok = failed = 0
    for name, fn in tests:
        try:
            params = inspect.signature(fn).parameters
            fn(p) if "p" in params else fn()
        except Exception as exc:  # noqa: BLE001 - reporting, not handling
            print(f"  [FAIL]  {name}: {type(exc).__name__}: {exc}")
            failed += 1
        else:
            print(f"  [PASS]  {name}")
            ok += 1

    print("-" * 68)
    print(f"  {ok} passed, {failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
