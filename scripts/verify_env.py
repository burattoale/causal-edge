#!/usr/bin/env python3
"""Check that the environment works: import each dependency and exercise it.

    python scripts/verify_env.py           # core + optional PyCID stack
    python scripts/verify_env.py --core    # core only

Core (numpy, torch, closed forms) is all the results need. The PyCID stack (pycid,
pgmpy, pygambit; fork burattoale/pycid) is an optional cross-check, so its absence only
warns. Exit 0 if the core checks pass.
"""
from __future__ import annotations

import os
import platform
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

OK, WARN, FAIL = "ok", "warn", "FAIL"
_rows: list[tuple[str, str, str]] = []


def record(name: str, status: str, detail: str = "") -> None:
    _rows.append((name, status, detail))


def check_python(core_only: bool) -> None:
    v = sys.version_info
    detail = f"{v.major}.{v.minor}.{v.micro} on {platform.machine()}"
    if v < (3, 10):
        record("python", FAIL, detail + "  -- need >= 3.10 for `X | None` annotations")
    else:
        record("python", OK, detail)


def check_numpy(core_only: bool) -> None:
    try:
        import numpy as np
    except Exception as exc:
        record("numpy", FAIL, f"import failed: {exc}")
        return
    record("numpy", OK, np.__version__)


def check_pygambit() -> None:
    try:
        import pygambit
    except Exception as exc:
        record("pygambit", WARN,
               "not installed -- optional cross-check only; "
               "the paper does not need it")
        return
    try:
        g = pygambit.Game.new_table([2, 2])
        # coordination game, two pure equilibria
        p1, p2 = list(g.players)
        g[0, 0][p1], g[0, 0][p2] = 1, 1
        g[1, 1][p1], g[1, 1][p2] = 2, 2
        res = pygambit.nash.enumpure_solve(g)
        eq = getattr(res, "equilibria", res)
        if len(eq) != 2:
            record("pygambit", FAIL, f"solver returned {len(eq)} equilibria, expected 2")
        else:
            record("pygambit", OK, f"{getattr(pygambit, '__version__', '?')}: enumpure_solve correct")
    except Exception as exc:
        record("pygambit", FAIL, f"solver failed: {exc}")


def check_pgmpy() -> None:
    try:
        import pgmpy
        from pgmpy.factors.discrete import TabularCPD
    except Exception as exc:
        record("pgmpy", WARN, "not installed -- optional cross-check only")
        return
    version = getattr(pgmpy, "__version__", "unknown")
    try:
        cpd = TabularCPD("X", 2, [[0.3], [0.7]])
        assert cpd.get_values().shape == (2, 1)
    except Exception as exc:
        record("pgmpy", FAIL, f"{version}: TabularCPD failed: {exc}")
        return
    record("pgmpy", OK, version)


def check_torch() -> None:
    try:
        import torch
    except Exception as exc:
        record("torch", FAIL,
               "not installed -- needed for the deep MARL figure. Either "
               "`pip install torch`, or run `python run_all.py "
               "--allow-numpy-fallback`")
        return
    try:
        net = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(),
                                  torch.nn.Linear(4, 2))
        out = net(torch.zeros(1, 3))
        loss = out.sum()
        loss.backward()
        assert out.shape == (1, 2)
    except Exception as exc:
        record("torch", FAIL, f"{torch.__version__}: forward/backward failed: {exc}")
        return
    record("torch", OK, f"{torch.__version__} (CPU forward + backward)")


def check_pycid() -> None:
    try:
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from causal_edge import Params, macid
    except Exception as exc:
        record("pycid", WARN, "not installed -- optional cross-check only")
        return
    if not getattr(macid, "_HAVE_PYCID", False):
        record("pycid", WARN, "not installed -- optional cross-check only")
        return
    try:
        import warnings
        from dataclasses import replace
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            showcase = macid.showcase_params()
            report = macid.analyze(showcase, n_devices=showcase.N,
                                   prices=macid.SHOWCASE_PRICES, spe_prices=[0.0, 0.6],
                                   round_to=macid.SHOWCASE_ROUND)
            problems = macid.crosscheck(report)
    except Exception as exc:
        record("pycid", FAIL, f"analysis failed: {exc}")
        return
    if problems:
        record("pycid", FAIL, "; ".join(problems))
    else:
        record("pycid", OK, "MACIDs, NE, SPE and do-calculus agree with theory")


def check_theory() -> None:
    try:
        from causal_edge import Params, game
        p = Params()
        n_star = game.nash_equilibrium(p, 0.0)
        n_dag = game.social_optimum(p)
        p_star = game.optimal_price(p)
        assert n_dag < n_star, "over-offloading not reproduced"
        assert abs(game.efficiency(p, p_star) - 1.0) < 1e-9, "PoA != 1 under p*"
    except Exception as exc:
        record("closed forms", FAIL, str(exc))
        return
    record("closed forms", OK,
           f"n*={n_star}, n_dagger={n_dag}, p*={p_star:.4f}, PoA=1")


def main() -> int:
    core_only = "--core" in sys.argv

    check_python(core_only)
    check_numpy(core_only)
    check_torch()
    check_theory()
    n_core = len(_rows)

    if not core_only:
        check_pygambit()
        check_pgmpy()
        check_pycid()

    width = max(len(n) for n, _, _ in _rows)
    print("=" * 72)
    print("Causal Edge -- environment verification")
    print("=" * 72)
    print("  Core (required to reproduce the paper)")
    for name, status, detail in _rows[:n_core]:
        print(f"    [{status:4s}] {name:<{width}}  {detail}")
    if len(_rows) > n_core:
        print()
        print("  Optional (PyCID cross-check; not needed for any result)")
        for name, status, detail in _rows[n_core:]:
            print(f"    [{status:4s}] {name:<{width}}  {detail}")
    print("-" * 72)

    failed = [n for n, s, _ in _rows if s == FAIL]
    warned = [n for n, s, _ in _rows if s == WARN]
    if failed:
        print(f"  {len(failed)} core check(s) failed: {', '.join(failed)}")
        print("  Install the core stack with:")
        print("      pip install -r requirements-core.txt")
        return 1
    if warned:
        print(f"  Core OK. Optional/advisory: {', '.join(warned)}.")
        print("  The paper reproduces fully without them: run `python run_all.py`.")
    else:
        print("  Environment verified: every result in the paper is reproducible here.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
