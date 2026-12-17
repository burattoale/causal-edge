"""Continuous vs realized over-offloading ratio.

Compares (A/mu) / n_c, with n_c = A_W/(2 mu_W), to the integer ratio n*/n_dag on random
instances from validate.random_params (1 <= A/mu < N-1). Run: python -m causal_edge.rev_ratio
"""
from __future__ import annotations

import json
import os

import numpy as np

from . import game

DRAWS = 10_000
SEED = 0


def ratios(draws: int = DRAWS, seed: int = SEED) -> dict:
    import validate  # needs the repository root on sys.path

    rng = np.random.default_rng(seed)
    cont, real = [], []
    no_over = 0
    for _ in range(draws):
        p = validate.random_params(rng)
        n_star = game.nash_equilibrium(p, 0.0)
        n_dag = game.social_optimum(p)
        cont.append((p.A / p.mu) / game.social_optimum_continuous(p))
        if n_dag >= 1:
            real.append(n_star / n_dag)
        no_over += int(n_star == n_dag)
    cont_a, real_a = np.asarray(cont), np.asarray(real)
    return {
        "draws": draws,
        "continuous_ratio_min": float(cont_a.min()),
        "continuous_ratio_median": float(np.median(cont_a)),
        "realized_draws_with_ndag_ge_1": int(real_a.size),
        "realized_ratio_min": float(real_a.min()),
        "realized_ratio_median": float(np.median(real_a)),
        "share_realized_ge_2": float(np.mean(real_a >= 2)),
        "share_realized_in_1_2": float(np.mean((real_a > 1) & (real_a < 2))),
        "share_realized_eq_1": float(np.mean(real_a == 1)),
        "share_no_overoffloading_all": no_over / draws,
    }


def operator_check(sets: int = 200) -> dict:
    """Operator charges the upper end A - mu n of each reachable interval and picks
    the load maximizing U_S; counts how often that is n_dag (Delta e >= 0)."""
    import validate
    hits = 0
    for s in range(sets):
        p = validate.random_params(np.random.default_rng(s))
        n_star, n_dag = game.nash_equilibrium(p, 0.0), game.social_optimum(p)
        best = None
        for n in range(0, n_star + 1):
            price = p.A - p.mu * n if n >= 1 else p.A
            u_s = -p.theta * (p.c_off * n * n + (p.N - n) * p.L_loc) + price * n
            if best is None or u_s > best[0] + 1e-12:
                best = (u_s, n)
        hits += int(best[1] == n_dag)
    return {"sets": sets, "operator_selects_n_dagger": hits}


def main() -> None:
    out = ratios()
    out["operator_check"] = operator_check()
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(os.path.join(here, "results", "revision"), exist_ok=True)
    with open(os.path.join(here, "results", "revision", "ratio.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    for k, v in out.items():
        print(f"  {k:34s} {v}")


if __name__ == "__main__":
    main()
