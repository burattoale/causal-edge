"""Write the figure data tables (.dat for pgfplots) and results/values.json.

Run with python -m causal_edge.figdata. Tables go to figures/data/:
welfare_line, welfare_pts (n, V); price (p, eff, neq); theta (theta, nstar,
ndag, pstar, eff); br_base, br_priced (round, run0..).
"""
from __future__ import annotations

from .paths import PAPER_DIR
import json
import os
from typing import Dict, List

import numpy as np

from .model import Params
from . import game


def _write_dat(path: str, header: List[str], data: np.ndarray, fmt="%.6g") -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        np.savetxt(f, data, fmt=fmt)


def update_values(outroot: str, new: Dict) -> Dict:
    """Merge scalars into results/values.json (so stages can be re-run alone); drops the CE key prefix."""
    path = os.path.join(outroot, "results", "values.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data: Dict = {}
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
    for k, v in new.items():
        if hasattr(v, "item"):
            v = v.item()
        data[k[2:] if k.startswith("CE") else k] = v
    with open(path, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
    return data


def _pad_trajectory(traj: List[int], length: int) -> List[int]:
    t = list(traj)
    if len(t) < length:
        t += [t[-1]] * (length - len(t))
    return t[:length]


def export(p: Params, outroot: str, n_runs: int = 10, br_rounds: int = 4) -> dict:
    datadir = os.path.join(outroot, PAPER_DIR, "figures", "data")
    os.makedirs(datadir, exist_ok=True)

    n_star = game.nash_equilibrium(p, 0.0)
    n_dag = game.social_optimum(p)
    n_dag_c = game.social_optimum_continuous(p)
    p_star = game.optimal_price(p)
    p_star_c = game.optimal_price_closed_form(p)
    zero_cross = p.A_G / (p.mu + p.theta_prime)
    V_star = game.social_value(p, n_star)
    V_dag = game.social_value(p, n_dag)
    eff_base = game.efficiency(p, 0.0)
    loss = game.efficiency_loss_exact(p, 0.0)

    # welfare curve, restricted to a window around the two zeros: beyond the
    # second one the parabola dives and hides the NE and the optimum
    welf_xmax = float(min(p.N, np.ceil(2.0 * zero_cross) + 1.0))
    ng = np.linspace(0, welf_xmax, 201)
    Vg = p.A_G * ng - (p.mu + p.theta_prime) * ng ** 2
    _write_dat(os.path.join(datadir, "welfare_line.dat"), ["n", "V"],
               np.column_stack([ng, Vg]))
    ni = np.arange(0, int(welf_xmax) + 1)
    Vi = np.array([game.social_value(p, int(n)) for n in ni])
    _write_dat(os.path.join(datadir, "welfare_pts.dat"), ["n", "V"],
               np.column_stack([ni, Vi]), fmt="%.6g")
    welf_ymin = float(Vg.min()) * 1.05
    welf_ymax = float(Vg.max()) * 1.25

    # price sweep
    p_max = float(max(p.A, p_star * 1.6))
    ps = np.linspace(0.0, p_max, 240)
    eff = np.array([game.efficiency(p, float(pr)) for pr in ps])
    neq = np.array([game.nash_equilibrium(p, float(pr)) for pr in ps])
    _write_dat(os.path.join(datadir, "price.dat"), ["p", "eff", "neq"],
               np.column_stack([ps, eff, neq]))
    eff_ymin = float(min(-0.2, eff.min() * 1.05))

    # theta sweep
    ths = np.linspace(0.0, 3.0, 61)
    rows = []
    for th in ths:
        q = Params(**{**p.__dict__, "theta": float(th)})
        rows.append([th, game.nash_equilibrium(q, 0.0), game.social_optimum(q),
                     game.optimal_price(q), game.efficiency(q, 0.0)])
    _write_dat(os.path.join(datadir, "theta.dat"),
               ["theta", "nstar", "ndag", "pstar", "eff"], np.array(rows))
    th_eff_min = float(min(r[4] for r in rows) * 1.05)
    th_p_max = float(max(r[3] for r in rows) * 1.1)
    th_eff_zero = float(rows[0][4])          # theta = 0
    th_eff_max = float(rows[-1][4])          # top of the sweep

    # BR trajectories from random initial states
    rng = np.random.default_rng(2024)
    for price, name in ((0.0, "br_base.dat"), (p_star, "br_priced.dat")):
        cols = [np.arange(br_rounds)]
        header = ["round"]
        for k in range(n_runs):
            init = (rng.random(p.N) < rng.uniform(0.1, 0.9)).astype(int)
            _, traj, _ = game.best_response_dynamics(p, price, init=init, rng=rng)
            cols.append(np.array(_pad_trajectory(traj, br_rounds)))
            header.append(f"run{k}")
        _write_dat(os.path.join(datadir, name), header,
                   np.column_stack(cols), fmt="%.6g")

    # scalars
    macros = {
        "CEN": p.N, "CEA": round(p.A, 4), "CEmu": round(p.mu, 4),
        "CEthetap": round(p.theta_prime, 4),
        "CEcoff": round(p.c_off, 4),
        "CEnstarc": round(p.A / p.mu, 2),
        "CEsignchange": round((p.theta * p.L_loc + p.mu + p.theta_prime)
                              / (p.mu + 2.0 * p.theta_prime), 2),
        "CEndagchalf": round(n_dag_c + 0.5, 2),
        "CEthetaeffzero": round(th_eff_zero, 3),
        "CEthetaeffmax": round(th_eff_max, 3),
        "CEAG": round(p.A_G, 4),
        "CEnstar": n_star, "CEndag": n_dag, "CEndagc": round(n_dag_c, 2),
        "CEoveroff": n_star - n_dag,
        "CEpstar": round(p_star, 3), "CEpstarc": round(p_star_c, 3),
        "CEzero": round(zero_cross, 3),
        "CEVstar": round(V_star, 2), "CEVdag": round(V_dag, 2),
        "CEeffbase": round(eff_base, 2), "CEloss": round(loss, 2),
        "CEnruns": n_runs, "CEbrrounds": br_rounds - 1,
    }
    update_values(outroot, macros)

    return macros


if __name__ == "__main__":  # pragma: no cover
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    m = export(Params(), here)
    print("data written to figures/data/, scalars to results/values.json")
    for k, v in m.items():
        print(f"  {k:14s} {v}")
