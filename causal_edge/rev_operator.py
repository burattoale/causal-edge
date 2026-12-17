"""Who sets the price: self-interested operator, heterogeneous devices, runtime scaling.

Run: python -m causal_edge.rev_operator [A] [B] [C] (default all, fixed seeds).
A: homogeneous devices; the operator charges the upper end A - mu n of the interval
inducing n, devices get their local payoff, and the operator optimum is n_dag at p_dag.
B: heterogeneous populations, operator price vs welfare-maximizing uniform price vs
the mean-field design price. C: runtime of PyCID and of the closed forms vs N.

Accounting in B: gains over the all-local allocation (as robustness.set_welfare). For
a set S, |S| = n, price p:
    freshness = sum_S [(A_G_i - A_i) - (kappa_i - mu_i) n],  revenue = p n,
    surplus = sum_S [A_i - mu_i n - p],  U_S = freshness + revenue,
    U_S + surplus = sum_S [A_G_i - kappa_i n] = set_welfare(S).
"""
from __future__ import annotations

from .paths import PAPER_DIR
import json
import os
import subprocess
import sys
import time
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np

from . import game, robustness
from .model import Params

OUT_JSON = os.path.join("results", "revision", "operator.json")
OUT_DAT = os.path.join(PAPER_DIR, "figures", "data", "rev_operator_runtime.dat")


# homogeneous devices, self-interested operator
def operator_utility(p: Params, n: int, price: float) -> float:
    """-theta[tau n^2 + (N-n) L_loc] + price n."""
    return p.global_qoe(n) + price * n


def induced_n(p: Params, price: float, tie_offloads: bool = True) -> int:
    """Offloaders induced by price: min(N, floor((A-p)/mu)) if an indifferent device
    offloads, else the largest n with A - mu n - p > 0."""
    z = (p.A - price) / p.mu
    if z < 0:
        return 0
    if tie_offloads:
        return int(min(p.N, np.floor(z + 1e-9)))
    return int(min(p.N, max(0, int(np.ceil(z - 1e-9)) - 1)))


def operator_brute_force(p: Params, step: float = 1e-4,
                         tie_offloads: bool = True) -> Dict:
    """Operator's best price over a grid on [0, A + mu]."""
    prices = np.arange(0.0, p.A + p.mu + step / 2, step)
    ns = np.array([induced_n(p, q, tie_offloads) for q in prices])
    us = np.array([operator_utility(p, int(n), q) for n, q in zip(ns, prices)])
    ws = np.array([game.welfare(p, int(n)) for n in ns])
    best = int(np.argmax(us))
    wbest = float(ws.max())
    wopt_prices = prices[ws >= wbest - 1e-12]
    return {
        "p_op": float(prices[best]), "n_op": int(ns[best]), "U_S": float(us[best]),
        "W_at_op": float(ws[best]), "W_max": wbest,
        "welfare_opt_price_lo": float(wopt_prices.min()),
        "welfare_opt_price_hi": float(wopt_prices.max()),
    }


def homogeneous_theory(p: Params, step: float = 1e-4) -> Dict:
    n_dag = game.social_optimum(p)
    lo, hi = game.implementing_price_interval(p)
    # identity U_S(n, A - mu n) = W(n) + N C_loc for every n
    ident = max(abs(operator_utility(p, n, p.A - p.mu * n) - (game.welfare(p, n) + p.N * p.C_loc))
                for n in range(0, int(p.A // p.mu) + 1))
    weak = operator_brute_force(p, step, True)
    strict = operator_brute_force(p, step, False)
    mid = 0.5 * (lo + hi)
    return {
        "N": p.N, "A": p.A, "mu": p.mu, "n_star": game.nash_equilibrium(p, 0.0),
        "n_dagger": n_dag, "interval_lo": lo, "p_dagger": hi, "p_mid": mid,
        "identity_US_minus_W_minus_NCloc_maxabs": ident,
        "grid_step": step,
        "operator_tie_offloads": weak, "operator_strict": strict,
        "U_S_at_p_dagger": operator_utility(p, n_dag, hi),
        "U_S_at_p_mid": operator_utility(p, n_dag, mid),
        "revenue_at_p_dagger": hi * n_dag, "revenue_at_p_mid": mid * n_dag,
        "device_surplus_at_p_dagger": n_dag * (p.A - p.mu * n_dag - hi),
        "device_surplus_at_p_mid": n_dag * (p.A - p.mu * n_dag - mid),
        "U_S_at_zero_price": operator_utility(p, game.nash_equilibrium(p, 0.0), 0.0),
        "W_gain_V_at_optimum": game.social_value(p, n_dag),
        "operator_share_of_V_at_p_dagger":
            (operator_utility(p, n_dag, hi) - operator_utility(p, 0, 0.0)) / game.social_value(p, n_dag),
    }


def random_params(rng: np.random.Generator) -> Params:
    """Random non-degenerate instance, wider ranges than validate.random_params."""
    while True:
        q = Params(
            N=int(rng.integers(5, 40)),
            d=float(rng.uniform(0.2e6, 3e6)), w=float(rng.uniform(0.2e9, 3e9)),
            gamma=float(rng.uniform(0.3, 2.0)), f_loc=float(rng.uniform(0.5e9, 2e9)),
            F_S=float(rng.uniform(2e9, 40e9)), r=float(rng.uniform(2e6, 30e6)),
            kappa=float(rng.uniform(0.5e-10, 3e-10)), p_tx=float(rng.uniform(0.2, 1.0)),
            theta=float(rng.uniform(0.1, 2.0)))
        if q.A > 0 and q.mu > 0:
            return q


def homogeneous_random_check(n_sets: int = 200, seed: int = 11) -> Dict:
    """Operator optimum vs welfare optimum on random parameter sets: it should
    equal the best welfare over n <= n_star with zero device surplus."""
    rng = np.random.default_rng(seed)
    match = over = n_eq_dag = 0
    max_gap = 0.0
    zero_surplus = 0
    for _ in range(n_sets):
        q = random_params(rng)
        n_dag, n_star = game.social_optimum(q), game.nash_equilibrium(q, 0.0)
        res = operator_brute_force(q, step=2e-3)
        # grid step 2e-3: allow one step of revenue loss
        target_n = min(n_dag, n_star)
        target_u = operator_utility(q, target_n, q.A - q.mu * target_n)
        gap = target_u - res["U_S"]
        max_gap = max(max_gap, gap)
        over += int(n_dag < n_star)
        match += int(gap <= q.N * 2e-3 + 1e-9)
        n_eq_dag += int(res["n_op"] == n_dag)
        surplus = res["n_op"] * (q.A - q.mu * res["n_op"] - res["p_op"])
        zero_surplus += int(surplus <= q.N * 2e-3 + 1e-9)
    return {"n_sets": n_sets, "seed": seed, "n_dag_lt_n_star": over,
            "operator_matches_min_ndag_nstar": match,
            "operator_n_equals_n_dagger": n_eq_dag,
            "device_surplus_zero_within_grid": zero_surplus,
            "max_utility_gap_to_upper_end_price": max_gap}


# heterogeneous populations
def hetero_decomposition(pop: robustness.HeteroPopulation, S: np.ndarray, price: float) -> Dict:
    """Split set_welfare(S) into operator utility and device surplus."""
    n = int(np.size(S))
    if n == 0:
        return {"n": 0, "U_S": 0.0, "freshness": 0.0, "revenue": 0.0, "surplus": 0.0, "W": 0.0}
    fresh = float(np.sum((pop.A_G[S] - pop.A[S]) - (pop.kappa[S] - pop.mu[S]) * n))
    rev = price * n
    surplus = float(np.sum(pop.A[S] - pop.mu[S] * n - price))
    return {"n": n, "U_S": fresh + rev, "freshness": fresh, "revenue": rev,
            "surplus": surplus, "W": robustness.set_welfare(pop, S)}


def price_grid(pop: robustness.HeteroPopulation, step: float = 0.0025) -> np.ndarray:
    return np.arange(0.0, float(pop.A.max()) + step, step)


def study_population(pop: robustness.HeteroPopulation, base: Params,
                     grid: Optional[np.ndarray] = None) -> Dict:
    """Operator, welfare-maximizing and design-rule prices on one population."""
    grid = price_grid(pop) if grid is None else grid
    sets = [robustness.equilibrium_set(pop, float(q)) for q in grid]
    dec = [hetero_decomposition(pop, S, float(q)) for S, q in zip(sets, grid)]
    u = np.array([d["U_S"] for d in dec])
    w = np.array([d["W"] for d in dec])
    i_op = int(np.argmax(u))            # first maximizer = lowest such price
    i_w = int(np.argmax(w))
    n_opt, v_opt = robustness.social_optimum(pop)
    S0 = robustness.equilibrium_set(pop, 0.0)
    v_base = robustness.set_welfare(pop, S0)
    p_rule = robustness.mean_field_price(pop, 0.0, np.random.default_rng(0))
    S_r = robustness.equilibrium_set(pop, p_rule)
    d_r = hetero_decomposition(pop, S_r, p_rule)
    denom = v_opt - v_base

    def rec(d, price):
        return {"price": float(price), "n": d["n"], "W": d["W"], "U_S": d["U_S"],
                "surplus": d["surplus"],
                "R": (d["W"] - v_base) / denom if abs(denom) > 1e-12 else 1.0}
    return {"n_opt": n_opt, "V_opt": v_opt, "V_base": v_base,
            "operator": rec(dec[i_op], grid[i_op]),
            "welfare": rec(dec[i_w], grid[i_w]),
            "rule": rec(d_r, p_rule)}


def hetero_study(base: Params, sigmas=(0.1, 0.25, 0.5), draws: int = 400,
                 seed: int = 20240) -> Dict:
    """Monopoly distortion under heterogeneity."""
    out = {}
    for sg in sigmas:
        rng = np.random.default_rng(seed + int(round(sg * 1000)))
        recs = []
        for _ in range(draws):
            pop = robustness.draw_population(base, sg, rng)
            recs.append(study_population(pop, base))
        agg = {"sigma": sg, "draws": draws, "seed": seed + int(round(sg * 1000))}
        n_opt = np.array([r["n_opt"] for r in recs])
        for key in ("operator", "welfare", "rule"):
            R = np.array([r[key]["R"] for r in recs])
            n = np.array([r[key]["n"] for r in recs])
            price = np.array([r[key]["price"] for r in recs])
            W = np.array([r[key]["W"] for r in recs])
            sur = np.array([r[key]["surplus"] for r in recs])
            pos = W > 1e-12
            agg[key] = {
                "R_mean": float(R.mean()), "R_median": float(np.median(R)),
                "R_p10": float(np.percentile(R, 10)), "R_p90": float(np.percentile(R, 90)),
                "frac_R_negative": float(np.mean(R < 0)),
                "n_mean": float(n.mean()), "price_mean": float(price.mean()),
                "price_median": float(np.median(price)),
                "frac_under_admit": float(np.mean(n < n_opt)),
                "frac_over_admit": float(np.mean(n > n_opt)),
                "frac_exact_load": float(np.mean(n == n_opt)),
                "mean_n_minus_nopt": float((n - n_opt).mean()),
                "surplus_share_mean": float(np.mean(sur[pos] / W[pos])) if pos.any() else float("nan"),
                "surplus_share_pooled": float(sur.sum() / W.sum()) if W.sum() > 0 else float("nan"),
                "W_mean": float(W.mean()),
            }
        agg["n_opt_mean"] = float(n_opt.mean())
        agg["V_opt_mean"] = float(np.mean([r["V_opt"] for r in recs]))
        agg["V_base_mean"] = float(np.mean([r["V_base"] for r in recs]))
        agg["op_price_below_welfare_price_frac"] = float(np.mean(
            [r["operator"]["price"] < r["welfare"]["price"] - 1e-12 for r in recs]))
        agg["op_price_above_welfare_price_frac"] = float(np.mean(
            [r["operator"]["price"] > r["welfare"]["price"] + 1e-12 for r in recs]))
        agg["op_under_admits_vs_welfare_price_frac"] = float(np.mean(
            [r["operator"]["n"] < r["welfare"]["n"] for r in recs]))
        out[f"sigma_{sg}"] = agg
    return out


# runtime scaling, each point in a subprocess with a timeout
SERIES = {
    "pycid_ne": list(range(2, 8)),
    "pycid_spe_k3": list(range(2, 6)),
    "pycid_spe_k5": list(range(2, 6)),
    "pycid_do": list(range(2, 11)),
    "pycid_rreach": [2, 5, 10, 20, 50, 100, 200],
    "scm_ici": [2, 5, 10, 20, 50, 100, 200],
    "closed_form": [10, 100, 1000, 10000],
    "hetero": [10, 100, 1000, 3000, 10000],
}


def _timed(fn):
    t0 = time.perf_counter()
    val = fn()
    return time.perf_counter() - t0, val


def worker(kind: str, n: int) -> Dict:
    base = Params()
    if kind.startswith("pycid") or kind == "scm_ici":
        from . import macid, scm
    if kind == "pycid_ne":
        q = replace(base, N=n, r=5e6, F_S=5e9)
        t_b, m0 = _timed(lambda: macid.build_baseline(q, n))
        t_s, ne = _timed(lambda: macid.pure_equilibria(m0, list(range(1, n + 1))))
        return {"build": t_b, "solve": t_s, "total": t_b + t_s, "n_ne": len(ne)}
    if kind in ("pycid_spe_k3", "pycid_spe_k5"):
        k = 3 if kind.endswith("k3") else 5
        q = replace(base, N=n, r=5e6, F_S=5e9)
        prices = [0.0, 0.3, 0.6, 0.8, 1.1][:k] if k == 5 else [0.0, 0.4, 0.8]
        t_b, mp = _timed(lambda: macid.build_mechanism(q, n, prices=prices,
                                                       server_utility="eq16", round_to=9))
        t_s, spe = _timed(lambda: macid.subgame_perfect_equilibria(mp, list(range(1, n + 1))))
        return {"build": t_b, "solve": t_s, "total": t_b + t_s, "n_spe": len(spe)}
    if kind == "pycid_do":
        q = replace(base, N=n, r=5e6, F_S=5e9)
        t_b, m0 = _timed(lambda: macid.build_baseline(q, n))
        do = {f"D{j}": 0 for j in range(2, n + 1)}
        do["D1"] = 1
        t_q, val = _timed(lambda: macid.interventional_utility(m0, 1, do))
        return {"build": t_b, "query": t_q, "total": t_b + t_q, "value": val}
    if kind == "pycid_rreach":
        edges = scm.baseline_edges(n)
        dev = list(range(1, n + 1))
        from . import macid as _m
        t_b, m0 = _timed(lambda: _m.CausalEdgeMACID(
            edges, agent_decisions={0: [], **{i: [f"D{i}"] for i in dev}},
            agent_utilities={0: ["UG"], **{i: [f"U{i}"] for i in dev}}))
        t_q, val = _timed(lambda: (m0.is_r_reachable("D1", "U1"), m0.is_r_reachable("D1", "UG")))
        return {"build": t_b, "query": t_q, "total": t_q, "value": list(map(bool, val))}
    if kind == "scm_ici":
        edges = scm.baseline_edges(n)
        t_q, val = _timed(lambda: (scm.admits_ici(edges, "D1", "U1", ["U1"]),
                                   scm.admits_ici(edges, "D1", "UG", ["U1"])))
        return {"query": t_q, "total": t_q, "value": list(map(bool, val))}
    if kind == "closed_form":
        q = replace(base, N=n)
        t_ne, a = _timed(lambda: game.nash_equilibrium(q, 0.0))
        t_so, b = _timed(lambda: game.social_optimum(q))
        t_op, c = _timed(lambda: game.optimal_price(q))
        return {"ne": t_ne, "opt": t_so, "price": t_op, "total": t_ne + t_so + t_op,
                "n_star": a, "n_dag": b}
    if kind == "hetero":
        q = replace(base, N=n)
        rng = np.random.default_rng(1)
        pop = robustness.draw_population(q, 0.25, rng)
        t_e, e = _timed(lambda: robustness.equilibrium(pop, 0.0))
        t_s, so = _timed(lambda: robustness.social_optimum(pop))
        return {"eq": t_e, "opt": t_s, "total": t_e + t_s, "n_eq": e[0], "n_opt": so[0]}
    raise ValueError(kind)


def run_point(kind: str, n: int, timeout: float) -> Dict:
    cmd = [sys.executable, "-m", "causal_edge.rev_operator", "--worker", kind, str(n)]
    t0 = time.perf_counter()
    try:
        cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                            cwd=os.getcwd(), env=dict(os.environ, PYTHONPATH=os.getcwd()))
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "wall": time.perf_counter() - t0, "timeout": timeout}
    wall = time.perf_counter() - t0
    if cp.returncode != 0:
        return {"status": "error", "wall": wall, "stderr": cp.stderr[-400:]}
    try:
        rec = json.loads(cp.stdout.strip().splitlines()[-1])
    except Exception:
        return {"status": "error", "wall": wall, "stdout": cp.stdout[-200:]}
    rec.update(status="ok", wall=wall)
    return rec


def fit_growth(ns, ts) -> Dict:
    """Fit log t = a + b N (exponential) and log t = a + b log N (power law).

    Uses points with t > 0.05 s where possible (below that, process overhead dominates).
    """
    ns, ts = np.asarray(ns, float), np.asarray(ts, float)
    keep = ts > 0.05
    if keep.sum() < 3:
        keep = np.ones_like(ts, bool)
    if keep.sum() < 3:
        return {"points": int(keep.sum())}
    x, y = ns[keep], np.log(ts[keep])

    def lin(u, v):
        b, a = np.polyfit(u, v, 1)
        res = v - (a + b * u)
        ss = float(np.sum((v - v.mean()) ** 2))
        return float(b), float(a), (1 - float(np.sum(res**2)) / ss) if ss > 0 else float("nan")
    be, ae, r2e = lin(x, y)
    bp, ap, r2p = lin(np.log(x), y)
    return {"points": int(keep.sum()), "exp_rate_per_device": be, "exp_factor_per_device": float(np.exp(be)),
            "exp_R2": r2e, "power_exponent": bp, "power_R2": r2p}


def runtime_study(limit: float = 120.0, series: Optional[Dict] = None,
                  verbose: bool = True) -> Dict:
    series = series or SERIES
    res: Dict[str, Dict] = {}
    for kind, ns in series.items():
        pts = []
        for n in ns:
            rec = run_point(kind, n, limit)
            rec["N"] = n
            pts.append(rec)
            if verbose:
                tot = rec.get("total", rec.get("wall"))
                print(f"  {kind:14s} N={n:6d} {rec['status']:8s} {tot:9.3f}s", flush=True)
            if rec["status"] != "ok":
                break
        ok = [(r["N"], r["total"]) for r in pts if r["status"] == "ok"]
        res[kind] = {"points": pts, "fit": fit_growth(*zip(*ok)) if len(ok) >= 3 else {}}
    return res


def write_runtime_dat(res: Dict, path: str = OUT_DAT) -> None:
    kinds = list(res)
    allN = sorted({r["N"] for k in kinds for r in res[k]["points"]})
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as fh:
        fh.write("N " + " ".join(kinds) + "\n")
        for n in allN:
            row = [str(n)]
            for k in kinds:
                v = next((r.get("total") for r in res[k]["points"]
                          if r["N"] == n and r["status"] == "ok"), None)
                row.append("nan" if v is None else f"{v:.6g}")
            fh.write(" ".join(row) + "\n")


# driver
def update_json(key: str, value, path: str = OUT_JSON) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = {}
    if os.path.exists(path):
        with open(path) as fh:
            data = json.load(fh)
    data[key] = value
    with open(path, "w") as fh:
        json.dump(data, fh, indent=1, sort_keys=True, default=float)


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["--worker"]:
        print(json.dumps(worker(argv[1], int(argv[2])), default=float))
        return 0
    parts = argv or ["A", "B", "C"]
    base = Params()
    if "A" in parts:
        t0 = time.time()
        th = homogeneous_theory(base)
        rc = homogeneous_random_check()
        update_json("homogeneous_theory", th)
        update_json("homogeneous_random_check", rc)
        print("A:", json.dumps(th, indent=1, default=float))
        print("A random:", rc, f"({time.time() - t0:.1f}s)")
    if "B" in parts:
        t0 = time.time()
        hs = hetero_study(base)
        update_json("hetero", hs)
        for k, v in hs.items():
            print(k, {m: {a: round(b, 4) for a, b in v[m].items() if a in
                          ("R_mean", "R_median", "R_p10", "frac_under_admit", "surplus_share_mean",
                           "price_mean", "n_mean")} for m in ("operator", "welfare", "rule")})
        print(f"B done in {time.time() - t0:.1f}s")
    if "C" in parts:
        res = runtime_study()
        update_json("runtime", res)
        write_runtime_dat(res)
        for k, v in res.items():
            print(k, v["fit"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
