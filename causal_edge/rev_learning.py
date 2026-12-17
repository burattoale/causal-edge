"""Distribution of offloader counts reached by the learners.

Trains each learning arm (5000 episodes, seeds 1..20) and records n_t per episode.
Two evaluations: last200 (last 200 training episodes, residual epsilon 0.0446) and
greedy (200 episodes of the final policies, exploration off, learning frozen).
Welfare gap of an episode is 1 - V(n)/V(n_dag), V = game.social_value.

Run: python -m causal_edge.rev_learning [--seeds 20] [--workers 2]
"""
from __future__ import annotations

from .paths import PAPER_DIR
import json
import os
import sys
from typing import Dict, List, Tuple

import numpy as np

from .model import Params
from . import game, madrl, baselines

EPISODES = 5000
HORIZON = 200
NMAX = 20          # histogram support 0..N
SEEDS = tuple(range(1, 21))

# name -> (family, trainer kind, reward, price key)
ARMS: Dict[str, Tuple[str, str, str, str]] = {
    "dqn_unpriced":   ("dqn", "dqn", "independent", "none"),
    "dqn_pmid":       ("dqn", "dqn", "independent", "mid"),
    "dqn_pdag":       ("dqn", "dqn", "independent", "dag"),
    "tab_unpriced":   ("tabular", "tab", "independent", "none"),
    "tab_pmid":       ("tabular", "tab", "independent", "mid"),
    "pg_own":         ("pg", "pg", "independent", "none"),
    "pg_own_pmid":    ("pg", "pg", "independent", "mid"),
    "pg_team":        ("pg", "pg", "team", "none"),
    "pg_difference":  ("pg", "pg", "difference", "none"),
}
# unpriced reference arm per family, for the relative gap
REFERENCE = {"dqn": "dqn_unpriced", "tabular": "tab_unpriced", "pg": "pg_own"}


def _price(p: Params, key: str) -> float:
    return {"none": 0.0, "mid": game.robust_price(p),
            "dag": game.optimal_price(p)}[key]


def greedy_rollout(kind: str, policy: dict, N: int, episodes: int = HORIZON,
                   seed: int = 0) -> np.ndarray:
    """Offloader counts of the frozen final policies, exploration off.

    DQN/tabular feed back the previous load, started from the last training load;
    pg uses pi > 0.5.
    """
    if kind == "pg":
        n = int((policy["prob"] > 0.5).sum())
        return np.full(episodes, n, dtype=int)
    n_prev = int(policy["n_last"])
    out = np.zeros(episodes, dtype=int)
    if kind == "dqn":
        g = policy["map"]
        for t in range(episodes):
            n_prev = int(g[n_prev]); out[t] = n_prev
        return out
    Q = policy["Q"]                      # tabular: ties broken at random
    rng = np.random.default_rng(10_000 + seed)
    for t in range(episodes):
        q = Q[:, n_prev, :]
        a = np.where(q[:, 1] > q[:, 0], 1,
                     np.where(q[:, 1] < q[:, 0], 0, rng.integers(0, 2, size=N)))
        n_prev = int(a.sum()); out[t] = n_prev
    return out


def run_one(args) -> dict:
    """Train one (arm, seed); returns the n_t series and the greedy series."""
    arm, seed = args
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:  # pragma: no cover
        pass
    p = Params()
    _, kind, reward, pk = ARMS[arm]
    price = _price(p, pk)
    if kind == "dqn":
        h, _, pol = madrl.train_deep(p, price, episodes=EPISODES, seed=seed,
                                     return_policy=True)
    elif kind == "tab":
        h, _, pol = madrl.train_tabular(p, price, episodes=EPISODES, seed=seed,
                                        return_policy=True)
    else:
        h, _, pol = baselines.train(p, reward=reward, price=price,
                                    episodes=EPISODES, seed=seed,
                                    return_policy=True)
    g = greedy_rollout(kind, pol, p.N, seed=seed)
    return {"arm": arm, "seed": seed, "n": h.astype(int), "greedy": g,
            "map": pol.get("map", None)}


def summarize(series: np.ndarray, p: Params) -> dict:
    # series: (S, T) array of offloader counts
    n_dag = game.social_optimum(p)
    V = np.array([game.social_value(p, k) for k in range(p.N + 1)])
    S = series.shape[0]
    hist_seed = np.stack([np.bincount(s, minlength=p.N + 1) for s in series])
    pooled = hist_seed.sum(axis=0)
    gap = 1.0 - V[series] / V[n_dag]
    seed_mean = series.mean(axis=1)
    return {
        "seeds": S, "horizon": int(series.shape[1]),
        "hist_pooled": pooled.tolist(),
        "hist_per_seed": hist_seed.tolist(),
        "mean_n": float(seed_mean.mean()),
        "sd_n_across_seeds": float(seed_mean.std()),          # ddof=0
        "sd_n_across_seeds_ddof1": float(seed_mean.std(ddof=1)) if S > 1 else 0.0,
        "sd_n_within_seed": float(series.std(axis=1).mean()),
        "per_seed_mean_n": seed_mean.tolist(),
        "p_n_dag": float((series == n_dag).mean()),
        "p_n_dag_per_seed": (series == n_dag).mean(axis=1).tolist(),
        "p_n_within1": float((np.abs(series - n_dag) <= 1).mean()),
        "p_n_ge_nstar": float((series >= game.nash_equilibrium(p, 0.0)).mean()),
        "mean_gap": float(gap.mean()),
        "sd_gap_across_seeds": float(gap.mean(axis=1).std()),
        "mean_V_over_Vdag": float((V[series] / V[n_dag]).mean()),
        "frac_seeds_all_at_n_dag": float((series == n_dag).all(axis=1).mean()),
        "n_seeds_all_at_n_dag": int((series == n_dag).all(axis=1).sum()),
    }


def analyse(results: List[dict], p: Params, subset: Tuple[int, ...] = SEEDS) -> dict:
    out: Dict[str, dict] = {}
    for arm in ARMS:
        rs = sorted([r for r in results if r["arm"] == arm and r["seed"] in subset],
                    key=lambda r: r["seed"])
        if not rs:
            continue
        out[arm] = {
            "family": ARMS[arm][0],
            "seeds_used": [r["seed"] for r in rs],
            "last200": summarize(np.stack([r["n"][-HORIZON:] for r in rs]), p),
            "greedy": summarize(np.stack([r["greedy"] for r in rs]), p),
        }
    for arm, d in out.items():
        ref = out.get(REFERENCE[d["family"]])
        for ev in ("last200", "greedy"):
            g0 = ref[ev]["mean_gap"] if ref else float("nan")
            d[ev]["gap_relative_to_unpriced"] = (
                d[ev]["mean_gap"] / g0 if g0 not in (0, float("nan")) else None)
    return out


def write_dat(path: str, analysis: dict, N: int) -> None:
    cols, data = [], []
    for arm, d in analysis.items():
        for ev in ("last200", "greedy"):
            h = np.array(d[ev]["hist_pooled"], dtype=float)
            cols.append(f"{arm}_{ev}")
            data.append(h / h.sum())
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("n " + " ".join(cols) + "\n")
        np.savetxt(f, np.column_stack([np.arange(N + 1)] + data),
                   fmt=["%d"] + ["%.5f"] * len(data))


def main(argv=None) -> None:  # pragma: no cover
    import argparse, multiprocessing as mp, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    seeds = tuple(range(1, a.seeds + 1))
    p = Params()
    jobs = [(arm, s) for arm in ARMS for s in seeds]
    t0 = time.time()
    with mp.get_context("spawn").Pool(a.workers) as pool:
        results = []
        for i, r in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1)):
            results.append(r)
            if (i + 1) % 10 == 0:
                print(f"{i+1}/{len(jobs)} done, {time.time()-t0:.0f}s", flush=True)
    full = analyse(results, p, seeds)
    sub = analyse(results, p, tuple(s for s in seeds if s <= 5))
    V = [game.social_value(p, k) for k in range(p.N + 1)]
    out = {
        "meta": {"episodes": EPISODES, "horizon": HORIZON, "seeds": list(seeds),
                 "n_star": game.nash_equilibrium(p, 0.0),
                 "n_dag": game.social_optimum(p),
                 "p_mid": game.robust_price(p), "p_dag": game.optimal_price(p),
                 "eps_final": 0.02 + 0.48 * float(np.exp(-3 * (EPISODES - 1) / EPISODES)),
                 "V": V, "runtime_s": time.time() - t0},
        "arms_all_seeds": full,
        "arms_paper_seeds_1to5": sub,
    }
    od = os.path.join(here, "results", "revision")
    os.makedirs(od, exist_ok=True)
    with open(os.path.join(od, "learning.json"), "w") as f:
        json.dump(out, f, indent=1)
    write_dat(os.path.join(here, PAPER_DIR, "figures", "data", "rev_learning_hist.dat"),
              full, p.N)
    print("done", time.time() - t0)


if __name__ == "__main__":  # pragma: no cover
    main()
