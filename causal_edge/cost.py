"""Cost of obtaining and re-obtaining the optimal allocation, learning vs closed form.

compute: interactions a learner needs before its 200-episode moving average stays
within one device of n_dagger, against N. transfer: same after the task compute
size is halved mid-run (n_dagger 3 -> 2, price 0.45 -> 0.20 J). externality:
sampling cost of estimating X(n) against its exact expression.

The compute gap compares model-based analysis with model-free learning; a classical
congestion-game treatment gives the same closed form. What is specific to the causal
layer is that X(n) comes decomposed by edge (D_i -> U_j and D_i -> U_S) and that the
repair is identified from paths (instrumental control incentive).
"""
from __future__ import annotations

import time
from typing import Dict, Tuple

import numpy as np

from .model import Params
from . import game, baselines


# population sizes for the cost sweep; every point trains several learners
COST_N = (5, 10, 20, 50, 100)
COST_SEEDS = (1, 2, 3)
COST_EPISODES = 6000

# task compute size steps by W_AFTER_FACTOR at the midpoint of the run.
# Re-weighting theta barely moves the optimum (2.63 at theta = 0 down to 2.50 as
# theta -> inf, since theta enters A_G and nu in the same proportion), so the shift
# has to hit the workload. Halving w moves n_dagger 3 -> 2 and the price 0.45 -> 0.20 J.
# Doubling gives a continuous vertex at 3.5, between two integers of equal welfare,
# so a frozen policy would lose nothing.
W_AFTER_FACTOR = 0.5
TRANSFER_EPISODES = 6000
TRANSFER_SEEDS = (1, 2, 3, 4, 5)


def closed_form_seconds(p: Params, repeats: int = 2000) -> float:
    """Mean wall-clock seconds for n_dagger and p_star (integer scan over N+1 allocations)."""
    t0 = time.perf_counter()
    for _ in range(repeats):
        game.social_optimum(p)
        game.optimal_price(p)
    return (time.perf_counter() - t0) / repeats


def learner_cost(p: Params, reward: str, seeds: Tuple[int, ...] = COST_SEEDS,
                 episodes: int = COST_EPISODES) -> Dict:
    """Episodes, interactions and seconds to reach n_dagger.

    One interaction is one agent acting once, so an episode costs N. Runs that
    never settle are left out of the means and counted in settled_seeds.
    """
    target = game.social_optimum(p)
    eps, secs, settled = [], [], 0
    for s in seeds:
        t0 = time.perf_counter()
        hist, _ = baselines.train(p, reward=reward, price=0.0,
                                  episodes=episodes, seed=s)
        secs.append(time.perf_counter() - t0)
        e = baselines.episodes_to_converge(hist, target)
        if e >= 0:
            eps.append(e)
            settled += 1
    mean_ep = float(np.mean(eps)) if eps else float("nan")
    return {
        "reward": reward,
        "episodes": mean_ep,
        "interactions": mean_ep * p.N,
        "seconds": float(np.mean(secs)),
        "settled_seeds": settled,
        "total_seeds": len(seeds),
    }


def sweep_cost(base: Params, ns: Tuple[int, ...] = COST_N) -> Dict:
    out = {k: [] for k in ("N", "closed_s", "diff_ep", "diff_int", "diff_s",
                           "team_ep", "team_int", "team_s")}
    for N in ns:
        p = Params(**{**base.__dict__, "N": int(N)})
        out["N"].append(N)
        out["closed_s"].append(closed_form_seconds(p))
        for tag, reward in (("diff", "difference"), ("team", "team")):
            c = learner_cost(p, reward)
            out[f"{tag}_ep"].append(c["episodes"])
            out[f"{tag}_int"].append(c["interactions"])
            out[f"{tag}_s"].append(c["seconds"])
    return {k: np.asarray(v, dtype=float) for k, v in out.items()}


def train_with_shift(
    p_before: Params,
    p_after: Params,
    reward: str,
    episodes: int = TRANSFER_EPISODES,
    lr: float = 0.05,
    seed: int = 0,
) -> np.ndarray:
    """Train through a parameter change at episodes // 2 and return the offload history.

    The learner is not told about the change; optimiser state carries over, so
    this is adaptation, not a cold restart.
    """
    fn = baselines.REWARDS[reward]
    rng = np.random.default_rng(seed)
    w = np.zeros(p_before.N)
    base = np.zeros(p_before.N)
    r_var = 1.0
    hist = np.zeros(episodes, dtype=float)
    switch = episodes // 2

    for t in range(episodes):
        p = p_before if t < switch else p_after
        prob = 1.0 / (1.0 + np.exp(-w))
        a = (rng.random(p.N) < prob).astype(int)
        n = int(a.sum())
        r = fn(p, a, n, 0.0)
        r_var = 0.99 * r_var + 0.01 * float(r.var() + 1e-9)
        adv = (r - base) / (np.sqrt(r_var) + 1e-6)
        base = 0.99 * base + 0.01 * r
        w += lr * adv * (a - prob)
        w = np.clip(w, -12, 12)
        hist[t] = n
    return hist


def transfer_study(base: Params, w_factor: float = W_AFTER_FACTOR,
                   episodes: int = TRANSFER_EPISODES,
                   seeds: Tuple[int, ...] = TRANSFER_SEEDS) -> Dict:
    """Re-convergence episodes and welfare regret of each route after the workload shift.

    The closed form recomputes the price from the new parameters, so both are 0.
    The frozen arm keeps the old allocation, so its regret is per episode, not one-off.
    """
    after = Params(**{**base.__dict__, "w": base.w * float(w_factor)})
    n_dag_after = game.social_optimum(after)
    n_dag_before = game.social_optimum(base)
    v_opt = game.social_value(after, n_dag_after)
    switch = episodes // 2

    results = {}
    for reward in ("difference", "team"):
        re_eps, regrets = [], []
        for s in seeds:
            h = train_with_shift(base, after, reward, episodes=episodes, seed=s)
            post = h[switch:]
            e = baselines.episodes_to_converge(post, n_dag_after)
            if e >= 0:
                re_eps.append(e)
                window = post[:e]
                reg = np.array([v_opt - game.social_value(after, int(round(x)))
                                for x in window])
                regrets.append(float(reg.sum()))
        finals = []
        for s in seeds:
            h = train_with_shift(base, after, reward, episodes=episodes, seed=s)
            finals.append(float(h[-500:].mean()))
        results[reward] = {
            "reconverge_episodes": float(np.mean(re_eps)) if re_eps else float("nan"),
            "regret": float(np.mean(regrets)) if regrets else float("nan"),
            "settled_seeds": len(re_eps),
            "settled_after_shift": float(np.mean(finals)),
            "settled_after_shift_sd": float(np.std(finals)),
        }

    # control: can each learner solve the new instance from scratch with the same budget?
    for reward in ("difference", "team"):
        cold = []
        for s in seeds:
            h, _ = baselines.train(after, reward=reward, episodes=episodes,
                                   seed=s)
            cold.append(float(h[-500:].mean()))
        results[reward]["cold_start_settled"] = float(np.mean(cold))
        results[reward]["cold_start_sd"] = float(np.std(cold))

    v_frozen = game.social_value(after, n_dag_before)
    results["frozen"] = {
        "n_held": n_dag_before,
        "regret_per_episode": v_opt - v_frozen,
        "efficiency": v_frozen / v_opt if v_opt else 1.0,
    }
    results["closed_form"] = {
        "reconverge_episodes": 0.0,
        "regret": 0.0,
        "seconds": closed_form_seconds(after),
        "n_new": n_dag_after,
        "price_new": game.optimal_price(after),
    }
    results["_meta"] = {
        "w_before": base.w, "w_after": base.w * w_factor,
        "n_dagger_before": n_dag_before, "n_dagger_after": n_dag_after,
        "episodes": episodes, "seeds": len(seeds),
    }
    return results


def externality_estimation(p: Params, n: int, sample_grid: Tuple[int, ...] =
                           (10, 30, 100, 300, 1000, 3000, 10000),
                           noise: float = 0.1, seeds: int = 40) -> Dict:
    """RMS relative error of estimating X(n) from m noisy with/without trials.

    Estimator is a difference of two sample means (relative noise), so the error
    falls as 1/sqrt(m). Also returns the exact value and its edge-wise split.
    """
    from . import scm
    exact = scm.causal_externality(p, n - 1)
    # edge-wise split: peers, then global objective
    peer = -p.mu * (n - 1)
    glob = -p.theta_prime * (2 * n - 1) + p.theta * p.L_loc

    rng = np.random.default_rng(0)
    scale = abs(exact) if abs(exact) > 1e-12 else 1.0
    errs = []
    for m in sample_grid:
        e = []
        for _ in range(seeds):
            on = rng.normal(0.0, noise * scale, size=m)
            off = rng.normal(0.0, noise * scale, size=m)
            est = exact + on.mean() - off.mean()
            e.append((est - exact) / scale)
        errs.append(float(np.sqrt(np.mean(np.square(e)))))
    return {
        "m": np.asarray(sample_grid, dtype=float),
        "rms_rel_error": np.asarray(errs, dtype=float),
        "exact": exact,
        "peer_term": peer,
        "global_term": glob,
        "noise": noise,
    }
