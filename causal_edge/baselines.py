"""Learning baselines across informational classes.

All learners are the softmax REINFORCE rule of madrl.train_reference; only the
reward (what each agent observes) changes.

independent: reward U_i; settles near n_star, near n_dagger under the broadcast price.
difference: W(n) - W(n - D_i), the interventional contrast phi(n) + X(n); needs a
    counterfactual simulator; settles about one device below n_dagger.
team: W(n)/N shared by all; reaches n_dagger here but needs global welfare.
price_search: the server tunes the price by an epsilon-greedy bandit over a grid
    on [0, A], observing welfare with relative noise.
"""
from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np

from .model import Params
from . import game


RewardFn = Callable[[Params, np.ndarray, int, float], np.ndarray]


# reward structures: (params, actions, n, price) -> per-agent reward
def reward_independent(p: Params, a: np.ndarray, n: int,
                       price: float) -> np.ndarray:
    """U_i, the private device utility (Layer 1 only)."""
    return np.where(a == 1,
                    -(p.gamma * p.L_off(n) + p.e_off + price),
                    -p.C_loc)


def reward_difference(p: Params, a: np.ndarray, n: int,
                      price: float) -> np.ndarray:
    """W(n) - W(n - D_i) (difference reward / wonderful life utility).

    Offloaders get the change in global welfare they cause, local devices 0, so
    the best response is the planner's condition and the fixed point is n_dagger.
    price is ignored on purpose (it would double-count the externality).
    """
    marginal = game.welfare(p, n) - game.welfare(p, max(n - 1, 0))
    return np.where(a == 1, marginal, 0.0)


def reward_team(p: Params, a: np.ndarray, n: int, price: float) -> np.ndarray:
    """W(n)/N shared by all agents."""
    return np.full(p.N, game.welfare(p, n) / p.N)


REWARDS: Dict[str, RewardFn] = {
    "independent": reward_independent,
    "difference": reward_difference,
    "team": reward_team,
}

# what each arm must observe
REQUIREMENTS = {
    "independent": "own utility only",
    "difference": "global welfare + counterfactual simulator",
    "team": "global welfare",
    "price_search": "global welfare (server side) + tuning budget",
}


def train(
    p: Params,
    reward: str = "independent",
    price: float = 0.0,
    episodes: int = 4000,
    lr: float = 0.05,
    seed: int = 0,
    return_policy: bool = False,
):
    """Train p.N agents under the named reward; returns (n_per_episode, final_n).

    Same as madrl.train_reference except for the reward. return_policy=True
    appends {"prob": final policies}.
    """
    if reward not in REWARDS:
        raise ValueError(f"unknown reward {reward!r}; "
                         f"expected one of {sorted(REWARDS)}")
    fn = REWARDS[reward]
    rng = np.random.default_rng(seed)
    w = np.zeros(p.N)
    base = np.zeros(p.N)
    r_var = 1.0
    n_hist = np.zeros(episodes, dtype=float)

    for t in range(episodes):
        prob = 1.0 / (1.0 + np.exp(-w))
        a = (rng.random(p.N) < prob).astype(int)
        n = int(a.sum())
        r = fn(p, a, n, price)

        r_var = 0.99 * r_var + 0.01 * float(r.var() + 1e-9)
        adv = (r - base) / (np.sqrt(r_var) + 1e-6)
        base = 0.99 * base + 0.01 * r
        w += lr * adv * (a - prob)
        w = np.clip(w, -12, 12)
        n_hist[t] = n

    if return_policy:
        return (n_hist, float((1.0 / (1.0 + np.exp(-w))).sum()),
                {"prob": 1.0 / (1.0 + np.exp(-w))})
    return n_hist, float((1.0 / (1.0 + np.exp(-w))).sum())


def episodes_to_converge(hist: np.ndarray, target: int, tol: float = 1.0,
                         window: int = 200) -> int:
    """First episode from which the window-average stays within tol of target; -1 if never.

    tol = one device since n is integer; staying there to the end excludes
    trajectories that merely pass through the target.
    """
    if hist.size < window:
        return -1
    k = np.ones(window) / window
    sm = np.convolve(hist, k, mode="valid")
    ok = np.abs(sm - target) <= tol
    if not ok.any():
        return -1
    bad = np.flatnonzero(~ok)
    start = 0 if bad.size == 0 else int(bad[-1]) + 1
    return -1 if start >= ok.size else start + window


# server-side price search
def price_search(
    p: Params,
    episodes: int = 4000,
    grid: int = 21,
    eps: float = 0.2,
    noise: float = 0.01,
    seed: int = 0,
) -> Dict:
    """Epsilon-greedy bandit over broadcast prices, observing only welfare.

    Each episode the server picks a price from a uniform grid on [0, A]; devices
    best-respond exactly (generous to this baseline) and the server sees welfare
    with relative noise. Returns the selected price, the episode after which the
    greedy arm is always implementing, and its efficiency.
    """
    rng = np.random.default_rng(seed)
    prices = np.linspace(0.0, p.A, grid)
    n_dag = game.social_optimum(p)
    v_opt = game.social_value(p, n_dag)

    counts = np.zeros(grid)
    means = np.zeros(grid)
    best_hist = np.zeros(episodes, dtype=float)
    rec_hist = np.zeros(episodes, dtype=float)
    v_star = game.social_value(p, game.nash_equilibrium(p, 0.0))

    # grid points that implement n_dagger
    implements = np.array([game.nash_equilibrium(p, float(pr)) == n_dag
                           for pr in prices])

    for t in range(episodes):
        if rng.random() < eps or counts.min() == 0:
            arm = int(rng.integers(grid))
        else:
            arm = int(np.argmax(means))
        n_eq = game.nash_equilibrium(p, float(prices[arm]))
        v = game.social_value(p, n_eq)
        v_obs = v + rng.normal(0.0, noise * max(abs(v_opt), 1e-9))
        counts[arm] += 1
        means[arm] += (v_obs - means[arm]) / counts[arm]
        best_hist[t] = 1.0 if implements[int(np.argmax(means))] else 0.0
        n_g = game.nash_equilibrium(p, float(prices[int(np.argmax(means))]))
        rec_hist[t] = ((game.social_value(p, n_g) - v_star)
                       / (v_opt - v_star)) if v_opt != v_star else 1.0

    bad = np.flatnonzero(best_hist == 0.0)
    settled = int(bad[-1]) + 1 if bad.size else 0
    settled = -1 if settled >= episodes else settled

    arm = int(np.argmax(means))
    n_eq = game.nash_equilibrium(p, float(prices[arm]))
    return {
        "grid": grid,
        "episodes": episodes,
        "noise": noise,
        "selected_price": float(prices[arm]),
        "selected_n": n_eq,
        "optimal_price": game.optimal_price(p),
        "n_dagger": n_dag,
        "episodes_to_settle": settled,
        "efficiency": game.social_value(p, n_eq) / v_opt if v_opt else 1.0,
        "recovery_history": rec_hist,
    }


# comparison across informational classes
def compare(
    p: Params,
    episodes: int = 5000,
    seeds: Tuple[int, ...] = (1, 2, 3, 4, 5),
    stride: int = 20,
) -> Dict:
    """Run every arm; returns a summary and the trajectories.

    The independent arm runs twice, unpriced and at the robust price.
    """
    n_star = game.nash_equilibrium(p, 0.0)
    n_dag = game.social_optimum(p)
    p_rob = game.robust_price(p)

    arms = {
        "independent": (0.0, n_star),
        "independent_priced": (p_rob, n_dag),
        "difference": (0.0, n_dag),
        "team": (0.0, n_dag),
    }

    summary, curves = {}, {}
    for name, (price, target) in arms.items():
        reward = "independent" if name.startswith("independent") else name
        hists = []
        finals = []
        for s in seeds:
            h, f = train(p, reward=reward, price=price, episodes=episodes,
                         seed=s)
            hists.append(h)
            finals.append(f)
        H = np.vstack(hists)
        tail = H[:, -200:].mean(axis=1)
        conv = [episodes_to_converge(h, target) for h in hists]
        reached = [c for c in conv if c >= 0]
        summary[name] = {
            "target": target,
            "settled_mean": float(tail.mean()),
            "settled_sd": float(tail.std()),
            "final_mean": float(np.mean(finals)),
            "converged_seeds": len(reached),
            "episodes_to_target": float(np.mean(reached)) if reached else -1.0,
            "requires": REQUIREMENTS[reward if reward != "independent"
                                     else "independent"],
        }
        curves[name] = H

    for tag, nz in (("price_search", 0.01), ("price_search_noisy", 0.25)):
        summary[tag] = price_search(p, episodes=episodes, noise=nz)
        summary[tag]["requires"] = REQUIREMENTS["price_search"]
        # settling episode over 20 runs (one bandit run is noisy)
        runs = [price_search(p, episodes=episodes, noise=nz, seed=s)
                ["episodes_to_settle"] for s in range(20)]
        summary[tag]["settle_runs"] = runs

    # own-utility arm is bimodal across seeds (near 4.3 or at n_star): use 20 seeds
    tails = [train(p, reward="independent", price=0.0, episodes=episodes,
                   seed=s)[0][-200:].mean() for s in range(1, 21)]
    summary["independent"]["settled_mean_20"] = float(np.mean(tails))
    summary["independent"]["settled_sd_20"] = float(np.std(tails))
    summary["_meta"] = {"n_star": n_star, "n_dagger": n_dag,
                        "price": p_rob, "episodes": episodes,
                        "seeds": len(seeds), "stride": stride}
    return {"summary": summary, "curves": curves}


# interventional price: externality measured, not computed
def interventional_price(
    p: Params,
    sigma: float = 0.0,
    noise: float = 0.25,
    m: int = 25,
    step: float = 0.5,
    iters: int = 20,
    runs: int = 200,
    seed: int = 41,
) -> Dict:
    """Pigouvian price from an interventional estimate of the externality X.

    The server knows no utility. At the current price devices play the largest
    equilibrium; the server tags one offloader j (a local device if nobody
    offloads) and via admission control admits it in m slots and rejects it in m
    others, i.e. do(D_j = 1) vs do(D_j = 0). It sees everyone else's utility plus
    Gaussian noise with sd = noise * V(n_dagger), estimates X as the difference
    of the means and updates p <- max(0, (1-step) p - step X).
    Returns R and an at-optimal-load indicator per run and iteration.
    """
    from . import robustness as rob
    rng = np.random.default_rng(seed)
    v_ref = game.social_value(p, game.social_optimum(p))
    R = np.zeros((runs, iters))
    at_opt = np.zeros((runs, iters))
    for r in range(runs):
        pop = rob.draw_population(p, sigma, rng)
        n_opt, v_opt = rob.social_optimum(pop)
        _, v_base = rob.equilibrium(pop, 0.0)
        price = 0.0
        for k in range(iters):
            S = rob.equilibrium_set(pop, price)
            if S.size:
                j = int(rng.choice(S))
                with_j, without_j = S, S[S != j]
            else:
                j = int(rng.integers(pop.N))
                with_j, without_j = np.array([j]), S

            def others(T):
                n = T.size
                own = (pop.A[j] - pop.mu[j] * n) if j in T else 0.0
                return rob.set_welfare(pop, T) - own

            on = others(with_j) + rng.normal(0.0, noise * v_ref, m)
            off = others(without_j) + rng.normal(0.0, noise * v_ref, m)
            x_hat = float(on.mean() - off.mean())
            price = max(0.0, (1.0 - step) * price - step * x_hat)
            S_new = rob.equilibrium_set(pop, price)
            gap = v_opt - v_base
            R[r, k] = ((rob.set_welfare(pop, S_new) - v_base) / gap
                       if abs(gap) > 1e-12 else 1.0)
            at_opt[r, k] = float(S_new.size == n_opt)
    return {"slots_per_iter": 2 * m, "R": R, "at_opt": at_opt}
