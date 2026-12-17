"""Independent multi-agent RL learners on the offloading game.

Agents that maximise their own U_i without a causal model converge to the
selfish equilibrium n*; broadcasting the price steers the same learners to n_dagger.
Three learners: train_deep (independent DQN, PyTorch), train_reference (softmax
REINFORCE, numpy) and train_tabular (tabular Q). run() writes
figures/data/madrl_base.dat and madrl_priced.dat (episode n nlo nhi) and returns a summary.

The learners get game.robust_price (midpoint of the implementing interval), not
the upper endpoint p*: at p* the marginal device is indifferent and the learners
hover just below n_dagger. The summary also reports the p* outcome.
"""
from __future__ import annotations

from .paths import PAPER_DIR
import os
from typing import Dict, Tuple

import numpy as np

from .model import Params
from . import game


def train_reference(
    p: Params,
    price: float = 0.0,
    episodes: int = 4000,
    lr: float = 0.05,
    seed: int = 0,
    return_policy: bool = False,
):
    """Independent softmax policy-gradient learners; returns (n_per_episode, final_n).

    Agent i offloads w.p. sigma(w_i) and gets U_i (minus the price if it
    offloaded); REINFORCE with a per-agent baseline and online reward
    standardisation. return_policy=True appends {"prob": final policies}.
    """
    rng = np.random.default_rng(seed)
    w = np.zeros(p.N)                      # policy logits
    base = np.zeros(p.N)                   # reward baselines (running mean)
    r_mu, r_var, r_cnt = 0.0, 1.0, 1e-6    # global reward standardisation
    n_hist = np.zeros(episodes, dtype=float)

    for t in range(episodes):
        prob = 1.0 / (1.0 + np.exp(-w))
        a = (rng.random(p.N) < prob).astype(int)
        n = int(a.sum())
        r = np.where(a == 1,
                     -(p.gamma * p.L_off(n) + p.e_off + price),
                     -p.C_loc)
        r_cnt += p.N
        delta = r.mean() - r_mu
        r_mu += delta * p.N / r_cnt
        r_var = 0.99 * r_var + 0.01 * float(r.var() + 1e-9)
        adv = (r - base) / (np.sqrt(r_var) + 1e-6)
        base = 0.99 * base + 0.01 * r
        # Bernoulli REINFORCE: (a - prob) * advantage
        w += lr * adv * (a - prob)
        w = np.clip(w, -12, 12)
        n_hist[t] = n

    final_prob = 1.0 / (1.0 + np.exp(-w))
    if return_policy:
        return n_hist, float(final_prob.sum()), {"prob": final_prob.copy()}
    return n_hist, float(final_prob.sum())


def train_deep(
    p: Params,
    price: float = 0.0,
    episodes: int = 4000,
    hidden: int = 32,
    lr: float = 1e-3,
    eps_start: float = 0.5,
    eps_end: float = 0.02,
    seed: int = 0,
    return_policy: bool = False,
):
    """Independent Deep-Q agents (needs PyTorch); returns (n_per_episode, final_greedy_n).

    Each agent is an MLP Q_i(obs) -> R^2 on obs = [1, n_prev / N], trained online
    with epsilon-greedy exploration and a one-step bandit target on its own
    utility. The N agents are independent (own parameters, no gradient mixing)
    but stored as batched (N, in, out) tensors and run with one baddbmm per
    layer, which is much faster than N separate modules.
    return_policy=True appends {"map": g, "n_last": n}, g[k] = greedy offloaders
    when the previous episode had k.
    """
    try:
        import torch
        import torch.nn as nn
    except Exception as exc:  # pragma: no cover - torch absent here
        raise ImportError(
            "train_deep requires PyTorch. It is part of the project environment; "
            "see environment.yml, or run `python scripts/verify_env.py` to find "
            "out what is missing."
        ) from exc

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    N = p.N

    class IndependentQNets(nn.Module):
        """N independent 2-32-32-2 MLPs as batched parameters."""

        def __init__(self) -> None:
            super().__init__()
            dims = [2, hidden, hidden, 2]
            self.weights = nn.ParameterList()
            self.biases = nn.ParameterList()
            for fan_in, fan_out in zip(dims[:-1], dims[1:]):
                bound = 1.0 / np.sqrt(fan_in)
                self.weights.append(nn.Parameter(
                    torch.empty(N, fan_in, fan_out).uniform_(-bound, bound)))
                self.biases.append(nn.Parameter(
                    torch.empty(N, 1, fan_out).uniform_(-bound, bound)))

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (N, 1, in) -> (N, 1, 2), no mixing across agents
            h = x
            last = len(self.weights) - 1
            for k, (w, b) in enumerate(zip(self.weights, self.biases)):
                h = torch.baddbmm(b, h, w)
                if k != last:
                    h = torch.relu(h)
            return h

    nets = IndependentQNets()
    opt = torch.optim.Adam(nets.parameters(), lr=lr)

    n_prev = N // 2
    n_hist = np.zeros(episodes, dtype=float)
    idx = torch.arange(N)

    for t in range(episodes):
        eps = eps_end + (eps_start - eps_end) * np.exp(-3.0 * t / episodes)
        obs = torch.tensor([1.0, n_prev / N], dtype=torch.float32)
        obs = obs.view(1, 1, 2).expand(N, 1, 2)

        q = nets(obs).squeeze(1)                      # (N, 2)
        greedy_a = torch.argmax(q.detach(), dim=1).numpy()
        explore = rng.random(N) < eps
        actions = np.where(explore, rng.integers(0, 2, size=N), greedy_a)

        n = int(actions.sum())
        rewards = np.where(actions == 1,
                           -(p.gamma * p.L_off(n) + p.e_off + price),
                           -p.C_loc)

        # bandit TD update on the taken action; loss is a sum over agents, so
        # agent i's gradient depends on its own reward only
        a_t = torch.as_tensor(actions, dtype=torch.long)
        q_taken = q[idx, a_t]
        target = torch.as_tensor(rewards, dtype=torch.float32)
        loss = torch.nn.functional.mse_loss(q_taken, target, reduction="sum")
        opt.zero_grad()
        loss.backward()
        opt.step()

        n_hist[t] = n
        n_prev = n

    with torch.no_grad():
        obs = torch.tensor([1.0, n_prev / N], dtype=torch.float32).view(1, 1, 2).expand(N, 1, 2)
        greedy = int(torch.argmax(nets(obs).squeeze(1), dim=1).sum().item())
        if return_policy:
            gmap = np.zeros(N + 1, dtype=int)
            for k in range(N + 1):
                ok = torch.tensor([1.0, k / N], dtype=torch.float32
                                  ).view(1, 1, 2).expand(N, 1, 2)
                gmap[k] = int(torch.argmax(nets(ok).squeeze(1), dim=1).sum().item())
            return n_hist, float(greedy), {"map": gmap, "n_last": int(n_prev)}
    return n_hist, float(greedy)


def train_tabular(
    p: Params,
    price: float = 0.0,
    episodes: int = 5000,
    lr: float = 0.1,
    eps_start: float = 0.5,
    eps_end: float = 0.02,
    seed: int = 0,
    return_policy: bool = False,
):
    """Independent tabular Q-learners; returns (n_per_episode, final_greedy_n).

    Same observation, exploration and target as train_deep, one value per
    (observed n, action), so no function-approximation artifacts.
    return_policy=True appends {"Q": Q, "n_last": n}.
    """
    rng = np.random.default_rng(seed)
    N = p.N
    Q = np.zeros((N, N + 1, 2))
    n_prev = N // 2
    n_hist = np.zeros(episodes, dtype=float)
    agents = np.arange(N)
    for t in range(episodes):
        eps = eps_end + (eps_start - eps_end) * np.exp(-3.0 * t / episodes)
        q = Q[:, n_prev, :]
        greedy_a = np.where(q[:, 1] > q[:, 0], 1,
                            np.where(q[:, 1] < q[:, 0], 0, rng.integers(0, 2, size=N)))
        explore = rng.random(N) < eps
        actions = np.where(explore, rng.integers(0, 2, size=N), greedy_a)
        n = int(actions.sum())
        rewards = np.where(actions == 1,
                           -(p.gamma * p.L_off(n) + p.e_off + price),
                           -p.C_loc)
        Q[agents, n_prev, actions] += lr * (rewards - Q[agents, n_prev, actions])
        n_hist[t] = n
        n_prev = n
    greedy = int((Q[:, n_prev, 1] > Q[:, n_prev, 0]).sum())
    if return_policy:
        return n_hist, float(greedy), {"Q": Q.copy(), "n_last": int(n_prev)}
    return n_hist, float(greedy)


def _smooth(x: np.ndarray, k: int = 50) -> np.ndarray:
    if k <= 1:
        return x
    c = np.convolve(x, np.ones(k) / k, mode="valid")
    return c


def _train_seeds(trainer, p: Params, price: float, episodes: int,
                 seeds: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray]:
    """Stacked histories and final counts of trainer over seeds."""
    hists, finals = [], []
    for s in seeds:
        h, f = trainer(p, price, episodes=episodes, seed=s)
        hists.append(h)
        finals.append(f)
    return np.vstack(hists), np.asarray(finals, dtype=float)


def run(p: Params, outroot: str, deep: bool = True, episodes: int = 5000,
        stride: int = 20, crosscheck: bool = True,
        seeds: Tuple[int, ...] = (1, 2, 3, 4, 5)) -> Dict:
    """Train unpriced and priced learners, write the .dat files, return a summary.

    deep picks the DQN agents for the figure; crosscheck also runs the other
    learner and reports where it lands. Everything is averaged over seeds (one
    epsilon-greedy run is noisy near a shallow margin); the figure shows mean
    with a min-max band.
    """
    trainer = train_deep if deep else train_reference
    p_star = game.optimal_price(p)
    p_rob = game.robust_price(p)
    n_star = game.nash_equilibrium(p, 0.0)
    n_dag = game.social_optimum(p)

    base_hists, base_finals = _train_seeds(trainer, p, 0.0, episodes, seeds)
    priced_hists, priced_finals = _train_seeds(trainer, p, p_rob, episodes, seeds)

    datadir = os.path.join(outroot, PAPER_DIR, "figures", "data")
    os.makedirs(datadir, exist_ok=True)
    for hists, name in ((base_hists, "madrl_base.dat"),
                        (priced_hists, "madrl_priced.dat")):
        sm = np.vstack([_smooth(h, 50) for h in hists])
        mean, lo_b, hi_b = sm.mean(axis=0), sm.min(axis=0), sm.max(axis=0)
        idx = np.arange(sm.shape[1])
        sel = slice(0, sm.shape[1], stride)
        with open(os.path.join(datadir, name), "w") as f:
            f.write("episode n nlo nhi\n")
            np.savetxt(f, np.column_stack(
                [idx[sel], mean[sel], lo_b[sel], hi_b[sel]]), fmt="%.4g")

    algo = "deep DQN (PyTorch)" if deep else "policy-gradient reference (numpy)"
    lo, hi = game.implementing_price_interval(p)
    base_tail = base_hists[:, -200:].mean(axis=1)
    priced_tail = priced_hists[:, -200:].mean(axis=1)
    summary = {
        "algo": algo, "episodes": episodes, "seeds": len(seeds),
        "n_star": n_star, "n_dagger": n_dag,
        "p_star (Thm. 1, upper endpoint)": round(p_star, 4),
        "implementing interval": (round(lo, 4), round(hi, 4)),
        "p broadcast to the learners": round(p_rob, 4),
        "marl_baseline_final": round(float(base_finals.mean()), 2),
        "marl_baseline_final_sd": round(float(base_finals.std()), 2),
        "marl_priced_final": round(float(priced_finals.mean()), 2),
        "marl_priced_final_sd": round(float(priced_finals.std()), 2),
        "baseline_last200_mean": round(float(base_tail.mean()), 2),
        "baseline_last200_sd": round(float(base_tail.std()), 2),
        "priced_last200_mean": round(float(priced_tail.mean()), 2),
        "priced_last200_sd": round(float(priced_tail.std()), 2),
    }

    if crosscheck:
        other = train_reference if deep else train_deep
        _, xb = _train_seeds(other, p, 0.0, episodes, seeds)
        _, xp = _train_seeds(other, p, p_rob, episodes, seeds)
        summary["crosscheck_algo"] = (
            "policy-gradient (numpy)" if deep else "deep DQN (PyTorch)")
        summary["crosscheck_baseline_final"] = round(float(xb.mean()), 2)
        summary["crosscheck_priced_final"] = round(float(xp.mean()), 2)
        # knife-edge: at p* the marginal device is indifferent, learners hover
        ke_h, _ = _train_seeds(trainer, p, p_star, episodes, seeds)
        summary["priced_last200_mean_at_p_star"] = round(
            float(ke_h[:, -200:].mean()), 2)

    return summary


if __name__ == "__main__":  # pragma: no cover
    import argparse
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="MARL baseline for Causal Edge")
    ap.add_argument("--deep", action="store_true", default=True,
                    help="use the PyTorch DQN agents (default)")
    ap.add_argument("--numpy", dest="deep", action="store_false",
                    help="use the numpy policy-gradient learners instead")
    ap.add_argument("--episodes", type=int, default=5000)
    ap.add_argument("--no-crosscheck", dest="crosscheck", action="store_false")
    args = ap.parse_args()
    summary = run(Params(), here, deep=args.deep, episodes=args.episodes,
                  crosscheck=args.crosscheck)
    print("MARL summary")
    for k, v in summary.items():
        print(f"  {k:32s} {v}")
