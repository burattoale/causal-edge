"""Equilibrium, social optimum and pricing of the offloading game.

Brute force over the number of offloaders n (a symmetric pure NE is described by
n alone) plus best-response dynamics, to check the closed forms independently.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .model import Params


# welfare
def welfare(p: Params, n: int) -> float:
    """W(n) = sum_i U_i + U_S, summed from the primitive utilities.

    Closed form: -N C_loc - theta N L_loc + A_G n - mu_W n^2.
    """
    n = int(n)
    off = n * p.device_utility(offload=True, n=n)          # n offloaders
    loc = (p.N - n) * p.device_utility(offload=False, n=n)  # N-n local devices
    return off + loc + p.global_qoe(n)


def welfare_poly(p: Params, n: float) -> float:
    """W as a polynomial in real n: -N C_loc - theta N L_loc + A_G n - mu_W n^2."""
    return (-p.N * p.C_loc - p.theta * p.N * p.L_loc
            + p.A_G * n - (p.mu + p.theta_prime) * n * n)


def social_value(p: Params, n: int) -> float:
    """V(n) = W(n) - W(0) = A_G n - mu_W n^2; V may go negative at the selfish NE."""
    return welfare(p, n) - welfare(p, 0)


# equilibrium and social optimum
def is_equilibrium(p: Params, n: int, price: float = 0.0, tol: float = 1e-9) -> bool:
    """Pure NE test for n offloaders: phi_p(n) >= 0 (or n = 0) and phi_p(n+1) <= 0 (or n = N).

    phi_p(n) = phi(n) - price. tol absorbs rounding at exact ties, e.g. at the
    optimal price where phi_p(n_dagger) = 0.
    """
    if not (0 <= n <= p.N):
        return False
    phi_p = lambda k: p.phi(k) - price
    stay = (n == 0) or (phi_p(n) >= -tol)
    no_join = (n == p.N) or (phi_p(n + 1) <= tol)
    return stay and no_join


def nash_equilibrium(p: Params, price: float = 0.0) -> int:
    """Largest n passing is_equilibrium; equals min{N, floor((A-p)/mu)}."""
    candidates = [n for n in range(p.N + 1) if is_equilibrium(p, n, price)]
    if not candidates:  # pragma: no cover - should not happen for a potential game
        raise RuntimeError("no pure equilibrium found")
    return max(candidates)


def nash_equilibrium_closed_form(p: Params, price: float = 0.0) -> int:
    """min{N, floor((A - price)/mu)}."""
    if p.A - price < 0:
        return 0
    return int(min(p.N, np.floor((p.A - price) / p.mu)))


def social_optimum(p: Params) -> int:
    """Integer welfare maximiser n_dagger."""
    values = np.array([social_value(p, n) for n in range(p.N + 1)])
    # ties (n_dagger_c a half-integer) go to the larger n:
    # n_dagger = min{N, floor(n_dagger_c + 1/2)}
    return int(np.flatnonzero(values >= values.max() - 1e-12).max())


def social_optimum_continuous(p: Params) -> float:
    """Continuous vertex n_dagger_c = A_W / (2 mu_W).

    Raising theta raises A_G as well as nu, so the optimum can move either way.
    """
    return p.A_G / (2.0 * (p.mu + p.theta_prime))


def social_optimum_closed_form(p: Params) -> int:
    """round(A_G / (2 mu_W)) clipped to [0, N]."""
    n_c = p.A_G / (2.0 * (p.mu + p.theta_prime))
    return int(np.clip(np.floor(n_c + 0.5), 0, p.N))


def discrete_social_marginal(p: Params, n: int) -> float:
    """W(n) - W(n-1) = A_G - mu_W (2n-1) = phi(n) + X(n), X the externality from scm."""
    return p.A_G - (p.mu + p.theta_prime) * (2.0 * n - 1.0)


def over_offloads(p: Params) -> bool:
    """True iff n_dagger < n_star, i.e. W(n_star) - W(n_star - 1) < 0.

    W is strictly concave, so this is iff n_star > n_dagger_c + 1/2.
    """
    n_star = nash_equilibrium(p, 0.0)
    return n_star >= 1 and discrete_social_marginal(p, n_star) < 0.0


# optimal broadcast price
def optimal_price(p: Params) -> float:
    """p_dagger = A - mu n_dagger; with the integer optimum the induced NE is exactly n_dagger."""
    n_dag = social_optimum(p)
    return p.A - p.mu * n_dag


def optimal_price_closed_form(p: Params) -> float:
    """Continuous price A - mu n_dagger_c = (mu + 2 nu) n_dagger_c - theta L_loc."""
    return p.A - p.mu * social_optimum_continuous(p)


def implementing_price_interval(p: Params) -> tuple:
    """Prices (A - mu (n_dagger+1), A - mu n_dagger] that all induce n_dagger offloaders.

    In the interior n_dagger is the unique strict NE. At the upper end (p*) the
    marginal device is indifferent and uniqueness needs the Lemma 1 tie-break
    (indifferent offloads).
    """
    n_dag = social_optimum(p)
    upper = p.A - p.mu * n_dag
    lower = p.A - p.mu * (n_dag + 1)
    return (lower, upper)


def robust_price(p: Params) -> float:
    """Midpoint A - mu (n_dagger + 1/2) of the implementing interval.

    Strict preferences, so use this one with stochastic learners; at p* the
    marginal device is indifferent and a learner hovers around the optimum.
    """
    lower, upper = implementing_price_interval(p)
    return 0.5 * (lower + upper)


def marginal_externality(p: Params, n: float) -> float:
    """Marginal externality Psi(n) = (mu + 2 nu) n - theta L_loc (derivative form).

    The discrete counterpart is -X(n) = (mu + 2 nu) n - mu_W - theta L_loc, with X
    from scm; the integer-optimum price is built on the discrete form.
    """
    return (p.mu + 2.0 * p.theta_prime) * n - p.theta * p.L_loc


# efficiency
def efficiency(p: Params, price: float = 0.0) -> float:
    """V(n*(price)) / V(n_dagger), in (-inf, 1]; below 0 when the NE is worse than no offloading."""
    n_eq = nash_equilibrium(p, price)
    n_dag = social_optimum(p)
    v_opt = social_value(p, n_dag)
    if abs(v_opt) < 1e-12:  # pragma: no cover - degenerate
        return 1.0
    return social_value(p, n_eq) / v_opt


def efficiency_loss(p: Params, price: float = 0.0) -> float:
    """W(n_dagger) - W(n*(price)) >= 0 on integer allocations; zero at p*."""
    n_eq = nash_equilibrium(p, price)
    n_dag = social_optimum(p)
    return welfare(p, n_dag) - welfare(p, n_eq)


def efficiency_loss_exact(p: Params, price: float = 0.0) -> float:
    """W(n_dagger_c) - W(n*) on the polynomial welfare; matches efficiency_loss_identity."""
    n_eq = nash_equilibrium(p, price)
    n_c = social_optimum_continuous(p)
    return welfare_poly(p, n_c) - welfare_poly(p, n_eq)


def efficiency_loss_identity(p: Params, price: float = 0.0) -> float:
    """mu_W (n* - n_dagger_c)^2, the gap to the continuous vertex."""
    n_eq = nash_equilibrium(p, price)
    n_c = social_optimum_continuous(p)
    return (p.mu + p.theta_prime) * (n_eq - n_c) ** 2


# best-response dynamics
def best_response_dynamics(
    p: Params,
    price: float = 0.0,
    init: np.ndarray | None = None,
    max_iters: int = 1000,
    rng: np.random.Generator | None = None,
) -> Tuple[np.ndarray, List[int], bool]:
    """Sequential BR dynamics in random order; returns final d, n per round, converged flag.

    Agent-level check that the aggregate NE is reached by myopic agents.
    Default rng is seeded with 0.
    """
    rng = rng or np.random.default_rng(0)
    d = (rng.random(p.N) < 0.5).astype(int) if init is None else init.copy()
    trajectory = [int(d.sum())]
    for _ in range(max_iters):
        changed = False
        for i in rng.permutation(p.N):
            n_minus_i = int(d.sum() - d[i])
            # offload iff phi_p(n_minus_i + 1) >= 0 (Lemma 1)
            best = 1 if (p.phi(n_minus_i + 1) - price) >= 0.0 else 0
            if best != d[i]:
                d[i] = best
                changed = True
        trajectory.append(int(d.sum()))
        if not changed:
            return d, trajectory, True
    return d, trajectory, False


def summarize(p: Params) -> dict:
    n_star = nash_equilibrium(p, 0.0)
    n_dag = social_optimum(p)
    p_star = optimal_price(p)
    return {
        "A": p.A,
        "mu": p.mu,
        "theta_prime": p.theta_prime,
        "n_star": n_star,
        "n_dagger": n_dag,
        "over_offload": n_star - n_dag,
        "p_star": p_star,
        "efficiency_baseline": efficiency(p, 0.0),
        "efficiency_priced": efficiency(p, p_star),
        "loss_baseline": efficiency_loss(p, 0.0),
        "loss_identity": efficiency_loss_identity(p, 0.0),
    }
