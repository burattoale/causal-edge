"""Heterogeneous populations and a mis-specified broadcast price.

The server computes the homogeneous price from noisy mean parameters and broadcasts
it to a heterogeneous population. Statistic: recovery ratio
R = (V(priced) - V(baseline)) / (V(optimum) - V(baseline)); R < 0 means harmful.
Everything is by explicit search over allocations, no closed form assumed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Params


@dataclass(frozen=True)
class HeteroPopulation:
    """Per-device primitives.

    Device i offloads at price p iff A[i] - mu[i] n >= p, n = number of offloaders.
    Social counterparts: A_G = A + theta L_loc, kappa = mu + theta c_off, so the gain
    of an offloading set is sum_i (A_G[i] - kappa[i] n).
    """

    A: np.ndarray
    mu: np.ndarray
    A_G: np.ndarray
    kappa: np.ndarray
    L_loc: np.ndarray

    @property
    def N(self) -> int:
        return int(self.A.size)


def draw_population(
    base: Params,
    sigma: float,
    rng: np.random.Generator,
    sigma_r: float = 0.0,
) -> HeteroPopulation:
    """Population around base with coefficient of variation sigma.

    sigma applies independently to w, d, gamma, f_loc and kappa through lognormal
    multipliers (positive, mean preserved, so sigma = 0 is the homogeneous instance).
    sigma_r disperses the uplink rate r separately: it is a channel property, and
    keeping it out of the joint draw leaves the random stream of every sigma_r = 0
    call unchanged. r enters A (transmit energy p_tx d / r) and mu (delay d / r).
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if sigma_r < 0:
        raise ValueError("sigma_r must be non-negative")
    n = base.N
    if sigma == 0.0:
        mult = np.ones((5, n))
    else:
        s = np.sqrt(np.log1p(sigma**2))
        mult = rng.lognormal(mean=-0.5 * s**2, sigma=s, size=(5, n))

    w = base.w * mult[0]
    gamma = base.gamma * mult[1]
    f_loc = base.f_loc * mult[2]
    kappa = base.kappa * mult[3]
    d = base.d * mult[4]

    if sigma_r == 0.0:
        r = np.full(n, base.r)
    else:
        s_r = np.sqrt(np.log1p(sigma_r**2))
        r = base.r * rng.lognormal(mean=-0.5 * s_r**2, sigma=s_r, size=n)

    # as model.Params but vectorised; radio and server both contended, so all of c_off is marginal
    L_tx = d / r
    e_off = base.p_tx * L_tx
    L_loc = w / f_loc
    c_off = L_tx + w / base.F_S
    A = gamma * L_loc + (kappa * w - e_off)
    mu = gamma * c_off
    A_G = A + base.theta * L_loc
    kap = mu + base.theta * c_off
    return HeteroPopulation(A=A, mu=mu, A_G=A_G, kappa=kap, L_loc=L_loc)


def _welfare_of_set(pop: HeteroPopulation, order: np.ndarray, n: int) -> float:
    if n == 0:
        return 0.0
    idx = order[:n]
    return float(np.sum(pop.A_G[idx] - pop.kappa[idx] * n))


def social_optimum(pop: HeteroPopulation) -> tuple[int, float]:
    """Exact welfare-maximising allocation (n, V).

    For fixed n the best set is the n largest A_G - kappa n (social margin, not the
    private one the equilibrium sorts by), so scanning n is exact.
    """
    best_n, best_v = 0, 0.0
    for n in range(pop.N + 1):
        order = np.argsort(-(pop.A_G - pop.kappa * n))
        v = _welfare_of_set(pop, order, n)
        if v > best_v:
            best_n, best_v = n, v
    return best_n, best_v


def equilibrium(pop: HeteroPopulation,
                price: float | np.ndarray = 0.0,
                tol: float = 1e-9) -> tuple[int, float]:
    """Largest pure equilibrium (n, V) under a scalar or per-device price.

    S, |S| = n, is an equilibrium iff A_i - mu_i n - p_i >= 0 on S and
    A_j - mu_j (n+1) - p_j < 0 off S (ties go to offloading). With E = devices that
    sustain offloading at load n and F = devices that join at n+1 (F within E), an
    equilibrium with n offloaders exists iff |F| <= n <= |E|; scan n downward.
    Ties in size: F plus the E minus F devices with the largest margin at load n.
    Testing only the n largest margins misses some equilibria (about 5% of draws).
    """
    S = equilibrium_set(pop, price, tol)
    return S.size, set_welfare(pop, S)


def equilibrium_set(pop: HeteroPopulation,
                    price: float | np.ndarray = 0.0,
                    tol: float = 1e-9) -> np.ndarray:
    """Offloading set of the largest pure equilibrium."""
    p_vec = np.broadcast_to(np.asarray(price, dtype=float), (pop.N,))
    for n in range(pop.N, -1, -1):
        margin = pop.A - pop.mu * n - p_vec
        join = pop.A - pop.mu * (n + 1) - p_vec
        E = np.flatnonzero(margin >= -tol) if n > 0 else np.arange(pop.N)
        F = np.flatnonzero(join >= tol) if n < pop.N else np.empty(0, int)
        if not (F.size <= n <= E.size):
            continue
        rest = np.setdiff1d(E, F)
        rest = rest[np.argsort(-margin[rest], kind="stable")]
        return np.concatenate([F, rest[: n - F.size]]).astype(int)
    return np.empty(0, int)


def set_welfare(pop: HeteroPopulation, S: np.ndarray) -> float:
    n = int(np.size(S))
    return float(np.sum(pop.A_G[S] - pop.kappa[S] * n)) if n else 0.0


def mean_field_price(pop: HeteroPopulation, noise: float, rng: np.random.Generator) -> float:
    """Price the server would broadcast from noisy mean aggregates.

    Applies the homogeneous design rule: n_dagger = round(A_G / (2 kappa)),
    price = A - mu n_dagger. noise is the relative sd of the estimate. Only A and mu
    are perturbed: both carry the private weight gamma, while theta L_loc and c_off
    come from the operator weight and datasheet hardware, and perturbing them too
    would double-count the error.
    """
    A_hat = float(np.mean(pop.A))
    mu_hat = float(np.mean(pop.mu))
    theta_Lloc = float(np.mean(pop.A_G - pop.A))     # theta * mean L_loc
    theta_c = float(np.mean(pop.kappa - pop.mu))     # theta * mean c_off
    if noise > 0.0:
        A_hat *= float(rng.normal(1.0, noise))
        mu_hat *= float(rng.normal(1.0, noise))
        A_hat = max(A_hat, 1e-9)
        mu_hat = max(mu_hat, 1e-9)
    AG_hat = A_hat + theta_Lloc
    kap_hat = mu_hat + theta_c
    # round: the continuous vertex can sit outside the implementing interval and
    # lose one device at the margin (integrality gap)
    n_dag = float(np.clip(np.floor(AG_hat / (2.0 * kap_hat) + 0.5), 0, pop.N))
    return A_hat - mu_hat * n_dag


def recovery_ratio(
    base: Params,
    sigma: float,
    noise: float,
    rng: np.random.Generator,
) -> float:
    pop = draw_population(base, sigma, rng)
    _, v_opt = social_optimum(pop)
    _, v_base = equilibrium(pop, 0.0)
    price = mean_field_price(pop, noise, rng)
    _, v_priced = equilibrium(pop, price)
    denom = v_opt - v_base
    if abs(denom) < 1e-12:  # pragma: no cover - degenerate draw
        return 1.0
    return (v_priced - v_base) / denom


def sweep(
    base: Params,
    values: np.ndarray,
    axis: str,
    draws: int = 400,
    seed: int = 0,
    fixed: float = 0.0,
) -> dict:
    """Mean, median, 10th/90th percentile of R and the fraction with R < 0.

    axis is "sigma" (heterogeneity, estimation noise = fixed) or "noise" (estimation
    error, dispersion = fixed). R is strongly left-skewed (rounding can displace a
    device at the margin), so figures use the median and the 10-90 band.
    """
    if axis not in ("sigma", "noise"):
        raise ValueError("axis must be 'sigma' or 'noise'")
    rng = np.random.default_rng(seed)
    mean, med, lo, hi, harm = [], [], [], [], []
    for v in values:
        sigma = float(v) if axis == "sigma" else fixed
        noise = float(v) if axis == "noise" else fixed
        r = np.array([recovery_ratio(base, sigma, noise, rng) for _ in range(draws)])
        mean.append(float(r.mean()))
        med.append(float(np.median(r)))
        lo.append(float(np.percentile(r, 10)))
        hi.append(float(np.percentile(r, 90)))
        harm.append(float(np.mean(r < 0.0)))
    return {
        "x": np.asarray(values, dtype=float),
        "mean": np.array(mean),
        "median": np.array(med),
        "lo": np.array(lo),
        "hi": np.array(hi),
        "harmful": np.array(harm),
    }
