"""Imperfect broadcast and per-device links (price erasure, repeated tariff, link dispersion).

Scored with the recovery ratio R of robustness.recovery_ratio.

Erasure: each device hears the price w.p. q, otherwise it best-responds as if p = 0.
With N_u unreached devices the load is n_star if N_u >= n_star, n_dagger if
N_u <= n_dagger, N_u in between; thresholds q = 1 - n_star/N and 1 - n_dagger/N
(0.75 and 0.85 nominal).

Repeated tariff: devices keep the last tariff received. Losses are LoRaWAN Class B/C
multicast with the LoRaSim model (Bor et al., MSWiM 2016), shadowing persistent per
device, vs iid losses of equal reception.

Link dispersion: uplink rate r drawn per device; enters A_i (transmit energy) and
mu_i (per-offloader delay d / r).
"""
from __future__ import annotations

import numpy as np

from .model import Params
from . import robustness as rob


def received_prices(price: float, N: int, q: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Price each device faces: `price` w.p. q, else 0."""
    if not 0.0 <= q <= 1.0:
        raise ValueError("q must lie in [0, 1]")
    heard = rng.random(N) < q
    return np.where(heard, price, 0.0)


def recovery_ratio(
    base: Params,
    sigma: float,
    noise: float,
    q: float,
    rng: np.random.Generator,
    sigma_r: float = 0.0,
) -> float:
    """Recovery R for one draw; as robustness.recovery_ratio plus uplink dispersion and erasure q.

    Denominator is still the exact heterogeneous optimum.
    """
    pop = rob.draw_population(base, sigma, rng, sigma_r=sigma_r)
    _, v_opt = rob.social_optimum(pop)
    _, v_base = rob.equilibrium(pop, 0.0)
    price = rob.mean_field_price(pop, noise, rng)
    _, v_priced = rob.equilibrium(pop, received_prices(price, pop.N, q, rng))
    denom = v_opt - v_base
    if abs(denom) < 1e-12:  # pragma: no cover - degenerate draw
        return 1.0
    return (v_priced - v_base) / denom


def _summarise(r: np.ndarray) -> dict:
    return {
        "mean": float(r.mean()),
        "median": float(np.median(r)),
        "lo": float(np.percentile(r, 10)),
        "hi": float(np.percentile(r, 90)),
        "harmful": float(np.mean(r < 0.0)),
    }


def sweep_erasure(
    base: Params,
    qs: np.ndarray,
    draws: int = 400,
    seed: int = 0,
    sigma: float = 0.0,
    noise: float = 0.0,
    sigma_r: float = 0.0,
) -> dict:
    """Summary statistics of R over reception probabilities qs (sigma, noise held fixed)."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("mean", "median", "lo", "hi", "harmful")}
    for q in qs:
        r = np.array([recovery_ratio(base, sigma, noise, float(q), rng,
                                     sigma_r=sigma_r)
                      for _ in range(draws)])
        for k, v in _summarise(r).items():
            cols[k].append(v)
    out = {"x": np.asarray(qs, dtype=float)}
    out.update({k: np.array(v) for k, v in cols.items()})
    return out


def sweep_link_dispersion(
    base: Params,
    sigmas_r: np.ndarray,
    draws: int = 400,
    seed: int = 0,
    sigma: float = 0.0,
    noise: float = 0.0,
    q: float = 1.0,
) -> dict:
    """Summary statistics of R over uplink dispersion sigmas_r, perfect reception."""
    rng = np.random.default_rng(seed)
    cols = {k: [] for k in ("mean", "median", "lo", "hi", "harmful")}
    for s_r in sigmas_r:
        r = np.array([recovery_ratio(base, sigma, noise, q, rng,
                                     sigma_r=float(s_r))
                      for _ in range(draws)])
        for k, v in _summarise(r).items():
            cols[k].append(v)
    out = {"x": np.asarray(sigmas_r, dtype=float)}
    out.update({k: np.array(v) for k, v in cols.items()})
    return out


def coverage_thresholds(base: Params) -> tuple[float, float]:
    """(q_onset, q_full) = (1 - n_star/N, 1 - n_dagger/N).

    Non-receivers settle at min(N(1-q), n_star). Below q_onset they alone reach the
    selfish equilibrium (no recovery); above q_full they cannot exceed n_dagger
    (full recovery).
    """
    from . import game
    n_star = game.nash_equilibrium(base, 0.0)
    n_dag = game.social_optimum(base)
    return 1.0 - n_star / base.N, 1.0 - n_dag / base.N


# LoRaSim (Bor et al., MSWiM 2016): path loss 127.41 dB at 40 m, exponent 2.08,
# shadowing 3.57 dB (fixed per device), Rayleigh fading per transmission,
# gateway 14 dBm; sensitivities at 125 kHz in dBm per SF
LORA_PL_D0 = 127.41
LORA_D0 = 40.0
LORA_EXP = 2.08
LORA_SHADOW_DB = 3.57
LORA_PTX_DBM = 14.0
LORA_SENS_DBM = {7: -126.5, 8: -127.25, 9: -131.25, 10: -132.75,
                 11: -134.5, 12: -133.25}


def full_recovery_probability(N: int, n_dagger: int, q: float) -> float:
    """P(N_u <= n_dagger) for iid reception q, i.e. the probability of full recovery."""
    from math import comb
    return float(sum(comb(N, k) * (1.0 - q) ** k * q ** (N - k)
                     for k in range(min(n_dagger, N) + 1)))


def repetitions_needed(N: int, n_dagger: int, loss: float,
                       target: float = 0.95, kmax: int = 100) -> int:
    """Fewest repetitions with full recovery w.p. >= target; a device holds the tariff w.p. 1 - loss**k."""
    for k in range(1, kmax + 1):
        if full_recovery_probability(N, n_dagger, 1.0 - loss ** k) >= target:
            return k
    return -1


def lora_reception(rng: np.random.Generator, N: int, radius: float, sf: int,
                   K: int) -> np.ndarray:
    """Boolean reception matrix (K repetitions x N devices), devices uniform in a disk of `radius` m."""
    d = np.maximum(radius * np.sqrt(rng.random(N)), 1.0)
    loss_db = (LORA_PL_D0 + 10.0 * LORA_EXP * np.log10(d / LORA_D0)
               + rng.normal(0.0, LORA_SHADOW_DB, N))
    fading_db = 10.0 * np.log10(rng.exponential(1.0, (K, N)))
    return LORA_PTX_DBM - loss_db + fading_db >= LORA_SENS_DBM[sf]


def _recovery_after_repetitions(pop, received: np.ndarray, price: float,
                                v_opt: float, v_base: float) -> np.ndarray:
    holds = np.cumsum(received, axis=0) > 0
    out = np.empty(received.shape[0])
    for k in range(received.shape[0]):
        _, v = rob.equilibrium(pop, np.where(holds[k], price, 0.0))
        out[k] = (v - v_base) / (v_opt - v_base)
    return out


def sweep_repetitions(base: Params, scenarios, K: int = 10, draws: int = 400,
                      seed: int = 31) -> dict:
    """Mean recovery after 1..K repetitions of p_dagger; scenarios are (radius_m, sf).

    Devices start with no tariff. iid losses use the LoRa mean first-packet reception.
    """
    from . import game
    pop = rob.draw_population(base, 0.0, np.random.default_rng(0))
    _, v_opt = rob.social_optimum(pop)
    _, v_base = rob.equilibrium(pop, 0.0)
    price = game.optimal_price(base)
    out = {"k": np.arange(1, K + 1)}
    for radius, sf in scenarios:
        rng = np.random.default_rng(seed)
        rx = [lora_reception(rng, base.N, radius, sf, K) for _ in range(draws)]
        q1 = float(np.mean([r[0].mean() for r in rx]))
        lora = np.mean([_recovery_after_repetitions(pop, r, price, v_opt, v_base)
                        for r in rx], axis=0)
        rng = np.random.default_rng(seed + 1)
        iid = np.mean([_recovery_after_repetitions(
            pop, rng.random((K, base.N)) < q1, price, v_opt, v_base)
            for _ in range(draws)], axis=0)
        tag = f"r{int(radius)}sf{sf}"
        out[f"{tag}_lora"], out[f"{tag}_iid"], out[f"{tag}_q1"] = lora, iid, q1
    return out
