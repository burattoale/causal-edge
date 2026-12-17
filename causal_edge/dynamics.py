"""Multi-slot offloading with a backlogged server.

The server is a discrete-time queue whose backlog carries across slots; arrivals
are stochastic and devices are myopic best-responders observing last slot's load.
The server broadcasts the one-shot price p_dagger unchanged.

One slot = L_loc, the time to run one task locally, so the server serves at most
F_S / f_loc tasks per slot (10 nominal); at zero backlog this gives L_off = w n / F_S.
Served tasks share uplink and server equally; the rest is queued FIFO.
Welfare gain = device-cost reduction - theta * increase of the summed age of the
N streams, both against an all-local run on the same arrivals. R uses the best
constant admission cap (simulated for every cap) as the attainable optimum.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict

import numpy as np

from .model import Params
from . import game


def derived_capacity(p: Params) -> int:
    """Server throughput in tasks per slot, F_S / f_loc.

    T_slot = w / f_loc = L_loc, so all-local finishes one task per device per
    slot and the age comparison is not biased by discretisation. In L_loc seconds
    the server runs F_S L_loc / w = F_S / f_loc tasks; at zero backlog n
    offloaders each wait n / capacity * T_slot = w n / F_S.
    """
    return max(1, int(round(p.F_S / p.f_loc)))


# nominal value, for callers without a Params instance
DEFAULT_CAPACITY = 10


@dataclass(frozen=True)
class SlotStats:
    """Per-run aggregates; raw values, the welfare gain is formed in evaluate()."""

    layer1: float           # mean per-slot sum of realised device costs (negated)
    mean_offloaders: float  # mean number of devices offloading per slot
    mean_backlog: float     # mean tasks left queued at slot end
    mean_aoi: float         # mean realised age of information (slots)
    mean_delay: float       # mean realised offload latency (seconds)


def _slot_seconds(p: Params, capacity: int) -> float:
    """Slot length in seconds, c * w / F_S."""
    return capacity * p.w / p.F_S


def simulate(
    p: Params,
    price: float = 0.0,
    lam: float = 0.6,
    slots: int = 4000,
    capacity: int | None = None,
    burn_in: int = 200,
    admission_cap: int | None = None,
    revise: float = 0.3,
    gate: int | None = None,
    seed: int = 0,
) -> SlotStats:
    """Simulate the dynamic offloading game for `slots` slots.

    Each slot device i gets a task w.p. lam. Intents are revised asynchronously
    (each device w.p. `revise` per slot): with simultaneous best responses
    homogeneous devices oscillate all-in/all-out, an artefact of synchronous
    updating, and revise < 1 mirrors the sequential updating of the static
    analysis. A revising device compares C_loc with the offload cost expected
    from last slot's load plus the backlog, counting itself in (phi(n_{-i} + 1)).

    admission_cap admits only k requests per slot and sends the rest back to local
    execution; it is not part of the mechanism, only the policy family used for
    the benchmark. gate broadcasts the price only when the observed load exceeds
    `gate` offloaders (else 0): the static price is calibrated for all N devices
    holding a task, and charging under light traffic pushes the system below the
    optimum. See recovery() for gated and ungated side by side.
    """
    capacity = derived_capacity(p) if capacity is None else capacity
    rng = np.random.default_rng(seed)
    T_slot = _slot_seconds(p, capacity)
    N = p.N

    q_dev: list[int] = []      # FIFO of device indices with a task at the server
    q_since: list[int] = []    # slot at which each queued task was enqueued
    age = np.zeros(N)
    intent = np.zeros(N, dtype=bool)

    tot_c = tot_n = tot_q = tot_aoi = tot_delay = 0.0
    n_delivered = 0
    n_prev = 0.0

    for t in range(slots):
        has_task = rng.random(N) < lam

        p_now = price
        if gate is not None and (n_prev + len(q_dev)) <= gate:
            p_now = 0.0

        revising = rng.random(N) < revise
        if revising.any():
            # expected load: last slot's offloaders + backlog, +1 if not offloading
            expected = n_prev + len(q_dev) + (~intent).astype(float)
            L_off_exp = p.c_off * np.maximum(expected, 1.0)
            gain = p.C_loc - (p.gamma * L_off_exp + p.e_off + p_now)
            intent = np.where(revising, gain >= 0.0, intent)

        wants = has_task & intent
        idx = np.flatnonzero(wants)
        if admission_cap is not None and idx.size > admission_cap:
            rng.shuffle(idx)
            rejected = idx[admission_cap:]
            idx = idx[:admission_cap]
        else:
            rejected = np.empty(0, dtype=int)
        n_off = int(idx.size)

        q_dev.extend(idx.tolist())
        q_since.extend([t] * n_off)
        served = min(len(q_dev), capacity)
        done_dev = q_dev[:served]
        done_since = q_since[:served]
        del q_dev[:served], q_since[:served]
        service_time = (served / capacity) * T_slot if served else 0.0

        # offloaded and served: transmit + queueing slots + shared service
        n_loc = int(has_task.sum()) - n_off
        cost = n_loc * p.C_loc
        if served:
            waited = t - np.asarray(done_since, dtype=float)
            # batch shares the uplink too: tx completes after served * L_tx
            # (zero backlog: L_off(n) = n * c_off)
            latency = served * p.L_tx + service_time + waited * T_slot
            cost += float(np.sum(p.gamma * latency)) + served * p.e_off
            if t >= burn_in:
                tot_delay += float(latency.sum())
                n_delivered += served

        age += 1.0
        fresh = np.zeros(N, dtype=bool)
        if done_dev:
            fresh[np.asarray(done_dev, dtype=int)] = True
        fresh[has_task & ~intent] = True       # chose local, done within slot
        if rejected.size:
            fresh[rejected] = True             # bounced back to local
        age[fresh] = 0.0

        if t >= burn_in:
            tot_c += cost
            tot_n += n_off
            tot_q += len(q_dev)
            tot_aoi += float(age.mean())
        n_prev = float(n_off)

    m = max(slots - burn_in, 1)
    return SlotStats(
        layer1=-tot_c / m,
        mean_offloaders=tot_n / m,
        mean_backlog=tot_q / m,
        mean_aoi=tot_aoi / m,
        mean_delay=(tot_delay / n_delivered) if n_delivered else 0.0,
    )


def evaluate(
    p: Params,
    price: float = 0.0,
    lam: float = 0.6,
    slots: int = 4000,
    capacity: int | None = None,
    admission_cap: int | None = None,
    gate: int | None = None,
    seed: int = 0,
) -> tuple[float, SlotStats]:
    """Welfare gain over all-local execution, plus the run's statistics.

    The all-local reference uses a prohibitive price and the same seed (paired
    comparison, identical arrivals). Excess age is valued at theta, slots -> s.
    """
    capacity = derived_capacity(p) if capacity is None else capacity
    run = simulate(p, price, lam, slots, capacity,
                   admission_cap=admission_cap, gate=gate, seed=seed)
    ref = _reference(p, lam, slots, capacity, seed)
    T_slot = _slot_seconds(p, capacity)
    # age term is the sum over N streams; mean_aoi is a per-device average, hence N
    v = ((run.layer1 - ref.layer1)
         - p.theta * T_slot * p.N * (run.mean_aoi - ref.mean_aoi))
    return v, run


@lru_cache(maxsize=512)
def _reference(p: Params, lam: float, slots: int, capacity: int,
               seed: int) -> SlotStats:
    """All-local reference run; depends only on the arrivals, so cached across caps (Params is frozen, hence hashable)."""
    return simulate(p, price=1e9, lam=lam, slots=slots, capacity=capacity,
                    admission_cap=0, seed=seed)


def best_constant_cap(
    p: Params,
    lam: float,
    slots: int = 4000,
    capacity: int | None = None,
    seed: int = 0,
) -> tuple[int, float]:
    """Best welfare over constant admission caps k = 0..N, as (k, V); the denominator of R."""
    capacity = derived_capacity(p) if capacity is None else capacity
    best_k, best_v = 0, -np.inf
    for k in range(p.N + 1):
        v, _ = evaluate(p, price=0.0, lam=lam, slots=slots, capacity=capacity,
                        admission_cap=k, seed=seed)
        if v > best_v:
            best_k, best_v = k, v
    return best_k, best_v


def recovery(
    p: Params,
    lam: float,
    slots: int = 4000,
    capacity: int | None = None,
    seed: int = 0,
) -> Dict:
    """Welfare recovery of the static price p* in the dynamic system."""
    capacity = derived_capacity(p) if capacity is None else capacity
    price = game.optimal_price(p)
    n_dag = game.social_optimum(p)
    v_un, unpriced = evaluate(p, 0.0, lam, slots, capacity, seed=seed)
    v_pr, priced = evaluate(p, price, lam, slots, capacity, seed=seed)
    v_gt, gated = evaluate(p, price, lam, slots, capacity, gate=n_dag, seed=seed)
    k_best, v_best = best_constant_cap(p, lam, slots, capacity, seed=seed)

    # benchmark can only be beaten by simulation noise; clamp so R <= 1
    v_best = max(v_best, v_pr, v_gt)
    denom = v_best - v_un
    # R is nan when the gap is below a tenth of the benchmark's magnitude: at low
    # load the unpriced system is near-optimal and the ratio is noise
    scale = max(abs(v_best), abs(v_un), 1e-12)
    small = denom < 0.1 * scale
    r = np.nan if small else (v_pr - v_un) / denom
    r_gated = np.nan if small else (v_gt - v_un) / denom
    return {
        "lambda": lam,
        "price": price,
        "V_unpriced": v_un,
        "V_priced": v_pr,
        "V_gated": v_gt,
        "V_benchmark": v_best,
        "best_cap": k_best,
        "R": r,
        "R_gated": r_gated,
        "n_gated": gated.mean_offloaders,
        "n_unpriced": unpriced.mean_offloaders,
        "n_priced": priced.mean_offloaders,
        "backlog_unpriced": unpriced.mean_backlog,
        "backlog_priced": priced.mean_backlog,
        "aoi_unpriced": unpriced.mean_aoi,
        "aoi_priced": priced.mean_aoi,
    }


def sweep_arrival_rate(
    p: Params,
    lams: np.ndarray,
    slots: int = 4000,
    capacity: int | None = None,
    seeds: tuple = (0, 1, 2, 3, 4),
    progress: bool = False,
) -> dict:
    """Sweep the arrival rate, averaging over seeds."""
    capacity = derived_capacity(p) if capacity is None else capacity
    keys = ("R", "R_gated", "n_priced", "n_gated", "n_unpriced",
            "backlog_priced", "backlog_unpriced", "aoi_priced", "aoi_unpriced",
            "V_unpriced", "V_priced", "V_gated", "V_benchmark")
    out = {k: [] for k in keys}
    out["R_lo"], out["R_hi"], out["best_cap"] = [], [], []
    for j, lam in enumerate(lams):
        if progress:
            print(f"    lambda {j + 1}/{len(lams)} = {float(lam):.2f}", flush=True)
        runs = [recovery(p, float(lam), slots, capacity, seed=s) for s in seeds]
        for k in keys:
            out[k].append(float(np.nanmean([r[k] for r in runs])))
        rs = np.array([r["R"] for r in runs])
        out["R_lo"].append(float(np.nanmin(rs)))
        out["R_hi"].append(float(np.nanmax(rs)))
        out["best_cap"].append(float(np.mean([r["best_cap"] for r in runs])))
    res = {"x": np.asarray(lams, dtype=float)}
    res.update({k: np.array(v) for k, v in out.items()})
    return res
