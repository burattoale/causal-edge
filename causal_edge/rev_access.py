"""Random-access uplink: how the price plateau and the dynamics change.

Replaces the round-robin uplink part n T_p of L_off(n) by a contention model
(equal, slotted ALOHA with persistence 1/n, ALOHA with fixed q); the server part
n w/F_S is unchanged. Device and operator see the same expected delay L(n), and
e_off = p_tx T_p is the airtime of one transmission (retransmissions not charged).

Welfare: V(n) = n phi(n) + theta n (L_loc - L(n)) = n [A_W - (gamma+theta) L(n)],
phi(n) = A - gamma L(n). Externality of the n-th offloader:
X(n) = -gamma (n-1)[L(n)-L(n-1)] - theta [n L(n) - (n-1) L(n-1)] + theta L_loc,
and V(n) - V(n-1) = phi(n) + X(n) (checked in the tests).

Run: python -m causal_edge.rev_access (about 2 minutes).
"""
from __future__ import annotations

import dataclasses
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .model import Params

TOL = 1e-9


@dataclass(frozen=True)
class Access:
    # Tp_scale rescales the payload d
    kind: str                  # 'equal' | 'aloha_opt' | 'aloha_q'
    q: Optional[float] = None
    Tp_scale: float = 1.0

    def __post_init__(self):
        if self.kind not in ("equal", "aloha_opt", "aloha_q"):
            raise ValueError(self.kind)
        if self.kind == "aloha_q" and not (self.q and 0 < self.q < 1):
            raise ValueError("aloha_q needs 0<q<1")

    @property
    def label(self) -> str:
        if self.kind == "aloha_q":
            return f"aloha_q{self.q:g}"
        return self.kind


def params_for(access: Access, base: Optional[Params] = None) -> Params:
    """Nominal parameters with the payload scaled (changes T_p and A)."""
    base = base or Params()
    if access.Tp_scale == 1.0:
        return base
    return dataclasses.replace(base, d=base.d * access.Tp_scale)


def success_prob_opt(n: int) -> float:
    """Per-slot success probability (1-1/n)^(n-1) at persistence 1/n."""
    return 1.0 if n <= 1 else (1.0 - 1.0 / n) ** (n - 1)


def uplink_delay(access: Access, n: int, Tp: float) -> float:
    # aloha_opt: n payloads need n successes, n T_p / s(n) slots in expectation
    # aloha_q: tagged packet succeeds w.p. q (1-q)^(n-1), so T_p / that; note it is
    # T_p/q > T_p already for n = 1
    if n <= 0:
        return 0.0
    if access.kind == "equal":
        return n * Tp
    if access.kind == "aloha_opt":
        return n * Tp / success_prob_opt(n)
    return Tp / (access.q * (1.0 - access.q) ** (n - 1))


def loff(p: Params, access: Access, n: int) -> float:
    if access.kind == "equal":
        return p.L_off(n)
    return uplink_delay(access, n, p.L_tx) + n * p.w / p.F_S


def latency_table(p: Params, access: Access) -> np.ndarray:
    return np.array([0.0] + [loff(p, access, k) for k in range(1, p.N + 1)])


# static analysis
def phi_table(p: Params, L: np.ndarray) -> np.ndarray:
    # phi[0] is unused
    return p.A - p.gamma * L


def welfare_table(p: Params, L: np.ndarray) -> np.ndarray:
    n = np.arange(len(L))
    return n * (p.A_G - (p.gamma + p.theta) * L)


def welfare_direct(p: Params, L: np.ndarray, n: int) -> float:
    """V(n) from primitives (device utilities + operator), for testing."""
    off = n * (-(p.gamma * L[n] + p.e_off)) if n else 0.0
    loc = (p.N - n) * (-p.C_loc)
    op = -p.theta * (n * L[n] + (p.N - n) * p.L_loc)
    base = -p.N * p.C_loc - p.theta * p.N * p.L_loc
    return off + loc + op - base


def equilibrium(p: Params, L: np.ndarray, price: float = 0.0) -> int:
    """Largest n with A - gamma L(n) - price >= 0 (0 if none)."""
    ok = [k for k in range(1, p.N + 1) if p.A - p.gamma * L[k] - price >= -TOL]
    return max(ok) if ok else 0


def social_optimum(p: Params, L: np.ndarray) -> int:
    """argmax of V (ties to the larger n)."""
    V = welfare_table(p, L)
    return int(np.flatnonzero(V >= V.max() - 1e-12).max())


def implementing_interval(p: Params, L: np.ndarray, n: int) -> Tuple[float, float]:
    """(A - gamma L(n+1), A - gamma L(n)]; lower is -inf if n = N."""
    upper = p.A - p.gamma * L[n] if n >= 1 else np.inf
    lower = p.A - p.gamma * L[n + 1] if n < p.N else -np.inf
    return float(lower), float(upper)


def externality(p: Params, L: np.ndarray, n: int) -> float:
    peers = -p.gamma * (n - 1) * (L[n] - L[n - 1])
    oper = -p.theta * (n * L[n] - (n - 1) * L[n - 1]) + p.theta * p.L_loc
    return peers + oper


def analyze(access: Access, base: Optional[Params] = None) -> Dict:
    p = params_for(access, base)
    L = latency_table(p, access)
    V = welfare_table(p, L)
    n_star = equilibrium(p, L, 0.0)
    n_dag = social_optimum(p, L)
    lo, hi = implementing_interval(p, L, n_dag)
    width = hi - lo
    mid = 0.5 * (lo + hi)
    eta = V[n_star] / V[n_dag] if abs(V[n_dag]) > 1e-12 else 1.0
    # price in the interval must also give equilibrium n_dag
    ok_hi = equilibrium(p, L, hi) == n_dag
    ok_mid = equilibrium(p, L, mid) == n_dag
    ok_lo = equilibrium(p, L, lo + 1e-7) == n_dag
    lstep = float(L[n_dag + 1] - L[n_dag]) if n_dag < p.N else float("nan")
    return {
        "label": access.label, "kind": access.kind, "q": access.q,
        "Tp": p.L_tx, "Tp_scale": access.Tp_scale, "A": p.A, "A_W": p.A_G,
        "n_star": n_star, "n_dag": n_dag,
        "lo": lo, "hi": hi, "mid": mid, "width": width,
        "radius": 0.5 * width, "width_over_mid": width / mid if mid else float("nan"),
        "eta0": float(eta), "V_opt": float(V[n_dag]), "V_star": float(V[n_star]),
        "L_n_dag": float(L[n_dag]), "marginal_latency_at_n_dag": lstep,
        "implements_hi": ok_hi, "implements_mid": ok_mid, "implements_lo_open": ok_lo,
        "over_offload": bool(n_star > n_dag),
        "X_at_n_dag": externality(p, L, n_dag) if n_dag >= 1 else float("nan"),
    }


def calibrate(kind: str, q: Optional[float] = None, target=(5, 3),
              grid: Optional[np.ndarray] = None) -> Optional[float]:
    """Payload scale at which (n*, n_dag) = target (median of the matches)."""
    grid = np.arange(0.05, 3.0, 0.0025) if grid is None else grid
    hit = []
    for s in grid:
        a = Access(kind, q, float(s))
        p = params_for(a)
        L = latency_table(p, a)
        if (equilibrium(p, L, 0.0), social_optimum(p, L)) == tuple(target):
            hit.append(float(s))
    return float(np.median(hit)) if hit else None


def rosenthal_gap(p: Params, L: np.ndarray, price: float, rng, trials: int = 200) -> float:
    """Max |dU_i - dPhi| over random unilateral deviations (potential check).

    Phi(config) = sum_{k=1}^{n} (phi(k) - price); U_i = -C_loc locally and
    -(gamma L(n) + e_off + price) when offloading.
    """
    def U(i, d):
        n = int(d.sum())
        return -(p.gamma * L[n] + p.e_off + price) if d[i] else -p.C_loc

    def Phi(d):
        n = int(d.sum())
        return float(np.sum(p.A - p.gamma * L[1:n + 1] - price))

    worst = 0.0
    for _ in range(trials):
        d = (rng.random(p.N) < rng.random()).astype(int)
        i = int(rng.integers(p.N))
        d2 = d.copy()
        d2[i] = 1 - d2[i]
        worst = max(worst, abs((U(i, d2) - U(i, d)) - (Phi(d2) - Phi(d))))
    return worst


# best-response dynamics, random sequential order
def best_response_dynamics(p: Params, L: np.ndarray, price: float,
                           init: np.ndarray, rng, max_rounds: int = 1000):
    """game.best_response_dynamics for a general L.

    Returns (decisions, trajectory, converged, rounds, moves); rounds includes
    the final no-change sweep.
    """
    d = init.copy()
    traj = [int(d.sum())]
    moves = 0
    for r in range(1, max_rounds + 1):
        changed = False
        for i in rng.permutation(p.N):
            m = int(d.sum() - d[i])
            best = 1 if (p.A - p.gamma * L[m + 1] - price) >= -TOL else 0
            if best != d[i]:
                d[i] = best
                changed = True
                moves += 1
        traj.append(int(d.sum()))
        if not changed:
            return d, traj, True, r, moves
    return d, traj, False, max_rounds, moves


def brd_stats(p: Params, L: np.ndarray, price: float, seeds: int = 200,
              init_kind: str = "random") -> Dict:
    rounds, finals, conv, moves = [], [], 0, []
    for s in range(seeds):
        rng = np.random.default_rng(1000 + s)
        if init_kind == "random":
            init = (rng.random(p.N) < 0.5).astype(int)
        elif init_kind == "all_in":
            init = np.ones(p.N, dtype=int)
        else:
            init = np.zeros(p.N, dtype=int)
        d, traj, ok, r, mv = best_response_dynamics(p, L, price, init, rng)
        conv += int(ok)
        moves.append(mv)
        rounds.append(r)
        finals.append(int(d.sum()))
    rounds = np.array(rounds)
    return {"converged_frac": conv / seeds, "rounds_mean": float(rounds.mean()),
            "rounds_max": int(rounds.max()),
            "moves_mean": float(np.mean(moves)), "moves_max": int(np.max(moves)), "final_n_values": sorted(set(finals)),
            "final_n_mean": float(np.mean(finals))}


# stochastic revision with noisy realised delay
def _attempt_prob(access: Access, n: np.ndarray) -> np.ndarray:
    # per-slot success probability of a tagged packet at load n
    n = np.maximum(n, 1)
    if access.kind == "aloha_opt":
        s = np.where(n > 1, (1.0 - 1.0 / n) ** (n - 1.0), 1.0)
        return s / n
    if access.kind == "aloha_q":
        return access.q * (1.0 - access.q) ** (n - 1.0)
    return np.ones_like(n, dtype=float)


def sample_delay(p: Params, access: Access, n: np.ndarray, rng,
                 shape: Tuple[int, ...]) -> np.ndarray:
    """Realised latency at load n: T_p times a geometric number of attempts
    (deterministic n T_p for equal) plus n w/F_S, so E[sample] = L_off(n)."""
    n = np.broadcast_to(np.asarray(n, dtype=float), shape)
    srv = n * p.w / p.F_S
    if access.kind == "equal":
        return n * p.L_tx + srv
    k = rng.geometric(np.broadcast_to(_attempt_prob(access, n), shape))
    return k * p.L_tx + srv


def stochastic_revision(p: Params, access: Access, price: float, seeds: int = 50,
                        slots: int = 2000, burn_in: int = 200, revise: float = 0.3,
                        n_samples: int = 1, base_seed: int = 0) -> Dict:
    """Asynchronous revision with noisy delay observations, vectorised over seeds.

    Each slot a device revises w.p. `revise` and compares A - gamma*delay with
    price, delay being the mean of n_samples draws at the load it would face
    (n_t+1 for a local device). n_samples=None uses the expected delay.
    Initial intents are Bernoulli(1/2); welfare per slot is V(n_t).
    """
    rng = np.random.default_rng(base_seed)
    N, S = p.N, seeds
    L = latency_table(p, access)
    V = welfare_table(p, L)
    intent = rng.random((S, N)) < 0.5
    ns = np.zeros((slots, S), dtype=np.int16)
    for t in range(slots):
        n_cur = intent.sum(axis=1)
        revising = rng.random((S, N)) < revise
        if n_samples is None:
            load = n_cur[:, None] + (~intent)
            delay = np.take(L, np.minimum(load, N))
        else:
            load = np.minimum(n_cur[:, None] + (~intent), N)
            acc = 0.0
            for _ in range(n_samples):
                acc = acc + sample_delay(p, access, load, rng, (S, N))
            delay = acc / n_samples
        want = (p.A - p.gamma * delay - price) >= -TOL
        intent = np.where(revising, want, intent)
        ns[t] = intent.sum(axis=1)
    ns = ns[burn_in:]
    return {"ns": ns, "V": V}


def summarize_run(p: Params, L: np.ndarray, ns: np.ndarray, V: np.ndarray,
                  n_dag: int, V_ref_unpriced: Optional[np.ndarray] = None) -> Dict:
    """Occupancy and welfare statistics from a (slots, seeds) array of n."""
    flat = ns.ravel()
    hist = np.bincount(flat, minlength=p.N + 1) / flat.size
    per_seed_V = V[ns].mean(axis=0)
    out = {
        "mean_n": float(flat.mean()), "std_n_time": float(flat.std()),
        "std_n_seedmeans": float(ns.mean(axis=0).std()),
        "p_at_n_dag": float(hist[n_dag]),
        "p_within_1": float(hist[max(0, n_dag - 1):n_dag + 2].sum()),
        "p_above_n_dag": float(hist[n_dag + 1:].sum()),
        "p_below_n_dag": float(hist[:n_dag].sum()),
        "n_p05": float(np.percentile(flat, 5)), "n_p50": float(np.percentile(flat, 50)),
        "n_p95": float(np.percentile(flat, 95)),
        "mean_V": float(per_seed_V.mean()), "V_opt": float(V[n_dag]),
        "frac_V_opt": float(per_seed_V.mean() / V[n_dag]) if V[n_dag] > 1e-9 else float("nan"),
        "switch_rate": float(np.mean(ns[1:] != ns[:-1])),
        "hist": [float(x) for x in hist[:min(p.N, n_dag + 8) + 1]],
    }
    return out


def recovery(per_seed_V_priced: np.ndarray, per_seed_V_unpriced: np.ndarray,
             V_opt: float) -> Dict:
    """R = (V_priced - V_unpriced)/(V_opt - V_unpriced), ratio of seed means."""
    den = V_opt - per_seed_V_unpriced.mean()
    r_mean = (per_seed_V_priced.mean() - per_seed_V_unpriced.mean()) / den if abs(den) > 1e-12 else float("nan")
    return {"R": float(r_mean), "den": float(den)}


# estimation error of the server, homogeneous
def design_price_with_error(p: Params, L: np.ndarray, sA: float, sMu: float,
                            rule: str = "upper") -> Tuple[float, int]:
    """Price when the server believes A' = sA A and latency weight sMu gamma.

    Like robustness.mean_field_price: theta, L_loc and L are known. It maximises
    n [A' + theta L_loc - (sMu gamma + theta) L(n)] and charges the upper end
    A' - sMu gamma L(n') (rule='upper') or the midpoint (rule='mid').
    """
    A_h = max(p.A * sA, 1e-9)
    g_h = max(sMu, 1e-9) * p.gamma
    n = np.arange(len(L))
    Vh = n * (A_h + p.theta * p.L_loc - (g_h + p.theta) * L)
    n_h = int(np.flatnonzero(Vh >= Vh.max() - 1e-12).max())
    if rule == "upper":
        price = A_h - g_h * L[n_h]
    else:
        nxt = L[min(n_h + 1, p.N)]
        price = A_h - g_h * 0.5 * (L[n_h] + nxt)
    return float(price), n_h


def estimation_error_sweep(access: Access, xis, draws: int = 2000, seed: int = 0,
                           rule: str = "upper", base: Optional[Params] = None) -> List[Dict]:
    p = params_for(access, base)
    L = latency_table(p, access)
    V = welfare_table(p, L)
    n_dag = social_optimum(p, L)
    n_star = equilibrium(p, L, 0.0)
    rows = []
    for xi in xis:
        rng = np.random.default_rng(seed)
        hit = harm = 0
        Rs = []
        for _ in range(draws):
            sA = rng.normal(1.0, xi) if xi > 0 else 1.0
            sM = rng.normal(1.0, xi) if xi > 0 else 1.0
            price, _ = design_price_with_error(p, L, sA, sM, rule)
            n_eq = equilibrium(p, L, price)
            hit += int(n_eq == n_dag)
            den = V[n_dag] - V[n_star]
            R = 1.0 if abs(den) < 1e-12 else (V[n_eq] - V[n_star]) / den
            Rs.append(R)
            harm += int(R < 0)
        Rs = np.array(Rs)
        rows.append({"xi": float(xi), "frac_n_dag": hit / draws,
                     "frac_harmful": harm / draws, "R_mean": float(Rs.mean()),
                     "R_median": float(np.median(Rs)), "R_p10": float(np.percentile(Rs, 10))})
    return rows


# driver
def _models(calibrated: bool) -> List[Access]:
    specs = [("equal", None), ("aloha_opt", None), ("aloha_q", 0.1),
             ("aloha_q", 0.2), ("aloha_q", 0.3)]
    out = []
    for kind, q in specs:
        if not calibrated or kind == "equal":
            out.append(Access(kind, q, 1.0))
        else:
            s = calibrate(kind, q)
            out.append(Access(kind, q, s if s is not None else 1.0))
    return out


def _write_dat(path, header, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for r in rows:
            f.write(" ".join(str(x) if isinstance(x, str) else f"{x:.6g}" for x in r) + "\n")


def width_at_fixed_n(ns=(1, 2, 3, 4, 5, 6)) -> Dict:
    """Plateau width gamma [L(n+1)-L(n)] at fixed n, separating the width at a
    given n from the shift of n_dag."""
    out = {}
    for tag, calibrated in (("same_hardware", False), ("calibrated_5_3", True)):
        out[tag] = {}
        for a in _models(calibrated):
            p = params_for(a)
            L = latency_table(p, a)
            out[tag][a.label] = {str(n): float(p.gamma * (L[n + 1] - L[n])) for n in ns}
    return out


def main(out_json: str = "results/revision/access.json",
         datadir: str | None = None) -> Dict:
    res: Dict = {}
    plateau_rows = []
    res["static"] = {}
    for tag, calibrated in (("same_hardware", False), ("calibrated_5_3", True)):
        res["static"][tag] = []
        for a in _models(calibrated):
            r = analyze(a)
            res["static"][tag].append(r)
            plateau_rows.append([f"{tag}", a.label, a.Tp_scale, r["n_star"], r["n_dag"],
                                 r["lo"], r["hi"], r["width"], r["width"] / 0.2,
                                 r["eta0"]])
    from .paths import figdata
    datadir = datadir or figdata()
    _write_dat(os.path.join(datadir, "rev_access_plateau.dat"),
               ["setting", "model", "Tp_scale", "n_star", "n_dag", "lo", "hi",
                "width", "width_rel_equal", "eta0"], plateau_rows)

    # T_p sweep: width and (n*, n_dag) per model
    sweep = []
    for a0 in _models(False):
        for s in np.arange(0.1, 1.51, 0.05):
            a = dataclasses.replace(a0, Tp_scale=float(s))
            r = analyze(a)
            sweep.append({"model": a.label, "Tp_scale": float(s), "n_star": r["n_star"],
                          "n_dag": r["n_dag"], "width": r["width"]})
    res["Tp_sweep"] = sweep

    # potential check and BRD
    res["potential_max_gap"] = {}
    res["brd"] = {}
    dyn_rows = []
    for tag, calibrated in (("same_hardware", False), ("calibrated_5_3", True)):
        res["brd"][tag] = {}
        for a in _models(calibrated):
            p = params_for(a)
            L = latency_table(p, a)
            st = analyze(a)
            prices = {"unpriced": 0.0, "mid": st["mid"],
                      "p_dag": st["hi"]}
            gap = max(rosenthal_gap(p, L, pr, np.random.default_rng(1))
                      for pr in prices.values())
            res["potential_max_gap"][f"{tag}/{a.label}"] = gap
            res["brd"][tag][a.label] = {}
            for pn, pr in prices.items():
                b = {k: brd_stats(p, L, pr, 200, k) for k in ("random", "all_in", "all_out")}
                res["brd"][tag][a.label][pn] = b
                nan = float("nan")
                dyn_rows.append([tag, a.label, pn, "brd", b["random"]["final_n_mean"], nan,
                                 nan, nan, nan, nan, nan, st["n_dag"],
                                 b["random"]["rounds_mean"], b["random"]["rounds_max"],
                                 b["random"]["moves_mean"], b["random"]["converged_frac"]])

    # stochastic revision
    res["stochastic"] = {}
    for tag, calibrated in (("same_hardware", False), ("calibrated_5_3", True)):
        res["stochastic"][tag] = {}
        for a in _models(calibrated):
            p = params_for(a)
            L = latency_table(p, a)
            V = welfare_table(p, L)
            st = analyze(a)
            n_dag = st["n_dag"]
            prices = {"unpriced": 0.0, "mid": st["mid"], "p_dag": st["hi"]}
            res["stochastic"][tag][a.label] = {}
            for rule, ns_ in (("expected", None), ("realized", 1), ("avg5", 5), ("avg25", 25)):
                runs = {}
                for pn, pr in prices.items():
                    runs[pn] = stochastic_revision(p, a, pr, 50, 2000, 200, 0.3, ns_, base_seed=7)
                perV = {pn: V[runs[pn]["ns"]].mean(axis=0) for pn in runs}
                entry = {}
                for pn in prices:
                    s = summarize_run(p, L, runs[pn]["ns"], V, n_dag)
                    if pn != "unpriced":
                        s["R"] = recovery(perV[pn], perV["unpriced"], V[n_dag])["R"]
                        rs = (perV[pn] - perV["unpriced"]) / (V[n_dag] - perV["unpriced"].mean())
                        s["R_seed_p10"] = float(np.percentile(rs, 10))
                        s["R_seed_median"] = float(np.median(rs))
                        s["R_seed_p90"] = float(np.percentile(rs, 90))
                    entry[pn] = s
                    nan = float("nan")
                    dyn_rows.append([tag, a.label, pn, f"stoch_{rule}", s["mean_n"],
                                     s["std_n_time"], s["p_at_n_dag"], s["p_within_1"],
                                     s["mean_V"], s.get("R", nan),
                                     s["switch_rate"], n_dag, nan, nan, nan, nan])
                res["stochastic"][tag][a.label][rule] = entry
    _write_dat(os.path.join(datadir, "rev_access_dynamics.dat"),
               ["setting", "model", "price", "dynamics", "mean_n", "std_n", "p_at_n_dag",
                "p_within1", "mean_V", "R", "switch_rate", "n_dag", "brd_rounds_mean",
                "brd_rounds_max", "brd_moves_mean", "brd_converged"],
               dyn_rows)

    # best price under noisy revision
    res["noisy_price_sweep"] = {}
    for a in _models(True):
        p = params_for(a)
        L = latency_table(p, a)
        V = welfare_table(p, L)
        st = analyze(a)
        grid = np.round(np.arange(st["lo"] - 0.1, st["hi"] + 0.35, 0.05), 4)
        res["noisy_price_sweep"][a.label] = {}
        for rule, ns_ in (("realized", 1), ("avg5", 5), ("avg25", 25)):
            vals = []
            for pr in grid:
                run = stochastic_revision(p, a, float(pr), 50, 2000, 200, 0.3, ns_, base_seed=7)
                vals.append(float(V[run["ns"]].mean()))
            k = int(np.argmax(vals))
            res["noisy_price_sweep"][a.label][rule] = {
                "prices": [float(x) for x in grid], "mean_V": vals,
                "best_price": float(grid[k]), "best_V": vals[k], "V_opt": float(V[st["n_dag"]]),
                "plateau": [st["lo"], st["hi"]]}

    xis = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
    res["estimation_error"] = {}
    for tag, calibrated in (("same_hardware", False), ("calibrated_5_3", True)):
        res["estimation_error"][tag] = {}
        for a in _models(calibrated):
            res["estimation_error"][tag][a.label] = {
                rule: estimation_error_sweep(a, xis, 2000, 0, rule)
                for rule in ("upper", "mid")}
    res["width_at_fixed_n"] = width_at_fixed_n()
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1, default=float)
    return res


if __name__ == "__main__":
    import sys
    import time
    t0 = time.time()
    if "--extra-only" in sys.argv:      # only recompute the cheap table
        with open("results/revision/access.json") as f:
            r = json.load(f)
        r["width_at_fixed_n"] = width_at_fixed_n()
        with open("results/revision/access.json", "w") as f:
            json.dump(r, f, indent=1, default=float)
    else:
        main()
    print(f"done in {time.time() - t0:.0f}s")
