"""Interventional price: fixed points of the original rule, a decomposed rule, credit weight.

Run: python -m causal_edge.rev_intervention [--quick]
Homogeneous games are reduced to the five numbers of Hom (A, mu, nu, thL = c theta L_loc, N).
The original rule p <- max(0, (p - X_hat)/2) of baselines.interventional_price is
re-implemented here (and checked against it in the tests).
"""
from __future__ import annotations

from .paths import PAPER_DIR
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List

import numpy as np

from . import game
from . import robustness as rob
from .model import Params

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOL = 1e-9


# homogeneous reduction
@dataclass(frozen=True)
class Hom:
    # private phi(n) = A - mu n; operator -nu n^2 + thL n

    A: float
    mu: float
    nu: float
    thL: float
    N: int

    @staticmethod
    def from_params(p: Params, c: float = 1.0) -> "Hom":
        return Hom(p.A, p.mu, p.theta_prime, c * p.theta * p.L_loc, p.N)

    @property
    def AW(self) -> float:
        return self.A + self.thL

    @property
    def muW(self) -> float:
        return self.mu + self.nu

    @property
    def n_c(self) -> float:
        return self.AW / (2.0 * self.muW)

    def V(self, n):
        return self.AW * n - self.muW * n * n

    def phi(self, n):
        return self.A - self.mu * n

    def X_peers(self, n):
        return -self.mu * (n - 1)

    def X_S(self, n):
        return -self.nu * (2 * n - 1) + self.thL

    def X(self, n):
        return self.X_peers(n) + self.X_S(n)

    @property
    def n_star(self) -> int:
        return self.load(0.0)

    @property
    def n_dag(self) -> int:
        vals = np.array([self.V(n) for n in range(self.N + 1)])
        return int(np.flatnonzero(vals >= vals.max() - 1e-12).max())

    def load(self, price: float) -> int:
        # ties resolved to offloading
        n = int(np.floor((self.A - price + TOL) / self.mu))
        return int(min(self.N, max(n, 0)))

    def interval(self, n: int):
        # prices implementing load n: (A - mu(n+1), A - mu n]
        return (self.A - self.mu * (n + 1), self.A - self.mu * n)

    def R(self, n: int) -> float:
        base, opt = self.V(self.n_star), self.V(self.n_dag)
        gap = opt - base
        return 1.0 if abs(gap) < 1e-12 else (self.V(n) - base) / gap


# fixed points of the original rule
def fixed_points_bruteforce(h: Hom) -> List[int]:
    """Integer loads n with max(0, -X(n)) inside the implementing interval of n."""
    out = []
    for n in range(1, h.N + 1):
        t = max(0.0, -h.X(n))
        lo, hi = h.interval(n)
        if n == h.N:
            lo = -np.inf
        if lo < t <= hi + TOL:
            out.append(n)
    return out


def fixed_point_exists_formula(h: Hom) -> bool:
    # n_dag is a fixed point iff n_c + nu/(2 muW) < n_dag <= n_c + 1/2
    # (interior case n_dag < N, -X(n_dag) >= 0)
    nd = h.n_dag
    return bool(h.n_c + h.nu / (2 * h.muW) < nd <= h.n_c + 0.5 + 1e-12)


def verify_derivation_symbolic() -> Dict:
    import sympy as sp
    A, mu, nu, th, n = sp.symbols("A mu nu thL n", positive=True)
    X = -mu * (n - 1) - nu * (2 * n - 1) + th
    AW, muW = A + th, mu + nu
    # -X(n) <= A - mu n   <=>   n <= AW/(2 muW) + 1/2
    ineq_hi = sp.simplify((A - mu * n) - (-X) - (muW * (AW / (2 * muW) + sp.Rational(1, 2) - n) * 2))
    # -X(n) >  A - mu(n+1) <=> n >  AW/(2 muW) + nu/(2 muW)
    ineq_lo = sp.simplify((-X) - (A - mu * (n + 1)) - (2 * muW * (n - AW / (2 * muW) - nu / (2 * muW))))
    return {"hi_residual": str(ineq_hi), "lo_residual": str(ineq_lo)}


def orig_orbit(h: Hom, iters: int = 4000, p0: float = 0.0, step: float = 0.5) -> Dict:
    """Noise-free orbit of the original rule: loads, eventual cycle, time-averaged R."""
    p = p0
    loads = []
    for _ in range(iters):
        n = h.load(p)
        ne = max(n, 1)
        p = max(0.0, (1 - step) * p - step * h.X(ne))
        loads.append(h.load(p))
    tail = loads[iters // 2:]
    vals, cnt = np.unique(tail, return_counts=True)
    R_avg = float(np.mean([h.R(n) for n in tail]))
    return {"loads": [int(v) for v in vals], "freq": [float(c) / len(tail) for c in cnt],
            "R_avg": R_avg, "final_p": float(p), "last": [int(x) for x in loads[-12:]]}


def _sd_diff(noise: float, vref: float, m: int) -> float:
    """Std of a difference of two m-slot means with per-slot std noise*vref."""
    return noise * vref * np.sqrt(2.0 / m)


def hom_run(h: Hom, rule: str, noise: float, vref: float, rng, m: int = 25,
            iters: int = 20, step: float = 0.5) -> Dict:
    """One run of 'orig' or a rule in RULES on the homogeneous game."""
    s = _sd_diff(noise, vref, m)
    price, mu_mem = 0.0, np.nan
    loads = np.zeros(iters, int)
    for k in range(iters):
        n = h.load(price)
        ne = max(n, 1)
        if rule == "orig":
            xh = h.X(ne) + rng.normal(0.0, s)
            price = max(0.0, (1 - step) * price - step * xh)
        else:
            z, ascent = RULES[rule]
            th = z * np.sqrt(N_COMP) * s
            own = h.phi(ne) + rng.normal(0.0, s)
            xp = h.X_peers(ne) + rng.normal(0.0, s)
            xs = h.X_S(ne) + rng.normal(0.0, s)
            price, mu_mem = decomposed_update(price, own, xp, xs, ne, mu_mem, th)
            if ascent and n >= 1 and n < h.N and own + xp + xs >= -th:
                n2 = n + 1
                own2 = h.phi(n2) + rng.normal(0.0, s)
                xp2 = h.X_peers(n2) + rng.normal(0.0, s)
                xs2 = h.X_S(n2) + rng.normal(0.0, s)
                price = ascent_update(price, own2, xp2, xs2, n2, mu_mem, th)
        loads[k] = h.load(price)
    return {"loads": loads}


def decomposed_update(price: float, own: float, xp: float, xs: float, n: int, mu_mem: float,
                      thresh: float = 0.0):
    """Decomposed descent at experiment load n >= 1; returns (new_price, mu_mem).

    own, xp, xs: measured phi_hat(n) (gross of price), peers' and operator externality.
    """
    if n >= 2:
        mu_hat = max(-xp / (n - 1), 0.0)
        mu_mem = mu_hat
    else:
        mu_hat = mu_mem
    if own + xp + xs < -thresh:                   # last admission destroys welfare
        if not np.isfinite(mu_hat):
            mu_hat = 0.1 * abs(own)               # n == 1, no estimate yet: small step
        return max(0.0, own + 0.5 * mu_hat), mu_mem
    return price, mu_mem


def ascent_update(price: float, own2: float, xp2: float, xs2: float, n2: int, mu_mem: float,
                  thresh: float = 0.0) -> float:
    """Upward probe: if admitting one more device raises welfare, move to the
    midpoint of the interval of n2, phi_hat(n2) - mu_hat/2."""
    if own2 + xp2 + xs2 < thresh:
        return price
    mu_hat = max(-xp2 / (n2 - 1), 0.0) if n2 >= 2 else mu_mem
    if not np.isfinite(mu_hat):
        mu_hat = 0.1 * abs(own2)
    return max(0.0, own2 - 0.5 * mu_hat)


# rule name -> (z, ascent): descend if Delta_hat < -z*sd, ascend if Delta2_hat >= z*sd
RULES = {"decomp": (0.0, False), "decompz": (1.0, False), "decompz2": (1.0, True), "decomp2": (0.0, True)}
N_COMP = 3          # three independent measurements -> sd of the sum is sqrt(3) s


def settle_round(loads: np.ndarray) -> int:
    """1-based round from which the load no longer changes."""
    final = loads[-1]
    k = len(loads)
    while k > 0 and loads[k - 1] == final:
        k -= 1
    return k + 1


def hom_stats(h: Hom, rule: str, noise: float, runs: int = 200, iters: int = 20, seed: int = 7,
              m: int = 25) -> Dict:
    vref = h.V(h.n_dag)
    rng = np.random.default_rng(seed)
    n_dag = h.n_dag
    Rv = np.array([h.R(n) for n in range(h.N + 1)])
    L = np.zeros((runs, iters), int)
    for r in range(runs):
        L[r] = hom_run(h, rule, noise, vref, rng, m=m, iters=iters)["loads"]
    R = Rv[L]
    osc = np.array([len(np.unique(L[r, iters // 2:])) > 1 for r in range(runs)])
    settle = np.array([settle_round(L[r]) for r in range(runs)])
    return {
        "frac_at_ndag": float(np.mean(L[:, -1] == n_dag)),
        "R_last": float(R[:, -1].mean()),
        "R_last10": float(R[:, iters // 2:].mean()),
        "frac_osc": float(osc.mean()),
        "settle_median": float(np.median(settle)),
        "loads": L,
    }


# instance family for the f-sweep: only L_loc moves (through f_loc)
def params_for_f(f: float, base: Params | None = None, k: int = 2) -> Params:
    """Nominal instance with f_loc chosen so that n_c = k + f.

    A = gamma L_loc + de and A_W = (gamma+theta) L_loc + de move with L_loc = w/f_loc;
    tau, mu, nu (so nu/(2 muW) = 1/6) stay nominal. n* runs from 4 to 5 > n_dag.
    """
    b = base or Params()
    n_c = k + f
    L = (2 * (b.mu + b.theta_prime) * n_c - b.delta_e) / (b.gamma + b.theta)
    return Params(**{**b.__dict__, "f_loc": b.w / L})


def frac_part(h: Hom) -> float:
    return float(h.n_c - np.floor(h.n_c))


# heterogeneous populations
def _measure(pop: rob.HeteroPopulation, S: np.ndarray, j: int):
    inS = bool(np.any(S == j))
    w = S if inS else np.append(S, j).astype(int)
    wo = S[S != j] if inS else S
    n1, n0 = w.size, wo.size
    own = pop.A[j] - pop.mu[j] * n1
    others_on = w[w != j]
    peers = (np.sum(pop.A[others_on] - pop.mu[others_on] * n1)
             - np.sum(pop.A[wo] - pop.mu[wo] * n0))
    thL, nuv = pop.A_G - pop.A, pop.kappa - pop.mu
    op = (np.sum(thL[w] - nuv[w] * n1) - np.sum(thL[wo] - nuv[wo] * n0)) if (n1 or n0) else 0.0
    return float(own), float(peers), float(op), n1, w, wo


def het_run(pop: rob.HeteroPopulation, rule: str, noise: float, vref: float, rng,
            m: int = 25, iters: int = 20, step: float = 0.5):
    """One run on a population; returns (R[iters], load[iters], n_opt).

    For 'orig' the random stream is consumed as in baselines.interventional_price
    (choice, then two normal vectors).
    """
    n_opt, v_opt = rob.social_optimum(pop)
    _, v_base = rob.equilibrium(pop, 0.0)
    gap = v_opt - v_base
    s = _sd_diff(noise, vref, m)
    price, mu_mem = 0.0, np.nan
    R = np.zeros(iters)
    L = np.zeros(iters, int)
    for k in range(iters):
        S = rob.equilibrium_set(pop, price)
        j = int(rng.choice(S)) if S.size else int(rng.integers(pop.N))
        own, peers, op, n1, w, wo = _measure(pop, S, j)
        if rule == "orig":
            n_on = rng.normal(0.0, noise * vref, m)       # same draw order as baselines.py
            n_off = rng.normal(0.0, noise * vref, m)
            xh = (peers + op) + n_on.mean() - n_off.mean()
            price = max(0.0, (1.0 - step) * price - step * xh)
        else:
            z, ascent = RULES[rule]
            th = z * np.sqrt(N_COMP) * s
            ow = own + rng.normal(0.0, s)
            xp = peers + rng.normal(0.0, s)
            xs = op + rng.normal(0.0, s)
            price, mu_mem = decomposed_update(price, ow, xp, xs, n1, mu_mem, th)
            if ascent and 1 <= S.size < pop.N and ow + xp + xs >= -th:
                loc = np.setdiff1d(np.arange(pop.N), S)
                j2 = int(rng.choice(loc))
                o2, p2, q2, n2, _, _ = _measure(pop, S, j2)
                price = ascent_update(price, o2 + rng.normal(0.0, s), p2 + rng.normal(0.0, s),
                                      q2 + rng.normal(0.0, s), n2, mu_mem, th)
        Sn = rob.equilibrium_set(pop, price)
        L[k] = Sn.size
        R[k] = (rob.set_welfare(pop, Sn) - v_base) / gap if abs(gap) > 1e-12 else 1.0
    return R, L, int(n_opt)


def het_stats(rule: str, sigma: float, noise: float, base: Params | None = None, runs: int = 200,
              iters: int = 20, seed: int = 41, paired_pop_seed: int | None = 1000) -> Dict:
    # with paired_pop_seed set, populations come from a separate stream so all rules see the same ones
    b = base or Params()
    vref = game.social_value(b, game.social_optimum(b))
    rng = np.random.default_rng(seed)
    prng = np.random.default_rng(paired_pop_seed) if paired_pop_seed is not None else rng
    Rm = np.zeros((runs, iters))
    Lm = np.zeros((runs, iters), int)
    opt = np.zeros(runs, int)
    for r in range(runs):
        pop = rob.draw_population(b, sigma, prng)
        Rm[r], Lm[r], opt[r] = het_run(pop, rule, noise, vref, rng, iters=iters)
    return summarize(Rm, Lm, opt)


def summarize(Rm, Lm, opt) -> Dict:
    f = Rm[:, -1]
    at = Lm == opt[:, None]
    settle = np.array([settle_round(Lm[r]) for r in range(Lm.shape[0])])
    return {"mean": float(f.mean()), "median": float(np.median(f)), "p10": float(np.percentile(f, 10)),
            "frac_opt": float(at[:, -1].mean()), "settle_median": float(np.median(settle)),
            "frac_settled": float(np.mean(settle <= Lm.shape[1] - 4)),
            "frac_harmful": float(np.mean(f < 0))}


def design_rule_stats(sigma: float, base: Params | None = None, runs: int = 200,
                      paired_pop_seed: int = 1000) -> Dict:
    """Mean-field design price from exact population means, same populations as het_stats."""
    b = base or Params()
    prng = np.random.default_rng(paired_pop_seed)
    rng = np.random.default_rng(0)
    Rv, At = [], []
    for _ in range(runs):
        pop = rob.draw_population(b, sigma, prng)
        n_opt, v_opt = rob.social_optimum(pop)
        _, v_base = rob.equilibrium(pop, 0.0)
        pr = rob.mean_field_price(pop, 0.0, rng)
        S = rob.equilibrium_set(pop, pr)
        gap = v_opt - v_base
        Rv.append((rob.set_welfare(pop, S) - v_base) / gap if abs(gap) > 1e-12 else 1.0)
        At.append(S.size == n_opt)
    Rv = np.array(Rv)
    return {"mean": float(Rv.mean()), "median": float(np.median(Rv)), "p10": float(np.percentile(Rv, 10)),
            "frac_opt": float(np.mean(At)), "settle_median": 0.0, "frac_settled": 1.0,
            "frac_harmful": float(np.mean(Rv < 0))}


def baseline_call_stats(sigma: float, noise: float, runs: int = 200, seed: int = 41) -> Dict:
    """baselines.interventional_price called unchanged."""
    from . import baselines
    out = baselines.interventional_price(Params(), sigma=sigma, noise=noise, runs=runs, seed=seed)
    f = out["R"][:, -1]
    return {"mean": float(f.mean()), "median": float(np.median(f)), "p10": float(np.percentile(f, 10)),
            "frac_opt": float(out["at_opt"][:, -1].mean())}


# credit weight
def credit_closed_forms(p: Params, c: float, theta: float | None = None) -> Dict:
    """Closed forms with credit weight c on theta L_loc.

    U_S = -theta[tau n^2 + c (N-n) L_loc]; V(n) = W(n) - W(0), so the constant
    -theta c N L_loc drops out. A_W(c) = A + c theta L, mu_W = mu + nu.
    """
    q = p if theta is None else Params(**{**p.__dict__, "theta": theta})
    h = Hom.from_params(q, c)
    nd, ns = h.n_dag, h.n_star
    lo, hi = h.interval(nd)
    xs = h.X_S(nd)
    xp = h.X_peers(nd)
    tot = xs + xp
    eta0 = h.V(ns) / h.V(nd) if abs(h.V(nd)) > 1e-12 else float("nan")
    nX = (h.thL + h.mu + h.nu) / (h.mu + 2 * h.nu)
    return {"c": c, "theta": q.theta, "A_W": h.AW, "n_c": h.n_c, "n_dag": nd, "n_star": ns,
            "p_dag": hi, "lo": lo, "hi": hi, "eta0": eta0, "X_peers": xp, "X_S": xs, "X": tot,
            "op_share": (xs / tot) if abs(tot) > 1e-12 else float("nan"), "n_X": nX,
            "minus_X_in_interval": bool(lo < -tot <= hi + TOL)}


def write_dat(path: str, header: List[str], rows) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        np.savetxt(f, np.array(rows, float), fmt="%.6g")


# driver
def run_all(quick: bool = False) -> Dict:
    from validate import random_params  # repository-root module
    t0 = time.time()
    out: Dict = {}
    base = Params()
    hb = Hom.from_params(base)
    out["nominal"] = {"n_c": hb.n_c, "n_dag": hb.n_dag, "n_star": hb.n_star, "X_dag": hb.X(hb.n_dag),
                      "nu_over_2muW": hb.nu / (2 * hb.muW),
                      "f_window": [0.5, 1 - hb.nu / (2 * hb.muW)]}
    out["symbolic"] = verify_derivation_symbolic()

    # fixed-point criterion vs brute force on random homogeneous games
    rng = np.random.default_rng(5)
    agree = tot = 0
    for _ in range(20000):
        mu = rng.uniform(0.05, 0.5)
        nu = rng.uniform(0.0, 1.0) * mu * rng.choice([0.2, 1, 5])
        A = rng.uniform(1, 12) * mu
        thL = rng.uniform(0, 1.5) * A
        h = Hom(A, mu, nu, thL, int(rng.integers(8, 40)))
        if h.n_dag >= h.N or h.n_star <= h.n_dag or h.X(h.n_dag) > 0:
            continue
        fp = fixed_points_bruteforce(h)
        tot += 1
        agree += int((h.n_dag in fp) == fixed_point_exists_formula(h) and (fp in ([], [h.n_dag])))
    out["criterion_check"] = {"cases": tot, "agree": agree}

    # f-sweep
    fs = np.round(np.arange(0.0, 0.98, 0.025), 4) if not quick else np.array([0.1, 0.4, 0.6, 0.9])
    rows, fsw = [], []
    runs = 200
    for f in fs:
        q = params_for_f(float(f))
        h = Hom.from_params(q)
        fr = frac_part(h)
        orb = orig_orbit(h)
        fpe = fixed_point_exists_formula(h)
        conv = orb["loads"] == [h.n_dag]
        row = {"f": float(fr), "n_c": h.n_c, "n_dag": h.n_dag, "n_star": h.n_star,
               "fp_exists": fpe, "orbit_converges_to_ndag": conv, "orbit": orb, "L_loc": q.L_loc}
        for noise in (0.01, 0.25):
            for rule in ("orig", "decomp", "decompz", "decompz2"):
                st = hom_stats(h, rule, noise, runs=runs, seed=11)
                st.pop("loads")
                row[f"{rule}_{noise}"] = st
        fsw.append(row)
        cols = [fr, h.n_c, h.n_dag, h.n_star, float(fpe), float(conv), len(orb["loads"]), orb["R_avg"]]
        for noise in (0.01, 0.25):
            for rule in ("orig", "decomp", "decompz", "decompz2"):
                st = row[f"{rule}_{noise}"]
                cols += [st["frac_at_ndag"], st["R_last10"], st["frac_osc"]]
        rows.append(cols)
    out["fsweep"] = fsw
    hdr = "f nc ndag nstar fp_exists orbit_conv orbit_nloads orbit_R".split()
    for nz in ("1", "25"):
        for rl in ("orig", "dec", "decz", "decz2"):
            hdr += [f"{rl}{nz}_at", f"{rl}{nz}_R", f"{rl}{nz}_osc"]
    write_dat(os.path.join(ROOT, PAPER_DIR, "figures", "data", "rev_intervention_fsweep.dat"), hdr, rows)

    # random parameter sets
    nsets = 200 if not quick else 20
    names = ["orig", "decomp", "decompz", "decompz2"]
    rr = {"fp": [], "frac": [], "orig_conv": []}
    for nm in names:
        for tg in ("det", "01", "25"):
            rr[f"{nm}_{tg}"] = []
        rr[f"{nm}_R_det"] = []
    for s_ in range(nsets):
        q = random_params(np.random.default_rng(s_))
        h = Hom.from_params(q)
        rr["fp"].append(fixed_point_exists_formula(h))
        rr["frac"].append(frac_part(h))
        rr["orig_conv"].append(orig_orbit(h)["loads"] == [h.n_dag])
        for nm in names:
            st = hom_stats(h, nm, 0.0, runs=1, seed=3)
            rr[f"{nm}_det"].append(st["frac_at_ndag"])
            rr[f"{nm}_R_det"].append(st["R_last"])
            for nz, tg in ((0.01, "01"), (0.25, "25")):
                st = hom_stats(h, nm, nz, runs=40, seed=s_)
                rr[f"{nm}_{tg}"].append(st["frac_at_ndag"])
                rr.setdefault(f"{nm}_{tg}_R", []).append(st["R_last"])
                rr.setdefault(f"{nm}_{tg}_w1", []).append(float(np.mean(np.abs(st["loads"][:, -1] - h.n_dag) <= 1)))
    out["random_sets"] = {"n_sets": nsets,
                          "frac_fixed_point_exists": float(np.mean(rr["fp"])),
                          "frac_orig_orbit_converges": float(np.mean(rr["orig_conv"])),
                          "frac_ncap_cases": float(np.mean([Hom.from_params(random_params(np.random.default_rng(s_))).n_dag
                                                           >= Hom.from_params(random_params(np.random.default_rng(s_))).N
                                                           for s_ in range(nsets)]))}
    for nm in names:
        out["random_sets"][nm] = {"det_frac_at_ndag": float(np.mean(rr[f"{nm}_det"])),
                                  "det_R_mean": float(np.mean(rr[f"{nm}_R_det"])),
                                  "noise1_frac_at_ndag": float(np.mean(rr[f"{nm}_01"])),
                                  "noise25_frac_at_ndag": float(np.mean(rr[f"{nm}_25"])),
                                  "noise1_R_mean": float(np.mean(rr[f"{nm}_01_R"])),
                                  "noise25_R_mean": float(np.mean(rr[f"{nm}_25_R"])),
                                  "noise1_frac_within1": float(np.mean(rr[f"{nm}_01_w1"])),
                                  "noise25_frac_within1": float(np.mean(rr[f"{nm}_25_w1"]))}

    het = {}
    hr = 200 if not quick else 20
    for sigma in (0.25, 0.5):
        het[f"baseline_call_s{sigma}"] = {f"noise{nz}": baseline_call_stats(sigma, nz, runs=hr)
                                          for nz in (0.01, 0.25)}
        het[f"design_s{sigma}"] = design_rule_stats(sigma, runs=hr)
        for nz in (0.01, 0.25):
            for rule in ("orig", "decomp", "decompz", "decompz2"):
                het[f"{rule}_s{sigma}_n{nz}"] = het_stats(rule, sigma, nz, runs=hr)
    out["hetero"] = het

    # credit weight
    cs = [0.0, 0.25, 0.5, 0.75, 1.0]
    out["credit_c"] = [credit_closed_forms(base, c) for c in cs]
    ths = np.round(np.arange(0.0, 3.0001, 0.05), 4)
    crow, c_by = [], {0.0: [], 1.0: []}
    for th in ths:
        r0 = credit_closed_forms(base, 0.0, float(th))
        r1 = credit_closed_forms(base, 1.0, float(th))
        c_by[0.0].append(r0)
        c_by[1.0].append(r1)
        crow.append([th, r0["n_c"], r0["n_dag"], r0["p_dag"], r0["eta0"], r0["op_share"],
                     r1["n_c"], r1["n_dag"], r1["p_dag"], r1["eta0"], r1["op_share"]])
    write_dat(os.path.join(ROOT, PAPER_DIR, "figures", "data", "rev_intervention_credit_theta.dat"),
              "theta nc_c0 ndag_c0 pdag_c0 eta0_c0 opshare_c0 nc_c1 ndag_c1 pdag_c1 eta0_c1 opshare_c1".split(), crow)
    out["credit_theta"] = {"c0": c_by[0.0], "c1": c_by[1.0]}
    # does n_dag stay constant in theta (grid in [0,3]) on random instances
    stab = {"c1": [], "c0": [], "span_c1": [], "span_c0": []}
    for s_ in range(200 if not quick else 20):
        q = random_params(np.random.default_rng(s_))
        for c, tg in ((1.0, "c1"), (0.0, "c0")):
            nds = [credit_closed_forms(q, c, float(t))["n_dag"] for t in ths[::4]]
            stab[tg].append(len(set(nds)) == 1)
            stab["span_" + tg].append(max(nds) - min(nds))
    out["theta_stability_random"] = {"frac_ndag_constant_c1": float(np.mean(stab["c1"])),
                                     "frac_ndag_constant_c0": float(np.mean(stab["c0"])),
                                     "mean_span_c1": float(np.mean(stab["span_c1"])),
                                     "mean_span_c0": float(np.mean(stab["span_c0"])),
                                     "max_span_c1": int(np.max(stab["span_c1"])),
                                     "max_span_c0": int(np.max(stab["span_c0"]))}
    out["line815"] = {"n_c_with_credit": hb.n_c, "n_c_without_credit": credit_closed_forms(base, 0.0)["n_c"]}
    out["runtime_s"] = time.time() - t0
    return out


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main() -> int:
    import sys
    quick = "--quick" in sys.argv
    res = run_all(quick)
    path = os.path.join(ROOT, "results", "revision", "intervention.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(_clean(res), f, indent=1)
    print("wrote", path, "runtime %.0fs" % res["runtime_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
