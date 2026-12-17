#!/usr/bin/env python3
"""PyCID analysis of the baseline MACID M0 and the priced MACID Mp, cross-checked against theory.

Needs the PyCID fork git+https://github.com/burattoale/pycid (pgmpy>=1.1, pygambit>=16.3,
NumPy 2): pip install -r requirements.txt; python scripts/verify_env.py; python scripts/run_pycid.py

Compares PyCID's equilibria (M0 NE, price subgames, SPE for three server utilities),
interventional utilities and r-reachability with the closed forms and causal_edge.scm.
Exits non-zero on a mismatch or if the showcase is degenerate (n* == n_dagger).

Showcase: 3 devices, r = 5 Mbit/s, F_S = 5 Gcycle/s, so tau = 0.4 s, A = 1.0, mu = 0.4,
n* = 2, n_dagger = 1 (n_c = 1.25), implementing prices (0.2, 0.6]. The price grid is
SHOWCASE_PRICES; PyCID's get_spe is exponential in the grid, so it uses the coarser
SHOWCASE_SPE_PRICES. Output: results/revision/operator.json (key pycid_showcase).
"""
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

from causal_edge import Params
from causal_edge import game, macid, scm
from causal_edge.rev_operator import update_json


def _fmt(outcomes):
    return ", ".join(f"(p={p:g}, n={n})" for p, n in outcomes)


def main() -> int:
    if not macid._HAVE_PYCID:
        print(macid._INSTALL_HINT)
        return 1
    p = macid.showcase_params()
    nd = p.N
    lo, hi = game.implementing_price_interval(p)
    print("=" * 76)
    print(f"Causal Edge -- PyCID analysis ({nd}-device showcase, r = 5 Mbit/s, F_S = 5 Gcycle/s)")
    print("=" * 76)
    print(f"  tau = {p.c_off:.3f} s   A = {p.A:.3f}   mu = {p.mu:.3f}   A/mu = {p.A / p.mu:.3f}   "
          f"A_W = {p.A_G:.3f}   mu_W = {p.mu + p.theta_prime:.3f}")
    print(f"  n* = {game.nash_equilibrium(p, 0.0)}   n_c = {game.social_optimum_continuous(p):.3f}   "
          f"n_dagger = {game.social_optimum(p)}   interval ({lo:.3f}, {hi:.3f}]   p_dagger = {hi:.3f}")
    t0 = time.time()
    rep = macid.analyze(p, n_devices=nd, prices=macid.SHOWCASE_PRICES,
                        spe_prices=macid.SHOWCASE_SPE_PRICES, round_to=macid.SHOWCASE_ROUND)
    secs = time.time() - t0

    print("-" * 76)
    print(f"M0 pure NE (offloader counts over all pure NE): {rep['M0_pure_ne_offloaders']}")
    print("-" * 76)
    print("Pure NE of each price subgame P = p (offloader counts; PyCID has no tie-break):")
    print(f"  {'p':>6s}  {'PyCID':>10s}  {'closed form (weak ineq.)':>26s}")
    for q in rep["prices"]:
        k = str(float(q))
        print(f"  {q:6.2f}  {str(rep['subgame_ne'][k]):>10s}  {str(rep['expected_subgame_ne'][k]):>26s}")
    print("-" * 76)
    print("SPE outcomes (price committed to, induced n) of Mp for each server utility.")
    print(f"  get_spe grid {rep['spe_prices']}; full grid {rep['prices']}")
    for kind, rec in rep["spe"].items():
        d = rec["pycid_get_spe"]
        print(f"  [{kind}]")
        if "error" in d:
            print(f"    get_spe: {d['error']}")
        else:
            print(f"    PyCID get_spe  ({d['n_profiles']} profiles): {_fmt(d['outcomes'])}")
        print(f"    closed form on the same grid:            {_fmt(rec['closed_form_outcomes_spe_grid'])}")
        print(f"    PyCID subgames + backward induction (full grid): "
              f"{_fmt(rec['pycid_backward_induction_full_grid'])}")
    print("-" * 76)
    print(f"do-incentive D1:   PyCID {rep['pycid_do_incentive_D1']:.6f}   SCM {rep['scm_do_incentive_D1']:.6f}")
    print(f"do-externality D1: PyCID {rep['pycid_do_externality_D1']:.6f}   SCM {rep['scm_do_externality_D1']:.6f}")
    for key in ("D1_U1", "D1_U2", "D1_UG", "P_D1"):
        print(f"r-reachable {key:6s}: PyCID {rep['pycid_r_reachable_' + key]}   SCM ICI {rep['scm_ici_' + key]}")
    print("-" * 76)
    fp = Params()
    print(f"Analytic reference, full instance (N = {fp.N}): n* = {game.nash_equilibrium(fp, 0.0)}, "
          f"n_dagger = {game.social_optimum(fp)}, p_dagger = {game.optimal_price(fp):.4f}, "
          f"X(1) = {scm.causal_externality(fp, 0):.4f}")

    problems = macid.crosscheck(rep)
    rep["showcase"] = {"N": nd, "r": p.r, "F_S": p.F_S, "tau": p.c_off, "A": p.A, "mu": p.mu,
                       "A_W": p.A_G, "mu_W": p.mu + p.theta_prime,
                       "n_star": game.nash_equilibrium(p, 0.0),
                       "n_c": game.social_optimum_continuous(p),
                       "n_dagger": game.social_optimum(p), "interval": [lo, hi],
                       "p_dagger": hi, "seconds": secs}
    rep["crosscheck_problems"] = problems
    update_json("pycid_showcase", json.loads(json.dumps(rep, default=str)))
    print("-" * 76)
    print(f"(PyCID analysis took {secs:.0f} s; saved results/revision/operator.json)")
    if problems:
        print("MISMATCHES between PyCID and the closed forms:")
        for msg in problems:
            print(f"  - {msg}")
        return 1
    print("PyCID agrees with the closed forms and with the SCM do-calculus engine.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
