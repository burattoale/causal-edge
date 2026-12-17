"""Tests for causal_edge.rev_intervention."""
import numpy as np
import pytest

from causal_edge import game, baselines
from causal_edge import robustness as rob
from causal_edge import rev_intervention as ri
from causal_edge.model import Params
from validate import random_params


def test_symbolic_fixed_point_inequalities():
    r = ri.verify_derivation_symbolic()
    assert r["hi_residual"] == "0" and r["lo_residual"] == "0"


def test_hom_matches_game_closed_forms():
    for s in range(30):
        p = random_params(np.random.default_rng(s))
        h = ri.Hom.from_params(p)
        assert h.n_dag == game.social_optimum(p)
        assert h.n_star == game.nash_equilibrium(p, 0.0)
        for pr in (0.0, 0.3 * p.A, 0.9 * p.A):
            assert h.load(pr) == game.nash_equilibrium(p, pr)


def test_fixed_point_criterion_window_nominal():
    nu_ratio = 0.1 / 0.6
    for f in np.arange(0.0, 1.0, 0.05):
        h = ri.Hom.from_params(ri.params_for_f(float(f)))
        assert abs(ri.frac_part(h) - f) < 1e-9
        inside = 0.5 <= f < 1 - nu_ratio - 1e-9
        assert ri.fixed_point_exists_formula(h) == inside
        assert (h.n_dag in ri.fixed_points_bruteforce(h)) == inside
        assert h.n_star > h.n_dag


def test_orig_rule_matches_baselines_noise_free():
    p = Params()
    for f in (0.2, 0.6, 0.9):
        q = ri.params_for_f(f)
        h = ri.Hom.from_params(q)
        b = baselines.interventional_price(q, sigma=0.0, noise=0.0, runs=1, iters=20)
        L = ri.hom_stats(h, "orig", 0.0, runs=1)["loads"][0]
        R = np.array([h.R(n) for n in L])
        assert np.allclose(R, b["R"][0], atol=1e-9)


def test_het_orig_is_faithful_to_baselines():
    b = baselines.interventional_price(Params(), sigma=0.25, noise=0.25, runs=8, iters=20, seed=41)
    s = ri.het_stats("orig", 0.25, 0.25, runs=8, paired_pop_seed=None)
    assert np.isclose(s["mean"], b["R"][:, -1].mean())
    assert np.isclose(s["frac_opt"], b["at_opt"][:, -1].mean())


def test_decomposed_descent_reaches_ndag_for_any_f():
    for f in np.arange(0.0, 1.0, 0.05):
        h = ri.Hom.from_params(ri.params_for_f(float(f)))
        L = ri.hom_stats(h, "decomp", 0.0, runs=1)["loads"][0]
        assert L[-1] == h.n_dag
        assert np.all(np.diff(L) <= 0)                     # monotone descent
        assert np.argmax(L == h.n_dag) <= h.n_star - h.n_dag   # one device per round
    for s in range(60):
        h = ri.Hom.from_params(random_params(np.random.default_rng(s)))
        L = ri.hom_stats(h, "decomp", 0.0, runs=1, iters=40)["loads"][0]
        assert L[-1] == h.n_dag, (s, h)


def test_orig_has_no_fixed_point_outside_window():
    h = ri.Hom.from_params(ri.params_for_f(0.25))
    orb = ri.orig_orbit(h)
    assert len(orb["loads"]) >= 2 and orb["R_avg"] < 1.0


def test_credit_closed_forms():
    p = Params()
    r1 = ri.credit_closed_forms(p, 1.0)
    assert r1["n_dag"] == game.social_optimum(p) and abs(r1["p_dag"] - game.optimal_price(p)) < 1e-12
    assert abs(r1["n_c"] - game.social_optimum_continuous(p)) < 1e-12
    r0 = ri.credit_closed_forms(p, 0.0)
    assert abs(r0["n_c"] - 1.75) < 1e-12 and r0["n_dag"] == 2
    assert abs(r0["op_share"] - 0.6) < 1e-9
    # brute force with U_S = -theta [tau n^2 + c (N-n) L]
    c = 0.4
    h = ri.Hom.from_params(p, c)
    def W(n):
        return (-p.theta * (p.tau_ if hasattr(p, "tau_") else p.c_off) * n * n
                - p.theta * c * (p.N - n) * p.L_loc + n * p.phi(n))
    vals = [W(n) - W(0) for n in range(p.N + 1)]
    assert int(np.argmax(vals)) == h.n_dag
