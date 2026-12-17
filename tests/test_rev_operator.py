"""Tests for rev_operator and macid (closed forms, heterogeneity accounting)."""
from dataclasses import replace

import numpy as np
import pytest

from causal_edge import Params, game, robustness, rev_operator as ro
from causal_edge import macid


def test_showcase_numbers():
    p = macid.showcase_params()
    assert p.N == 3 and abs(p.c_off - 0.4) < 1e-12
    assert abs(p.A - 1.0) < 1e-12 and abs(p.mu - 0.4) < 1e-12
    assert game.nash_equilibrium(p, 0.0) == 2
    assert game.social_optimum(p) == 1
    lo, hi = game.implementing_price_interval(p)
    assert abs(lo - 0.2) < 1e-12 and abs(hi - 0.6) < 1e-12
    assert macid.expected_subgame_ne(p, 3, 0.6) == [0, 1]
    assert macid.expected_subgame_ne(p, 3, 0.2) == [1, 2]
    assert macid.expected_subgame_ne(p, 3, 0.4) == [1]


def test_crosscheck_flags_degenerate_showcase():
    rep = {"analytic_ne_offloaders_reduced": 0, "analytic_optimum_reduced": 0}
    assert any("degenerate" in s for s in macid.crosscheck(rep))
    rep = {"analytic_ne_offloaders_reduced": 2, "analytic_optimum_reduced": 1}
    rep.update(scm_reach_D1_U2=True, scm_reach_D1_UG=True)
    assert not macid.crosscheck(rep)


def test_server_payoffs():
    p = macid.showcase_params()
    for n in range(4):
        for q in (0.0, 0.3, 0.6):
            f = macid.server_payoff(p, n, q, "freshness")
            assert abs(macid.server_payoff(p, n, q, "eq16") - (f + q * n)) < 1e-12
            # welfare variant is price-independent (transfer cancels)
            assert abs(macid.server_payoff(p, n, q, "welfare")
                       - macid.server_payoff(p, n, 0.0, "welfare")) < 1e-12
            assert abs(macid.server_payoff(p, n, 0.0, "welfare") - game.welfare(p, n)) < 1e-9


def test_expected_spe_eq16_tie():
    p = macid.showcase_params()
    prices = macid.SHOWCASE_PRICES
    out = macid.expected_spe_outcomes(p, 3, prices, "eq16")
    assert (0.6, 1) in out            # reached through the tie
    assert (0.5, 1) in out            # when the tied device stays local at 0.6
    assert all(n == 1 for _, n in out)


def test_homogeneous_operator_implements_optimum_at_upper_end():
    p = Params()
    th = ro.homogeneous_theory(p, step=1e-3)
    assert th["identity_US_minus_W_minus_NCloc_maxabs"] < 1e-9
    w = th["operator_tie_offloads"]
    assert w["n_op"] == th["n_dagger"] == 3
    assert abs(w["p_op"] - th["p_dagger"]) < 1e-3 + 1e-9
    assert abs(w["U_S"] - th["U_S_at_p_dagger"]) < 1e-9
    assert abs(th["device_surplus_at_p_dagger"]) < 1e-9
    # strict best responses: sup not attained, grid optimum one step below
    s = th["operator_strict"]
    assert s["n_op"] == 3 and s["p_op"] < th["p_dagger"] - 1e-9


def test_hetero_accounting_identity():
    rng = np.random.default_rng(3)
    pop = robustness.draw_population(Params(), 0.25, rng)
    for price in (0.0, 0.4, 0.9):
        S = robustness.equilibrium_set(pop, price)
        d = ro.hetero_decomposition(pop, S, price)
        assert abs(d["U_S"] + d["surplus"] - d["W"]) < 1e-9
        assert abs(d["W"] - robustness.set_welfare(pop, S)) < 1e-9
    # homogeneous limit: U_S = operator utility with revenue minus its n = 0 value
    p = Params()
    pop0 = robustness.draw_population(p, 0.0, rng)
    q = game.optimal_price(p)
    S = robustness.equilibrium_set(pop0, q)
    d = ro.hetero_decomposition(pop0, S, q)
    assert abs(d["U_S"] - (ro.operator_utility(p, len(S), q) - ro.operator_utility(p, 0, 0.0))) < 1e-9


def test_study_population_runs_and_ordering():
    rng = np.random.default_rng(5)
    pop = robustness.draw_population(Params(), 0.25, rng)
    r = ro.study_population(pop, Params(), grid=np.arange(0, 2.0, 0.01))
    assert r["operator"]["U_S"] >= r["welfare"]["U_S"] - 1e-9     # operator maximizes U_S
    assert r["welfare"]["W"] >= r["operator"]["W"] - 1e-9         # welfare price maximizes W
    assert r["welfare"]["W"] <= r["V_opt"] + 1e-9


def test_fit_growth_distinguishes_exponential():
    ns = np.arange(2, 9)
    f = ro.fit_growth(ns, 0.01 * 3.0 ** ns)
    assert f["exp_R2"] > 0.999 and f["exp_R2"] > f["power_R2"]
    g = ro.fit_growth([10, 100, 1000, 10000], 1e-6 * np.array([10, 100, 1000, 10000.0]) ** 2 * 1e3)
    assert g["power_R2"] > 0.999 and abs(g["power_exponent"] - 2) < 0.05


@pytest.mark.skipif(not macid._HAVE_PYCID, reason="pycid not installed")
def test_pycid_subgames_show_the_tie():
    p = macid.showcase_params()
    got = macid.subgame_ne_by_price(p, 3, [0.4, 0.6, 0.8])
    assert got == {0.4: [1], 0.6: [0, 1], 0.8: [0]}
