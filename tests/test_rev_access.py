"""Tests for causal_edge.rev_access (random-access uplink)."""
import numpy as np
import pytest

from causal_edge import Params, game
from causal_edge import rev_access as ra

ALL = [ra.Access("equal"), ra.Access("aloha_opt"), ra.Access("aloha_q", 0.2),
       ra.Access("aloha_q", 0.3, 0.33), ra.Access("aloha_opt", None, 0.39)]


def test_equal_reproduces_paper_exactly():
    a = ra.Access("equal")
    p = ra.params_for(a)
    L = ra.latency_table(p, a)
    assert all(L[n] == p.L_off(n) for n in range(p.N + 1))
    r = ra.analyze(a)
    assert (r["n_star"], r["n_dag"]) == (5, 3)
    assert r["lo"] == pytest.approx(0.25) and r["hi"] == pytest.approx(0.45)
    assert r["width"] == pytest.approx(0.2)
    assert r["n_star"] == game.nash_equilibrium(p)
    assert r["n_dag"] == game.social_optimum(p)
    V = ra.welfare_table(p, L)
    for n in range(p.N + 1):
        assert V[n] == pytest.approx(game.social_value(p, n))


@pytest.mark.parametrize("a", ALL)
def test_latency_monotone_and_welfare_consistent(a):
    p = ra.params_for(a)
    L = ra.latency_table(p, a)
    assert np.all(np.diff(L) > 0)
    V = ra.welfare_table(p, L)
    for n in (0, 1, 3, 7):
        assert V[n] == pytest.approx(ra.welfare_direct(p, L, n))


@pytest.mark.parametrize("a", ALL)
def test_identity_and_interval_implements(a):
    p = ra.params_for(a)
    L = ra.latency_table(p, a)
    V = ra.welfare_table(p, L)
    phi = ra.phi_table(p, L)
    for n in range(1, p.N + 1):
        assert V[n] - V[n - 1] == pytest.approx(phi[n] + ra.externality(p, L, n))
    r = ra.analyze(a)
    if r["n_dag"] >= 1 and r["n_dag"] < p.N:
        assert r["implements_hi"] and r["implements_mid"] and r["implements_lo_open"]
        assert ra.equilibrium(p, L, r["lo"] - 1e-6) == r["n_dag"] + 1
        assert ra.equilibrium(p, L, r["hi"] + 1e-6) == r["n_dag"] - 1
        assert r["width"] == pytest.approx(p.gamma * (L[r["n_dag"] + 1] - L[r["n_dag"]]))


def test_aloha_limits():
    assert ra.success_prob_opt(1) == 1.0
    assert ra.success_prob_opt(2) == pytest.approx(0.5)
    assert ra.success_prob_opt(2000) == pytest.approx(1 / np.e, rel=1e-3)
    a = ra.Access("aloha_q", 0.2)
    assert ra.uplink_delay(a, 3, 0.1) == pytest.approx(0.1 / (0.2 * 0.8 ** 2))


@pytest.mark.parametrize("a", ALL)
def test_potential_game_and_brd_converges(a):
    p = ra.params_for(a)
    L = ra.latency_table(p, a)
    st = ra.analyze(a)
    assert ra.rosenthal_gap(p, L, 0.1, np.random.default_rng(0)) < 1e-9
    for price in (0.0, st["mid"], st["hi"]):
        b = ra.brd_stats(p, L, price, seeds=20)
        assert b["converged_frac"] == 1.0
        assert b["final_n_values"] == [ra.equilibrium(p, L, price)]


def test_noisy_delay_has_right_mean():
    a = ra.Access("aloha_q", 0.3)
    p = ra.params_for(a)
    rng = np.random.default_rng(0)
    x = ra.sample_delay(p, a, 3, rng, (200000,))
    assert x.mean() == pytest.approx(ra.loff(p, a, 3), rel=0.02)
    a = ra.Access("aloha_opt")
    x = ra.sample_delay(p, a, 4, rng, (200000,))
    assert x.mean() == pytest.approx(ra.loff(p, a, 4), rel=0.02)


def test_expected_rule_reaches_equilibrium_and_priced_optimum():
    a = ra.Access("aloha_opt", None, 0.39)
    p = ra.params_for(a)
    st = ra.analyze(a)
    run = ra.stochastic_revision(p, a, st["mid"], seeds=5, slots=60, burn_in=30,
                                 n_samples=None)
    assert np.all(run["ns"] == st["n_dag"])
    run = ra.stochastic_revision(p, a, 0.0, seeds=5, slots=60, burn_in=30, n_samples=None)
    assert np.all(run["ns"] == st["n_star"])


def test_estimation_error_zero_noise_is_exact():
    for a in ALL[:2]:
        rows = ra.estimation_error_sweep(a, [0.0], draws=5)
        st = ra.analyze(a)
        assert rows[0]["frac_n_dag"] == (1.0 if st["n_dag"] >= 1 else rows[0]["frac_n_dag"])


def test_calibration_hits_target():
    s = ra.calibrate("aloha_q", 0.2, grid=np.arange(0.3, 0.5, 0.01))
    a = ra.Access("aloha_q", 0.2, s)
    r = ra.analyze(a)
    assert (r["n_star"], r["n_dag"]) == (5, 3)
