"""Theorem checks (Props. 1-2, Theorem 1, Cor. 1) against closed forms on random parameter sets."""
import numpy as np
import pytest

from causal_edge import Params
from causal_edge import game


def random_params(rng) -> Params:
    """Non-degenerate instance in SI units (A > 0, interior regime); same ranges as validate.py.

    Units must match model.Params: with order-one w, f_loc, F_S, r and d = 1 Mbit,
    d/r ~ 1e5 s, A < 0 always and this loop never terminates at import.
    """
    while True:
        p = Params(
            N=int(rng.integers(6, 40)),
            w=float(rng.uniform(0.5e9, 4.0e9)),        # cycles
            d=float(rng.uniform(0.2e6, 4.0e6)),        # bits
            gamma=float(rng.uniform(0.5, 2.0)),        # J/s
            f_loc=float(rng.uniform(1.0e9, 3.0e9)),    # cycles/s
            F_S=float(rng.uniform(8.0e9, 32.0e9)),     # cycles/s
            r=float(rng.uniform(5.0e6, 20.0e6)),       # bit/s
            kappa=float(rng.uniform(0.2e-9, 1.0e-9)),  # J/cycle
            p_tx=float(rng.uniform(0.05, 0.4)),        # W
            theta=float(rng.uniform(0.0, 1.5)),        # J/s
        )
        if p.A > 0 and 1 <= p.A / p.mu < p.N - 1:
            return p


PARAM_SETS = [random_params(np.random.default_rng(s)) for s in range(60)]


@pytest.mark.parametrize("p", PARAM_SETS)
def test_phi_matches_A_minus_mu_n(p):
    for n in range(p.N + 1):
        assert np.isclose(p.phi(n), p.A - p.mu * n)


@pytest.mark.parametrize("p", PARAM_SETS)
def test_nash_equilibrium_closed_form(p):
    assert game.nash_equilibrium(p, 0.0) == game.nash_equilibrium_closed_form(p, 0.0)


@pytest.mark.parametrize("p", PARAM_SETS)
def test_welfare_closed_form(p):
    for n in range(p.N + 1):
        expected = (-p.N * p.C_loc - p.theta * p.N * p.L_loc
                    + p.A_G * n - (p.mu + p.theta_prime) * n * n)
        assert np.isclose(game.welfare(p, n), expected)


@pytest.mark.parametrize("p", PARAM_SETS)
def test_over_offloading(p):
    n_star = game.nash_equilibrium(p, 0.0)
    n_dag = game.social_optimum(p)
    assert n_star >= n_dag
    # over-offloading holds iff the last equilibrium offload is socially loss-making
    assert game.over_offloads(p) == (n_dag < n_star)
    if game.over_offloads(p):
        assert game.discrete_social_marginal(p, n_star) < 0.0


@pytest.mark.parametrize("p", PARAM_SETS)
def test_efficiency_loss_identity(p):
    assert np.isclose(game.efficiency_loss_exact(p, 0.0), game.efficiency_loss_identity(p, 0.0))
    assert game.efficiency_loss(p, 0.0) >= -1e-9


@pytest.mark.parametrize("p", PARAM_SETS)
def test_optimal_price_aligns(p):
    p_star = game.optimal_price(p)
    assert p_star > 0
    assert game.nash_equilibrium(p, p_star) == game.social_optimum(p)
    assert np.isclose(game.efficiency(p, p_star), 1.0)
    assert np.isclose(game.efficiency_loss(p, p_star), 0.0)


@pytest.mark.parametrize("p", PARAM_SETS)
def test_price_is_pigouvian(p):
    n_dag = game.social_optimum(p)
    # continuous price = marginal externality at the continuous optimum
    n_dag_c = game.social_optimum_continuous(p)
    assert np.isclose(game.optimal_price_closed_form(p),
                      game.marginal_externality(p, n_dag_c))
    # integer price within one mu-step of the continuous Pigouvian value
    assert abs(game.optimal_price(p) - game.optimal_price_closed_form(p)) <= p.mu + 1e-9


def test_remark2_factor_two():
    p = Params(N=40, theta=0.0, F_S=8.0, r=4.0, kappa=1.5, p_tx=0.1, gamma=1.0, w=1.0, f_loc=1.0)
    n_star = game.nash_equilibrium(p, 0.0)
    n_dag = game.social_optimum(p)
    # nu = 0: n*_c = 2 n_dag_c
    n_star_c = p.A / p.mu
    n_dag_c = p.A_G / (2 * (p.mu + p.theta_prime))
    assert np.isclose(n_star_c, 2 * n_dag_c)
    assert n_star >= n_dag


@pytest.mark.parametrize("p", PARAM_SETS[:20])
def test_best_response_converges(p):
    rng = np.random.default_rng(123)
    for _ in range(5):
        d, traj, converged = game.best_response_dynamics(p, 0.0, rng=rng)
        assert converged
        assert int(d.sum()) == game.nash_equilibrium(p, 0.0)


from causal_edge import scm


@pytest.mark.parametrize("p", PARAM_SETS)
def test_do_calculus_identities(p):
    for no in range(0, p.N):
        assert np.isclose(scm.causal_incentive(p, no), p.phi(no + 1))
        assert np.isclose(scm.causal_externality(p, no),
                          -p.mu * no - p.theta_prime * (2 * no + 1)
                          + p.theta * p.L_loc)
        # discrete vs continuous externality differ by mu_W
        assert np.isclose(game.marginal_externality(p, no + 1)
                          + scm.causal_externality(p, no),
                          p.mu + p.theta_prime)
        n = no + 1
        assert np.isclose(scm.social_incentive(p, no),
                          game.welfare(p, n) - game.welfare(p, n - 1))


def test_causal_influence_in_baseline():
    """device 1 reaches utilities it does not own"""
    e = scm.baseline_edges(2)
    assert scm.directed_path(e, "D1", "U1")
    assert scm.directed_path(e, "D1", "U2")
    assert scm.directed_path(e, "D1", "UG")
    assert not scm.directed_path(e, "D1", "Theta")


def test_graphical_ici_baseline():
    """influence without incentive: ICI on U1 only"""
    e = scm.baseline_edges(2)
    own = ["U1"]
    assert scm.admits_ici(e, "D1", "U1", own)
    assert not scm.admits_ici(e, "D1", "U2", own)
    assert not scm.admits_ici(e, "D1", "UG", own)
    assert not scm.admits_ici(e, "D1", "Theta", own)


def test_graphical_ici_mechanism():
    """server price decision admits ICI on UG and on each D_i"""
    m = scm.mechanism_edges(2)
    assert scm.admits_ici(m, "P", "UG", ["UG"])
    assert scm.admits_ici(m, "P", "D1", ["UG"])
    assert scm.admits_ici(m, "P", "D2", ["UG"])
    # U1 is a sink owned by device 1
    assert not scm.admits_ici(m, "P", "U1", ["UG"])
    assert not scm.admits_ici(m, "D1", "UG", ["U1"])


from itertools import combinations

from causal_edge import robustness as rob
from causal_edge import dynamics


def _brute_force_largest(pop, price):
    """Largest n for which some offloading set of size n is an equilibrium."""
    pv = np.broadcast_to(np.asarray(price, dtype=float), (pop.N,))
    for n in range(pop.N, -1, -1):
        for S in combinations(range(pop.N), n):
            inside = np.zeros(pop.N, bool)
            inside[list(S)] = True
            stay = np.all(pop.A[inside] - pop.mu[inside] * n - pv[inside] >= -1e-9)
            join = pop.A[~inside] - pop.mu[~inside] * (n + 1) - pv[~inside]
            if stay and np.all(join < 1e-9):
                return n
    return 0


@pytest.mark.parametrize("seed", range(40))
def test_heterogeneous_equilibrium_is_largest(seed):
    """rob.equilibrium vs brute force"""
    rng = np.random.default_rng(seed)
    base = Params(N=8)
    pop = rob.draw_population(base, 0.4, rng, sigma_r=0.2)
    for price in (0.0, float(rng.uniform(0.0, 0.6)), rng.uniform(0.0, 0.6, 8)):
        n, v = rob.equilibrium(pop, price)
        assert n == _brute_force_largest(pop, price)
        assert v <= rob.social_optimum(pop)[1] + 1e-12


def test_queue_charges_the_summed_age():
    """server charges theta times the age summed over N streams"""
    p = Params()
    v, run = dynamics.evaluate(p, price=0.0, lam=0.5, slots=300, seed=3)
    ref = dynamics._reference(p, 0.5, 300, dynamics.derived_capacity(p), 3)
    T = dynamics._slot_seconds(p, dynamics.derived_capacity(p))
    expected = ((run.layer1 - ref.layer1)
                - p.theta * T * p.N * (run.mean_aoi - ref.mean_aoi))
    assert np.isclose(v, expected)



def test_repeated_tariff_requirements():
    """coverage formula and repetitions for iid losses"""
    from math import comb
    from causal_edge import channel
    q = 0.9
    exact = sum(comb(20, k) * 0.1 ** k * 0.9 ** (20 - k) for k in range(4))
    assert np.isclose(channel.full_recovery_probability(20, 3, q), exact)
    k = channel.repetitions_needed(20, 3, 0.3)
    assert channel.full_recovery_probability(20, 3, 1 - 0.3 ** k) >= 0.95
    assert channel.full_recovery_probability(20, 3, 1 - 0.3 ** (k - 1)) < 0.95


if __name__ == "__main__":
    import sys
    sys.exit(pytest.main([__file__, "-q"]))


def _general_equilibria(A, gamma, L, N, p):
    """all equilibrium loads n for latency L(n)"""
    out = []
    for n in range(N + 1):
        stay = n == 0 or A - gamma * L(n) - p >= 0          # offloaders keep offloading
        out_ = n == N or A - gamma * L(n + 1) - p < 0        # locals do not join
        if stay and out_:
            out.append(n)
    return out


@pytest.mark.parametrize("seed", range(20))
def test_general_latency_interval(seed):
    # nondecreasing latency keeps the threshold equilibrium and the implementing interval
    rng = np.random.default_rng(seed)
    N, gamma = 30, 1.0
    tau, c = rng.uniform(0.05, 0.3), rng.uniform(0.0, 0.2)
    L = lambda n: tau * n * (1.0 + c * (n - 1))             # superlinear contention
    A = rng.uniform(0.5, 3.0)
    for p in np.linspace(0.0, A, 41):
        eq = _general_equilibria(A, gamma, L, N, p)
        n_thr = max([n for n in range(N + 1) if n == 0 or A - gamma * L(n) - p >= 0])
        assert eq == [n_thr]
    for target in range(1, N):
        lo, hi = A - gamma * L(target + 1), A - gamma * L(target)
        if hi <= 0:
            break
        for p in (hi, 0.5 * (lo + hi)):
            if p >= 0:
                assert _general_equilibria(A, gamma, L, N, p) == [target]


def test_tabular_learners_reproduce_failure_and_repair():
    from causal_edge import madrl
    p = Params()
    h0, _ = madrl.train_tabular(p, 0.0, episodes=3000, seed=1)
    h1, _ = madrl.train_tabular(p, game.robust_price(p), episodes=3000, seed=1)
    assert h0[-200:].mean() > game.social_optimum(p) + 0.8
    assert abs(h1[-200:].mean() - game.social_optimum(p)) < 0.8
