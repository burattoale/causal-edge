#!/usr/bin/env python3
"""Numerical checks of the theorems with plain asserts (numpy only, no pytest).

Mirrors tests/test_causal_edge.py. Run: python validate.py; exits non-zero on failure.
"""
from __future__ import annotations

import sys

import numpy as np

from causal_edge import Params
from causal_edge import game
from causal_edge import scm


def random_params(rng) -> Params:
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


def main() -> int:
    rng0 = np.random.default_rng(0)
    P = [random_params(np.random.default_rng(s)) for s in range(200)]
    n_checks = 0
    results = []

    def check(name, cond):
        nonlocal n_checks
        n_checks += 1
        if not cond:
            results.append((name, False))
            raise AssertionError(f"FAILED: {name}")
        return True

    # phi(n) = A - mu n
    for p in P:
        for n in range(p.N + 1):
            assert np.isclose(p.phi(n), p.A - p.mu * n)
    results.append(("phi(n) = A - mu*n  (Eq. 5)", True))

    # equilibrium brute force == closed form
    for p in P:
        check("nash", game.nash_equilibrium(p, 0.0) == game.nash_equilibrium_closed_form(p, 0.0))
    results.append(("Nash equilibrium n* = min{N, floor(A/mu)}  (Prop. 1)", True))

    # welfare closed form
    for p in P:
        for n in range(p.N + 1):
            expected = (-p.N * p.C_loc - p.theta * p.N * p.L_loc
                        + p.A_G * n - (p.mu + p.theta_prime) * n * n)
            assert np.isclose(game.welfare(p, n), expected)
    results.append(("Welfare W(n) closed form  (Eq. 7)", True))

    # n_dagger < n* iff the last equilibrium offload is socially loss-making
    for p in P:
        n_star = game.nash_equilibrium(p, 0.0)
        n_dag = game.social_optimum(p)
        assert game.over_offloads(p) == (n_dag < n_star)
    results.append(("Prop. 2: n_dagger < n* iff W(n*)-W(n*-1) < 0  (exact iff)", True))

    # phi(n) + X(n) = W(n) - W(n-1)
    for p in P:
        for n in range(1, p.N + 1):
            lhs = p.phi(n) + scm.causal_externality(p, n - 1)
            assert np.isclose(lhs, game.discrete_social_marginal(p, n))
            assert np.isclose(lhs, game.welfare(p, n) - game.welfare(p, n - 1))
    results.append(("phi(n) + X(n) = W(n) - W(n-1)  (Eq. 15 identity)", True))

    # discrete vs continuous externality differ by the forward-difference term mu_W
    for p in P:
        for n in range(1, p.N + 1):
            disc = -scm.causal_externality(p, n - 1)
            cont = game.marginal_externality(p, n)
            assert np.isclose(cont - disc, p.mu + p.theta_prime)
    results.append(("-X(n) = marginal_externality(n) - mu_W  (Cor. 1)", True))

    # transfer goes to the operator, so W is invariant under pricing
    for p in P:
        ps = game.optimal_price(p)
        for n in range(p.N + 1):
            priced = (n * p.device_utility(offload=True, n=n, price=ps)
                      + (p.N - n) * p.device_utility(offload=False, n=n)
                      + p.global_qoe(n) + ps * n)
            assert np.isclose(priced, game.welfare(p, n))
    results.append(("Transfer neutrality: W unchanged when revenue is credited", True))

    # exact efficiency-loss identity (against the continuous optimum)
    for p in P:
        assert np.isclose(game.efficiency_loss_exact(p, 0.0), game.efficiency_loss_identity(p, 0.0))
        assert game.efficiency_loss(p, 0.0) >= -1e-9
    results.append(("Loss = mu_W*(n*-n_dagger_c)^2 exact  (continuous counterpart of Eq. 12)", True))

    # optimal price aligns
    for p in P:
        ps = game.optimal_price(p)
        assert ps > 0
        assert game.nash_equilibrium(p, ps) == game.social_optimum(p)
        assert np.isclose(game.efficiency(p, ps), 1.0)
        assert np.isclose(game.efficiency_loss(p, ps), 0.0)
    results.append(("Theorem 1: p* -> n_dagger, efficiency 1, PoA = 1", True))

    # Pigouvian: continuous price = marginal externality at the continuous optimum
    for p in P:
        n_c = game.social_optimum_continuous(p)
        assert np.isclose(game.optimal_price_closed_form(p),
                          game.marginal_externality(p, n_c))
        assert abs(game.optimal_price(p) - game.optimal_price_closed_form(p)) <= p.mu + 1e-9
    results.append(("Corollary 1: p*_c = marginal externality at n_dagger_c", True))

    # with Delta e >= 0, A/mu >= 2 n_dagger_c
    for p in P:
        if p.delta_e >= 0:
            n_c = game.social_optimum_continuous(p)
            check("A/mu >= 2 n_dagger_c", p.A / p.mu >= 2 * n_c - 1e-12)
    results.append(("Section 4.3: A/mu >= 2 n_dagger_c whenever Delta e >= 0", True))

    for p in P[:40]:
        rng = np.random.default_rng(7)
        for _ in range(5):
            d, traj, conv = game.best_response_dynamics(p, 0.0, rng=rng)
            assert conv
            assert int(d.sum()) == game.nash_equilibrium(p, 0.0)
    results.append(("Best-response dynamics converge to n*  (agent-level)", True))

    # n_dagger is the nearest integer to the vertex and may exceed it;
    # regression guard for A=2.0, mu=0.1, nu=0.005 (n_dagger_c=9.52, n_dagger=10)
    for p in P:
        n_dag = game.social_optimum(p)
        n_c = game.social_optimum_continuous(p)
        if 0 < n_c < p.N:
            assert abs(n_dag - n_c) <= 0.5 + 1e-9, (n_dag, n_c)
    _over = [p for p in P
             if game.social_optimum(p) > game.social_optimum_continuous(p)]
    results.append((
        f"n_dagger is nearest integer to vertex; exceeds it in {len(_over)}/"
        f"{len(P)} sets (directional claim correctly avoided)", True))

    # interventional identities and graphical ICI
    for p in P:
        for no in range(0, p.N):
            assert np.isclose(scm.causal_incentive(p, no), p.phi(no + 1))
            assert np.isclose(scm.causal_externality(p, no),
                              -p.mu * no - p.theta_prime * (2 * no + 1)
                              + p.theta * p.L_loc)
            n = no + 1
            assert np.isclose(scm.social_incentive(p, no),
                              game.welfare(p, n) - game.welfare(p, n - 1))
    e = scm.baseline_edges(2)
    m = scm.mechanism_edges(2)
    # externality edges present in the baseline
    assert scm.directed_path(e, "D1", "U2") and scm.directed_path(e, "D1", "UG")
    # device 1 owns U1 only: ICI on U1, none on U2 or UG (influence without incentive)
    assert scm.admits_ici(e, "D1", "U1", ["U1"])
    assert not scm.admits_ici(e, "D1", "U2", ["U1"])
    assert not scm.admits_ici(e, "D1", "UG", ["U1"])
    assert not scm.admits_ici(e, "D1", "Theta", ["U1"])  # no path decision -> chance
    # server owns UG; its ICI reaches device decisions via P -> D_i
    assert scm.admits_ici(m, "P", "UG", ["UG"])
    assert scm.admits_ici(m, "P", "D1", ["UG"])
    results.append(
        ("do-calculus: E[U|do], causal externality, ICI criterion", True))

    # at sigma = 0 the heterogeneous code must reproduce the homogeneous game exactly
    from causal_edge import robustness as rb

    for p in P[:50]:
        pop = rb.draw_population(p, 0.0, np.random.default_rng(0))
        n_eq, _ = rb.equilibrium(pop, 0.0)
        n_opt, _ = rb.social_optimum(pop)
        check("robustness reduces to the homogeneous equilibrium at sigma=0",
              n_eq == game.nash_equilibrium(p, 0.0))
        check("robustness reduces to the homogeneous optimum at sigma=0",
              n_opt == game.social_optimum(p))
    results.append(
        ("robustness: exact reduction to the homogeneous game at sigma=0", True))

    # at sigma = 0 the means are exact: price never worse than no price, exact on NOMINAL
    r0 = np.array([rb.recovery_ratio(p, 0.0, 0.0, np.random.default_rng(1))
                   for p in P])
    check("mean-field price is never harmful at sigma=0", bool((r0 >= 0.0).all()))
    check("mean-field price recovers most of the gap at sigma=0",
          bool(r0.mean() > 0.95))
    from causal_edge.experiments import NOMINAL
    check("mean-field price is exact on the nominal instance",
          abs(rb.recovery_ratio(NOMINAL, 0.0, 0.0, np.random.default_rng(1)) - 1.0) < 1e-9)
    results.append(
        (f"robustness: mean-field price never harmful, mean recovery "
         f"{r0.mean():.3f} at sigma=0", True))

    print("=" * 68)
    print(f"Causal Edge: validation on {len(P)} random parameter sets")
    print("=" * 68)
    for name, ok in results:
        print(f"  [{'PASS' if ok else 'FAIL'}]  {name}")
    print("-" * 68)
    print(f"  All checks passed over {len(P)} parameter sets.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
