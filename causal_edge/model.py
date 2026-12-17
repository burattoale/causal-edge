"""Utility model of the offloading game (homogeneous devices, SI units).

All devices share w (cycles), d (bits) and gamma; w is what the CPU executes, d
is what the uplink carries, so only d is divided by r. The incentive structure
depends only on A, mu and theta_prime (nu).

Code name -> paper symbol:
    c_off, L_off(n)    tau, L^off(n) = tau n    per-offloader delay (s)
    p_tx               rho                      transmit power (W)
    A_G                A_W = A + theta L^loc    social benefit (J)
    theta_prime        nu = theta tau           freshness congestion (J)
    mu + theta_prime   mu_W                     social congestion (J)
    global_qoe         U_S                      operator utility
    optimal_price      p_dagger                 "p_star" in dict keys
    node "Theta"/"UG"  Omega / U_S              in scm.py and macid.py
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Params:
    """Environment and device parameters of the one-shot game.

    Units are given next to the defaults below. kappa = zeta f_loc^2 with zeta
    the effective switched capacitance. F_S is shared equally among offloaders.
    """

    # nominal instance; gamma and theta are design parameters, not measured
    # (theta is swept in the experiments)
    N: int = 20
    d: float = 1.0e6        # 1.0 Mbit payload
    w: float = 1.0e9        # 1.0 Gcycle = 1000 cycles/bit x 1 Mbit
    gamma: float = 1.0      # J/s   (design parameter: delay-to-energy rate)
    f_loc: float = 1.0e9    # 1 GHz device CPU
    F_S: float = 10.0e9     # 10 GHz aggregate edge server
    r: float = 10.0e6       # 10 Mbit/s uplink
    kappa: float = 1.0e-10  # J/cycle = zeta * f_loc^2 with zeta = 1e-28
    p_tx: float = 0.5       # W
    theta: float = 0.5      # J/s   (design parameter: freshness weight)

    @property
    def zeta(self) -> float:
        return self.kappa / (self.f_loc ** 2)

    # primitive costs
    @property
    def L_loc(self) -> float:
        return self.w / self.f_loc

    @property
    def e_loc(self) -> float:
        return self.kappa * self.w

    @property
    def L_tx(self) -> float:
        return self.d / self.r

    @property
    def e_off(self) -> float:
        return self.p_tx * self.L_tx

    @property
    def C_loc(self) -> float:
        return self.gamma * self.L_loc + self.e_loc

    @property
    def delta_e(self) -> float:
        return self.e_loc - self.e_off

    @property
    def c_off(self) -> float:
        """Per-offloader completion time d/r + w/F_S (s).

        Uplink is round-robin and the server splits F_S, so completion time is
        n (d/r + w/F_S). Transmit energy is airtime d/r whatever the contention,
        so e_off does not scale with n.
        """
        return self.L_tx + self.w / self.F_S

    def L_off(self, n: int | float) -> float:
        """Offload latency n (d/r + w/F_S); both radio and server are contended."""
        return self.c_off * n

    # aggregates A, mu, nu
    @property
    def mu(self) -> float:
        """Marginal congestion gamma (d/r + w/F_S)."""
        return self.gamma * self.c_off

    @property
    def theta_prime(self) -> float:
        """nu = theta (d/r + w/F_S)."""
        return self.theta * self.c_off

    @property
    def A(self) -> float:
        """Standalone benefit A = gamma L_loc + (e_loc - e_off).

        The uplink does not appear: it is contended, so all of it sits in mu.
        """
        return self.gamma * self.L_loc + self.delta_e

    @property
    def A_G(self) -> float:
        """A_W = A + theta L_loc: offloading also saves the freshness lost to local execution."""
        return self.A + self.theta * self.L_loc

    # utilities
    def phi(self, n: int | float) -> float:
        """C_loc - (gamma L_off(n) + e_off) = A - mu n, n = total offloaders."""
        return self.C_loc - (self.gamma * self.L_off(n) + self.e_off)

    def device_utility(self, offload: bool, n: int, price: float = 0.0) -> float:
        """U_i of a device; n counts the tagged device iff it offloads, price is per offload."""
        if offload:
            return -(self.gamma * self.L_off(n) + self.e_off + price)
        return -self.C_loc

    def global_qoe(self, n: int) -> float:
        """Operator utility U_S = -nu n^2 + theta L_loc n - theta N L_loc.

        Freshness is charged on every stream: a local update ages by L_loc, an
        offloaded one by L_off(n). Charging only the offloaded term would bias
        the social optimum downwards.
        """
        return -self.theta * (n * self.L_off(n) + (self.N - n) * self.L_loc)

    def validate(self) -> None:
        if self.N <= 0:
            raise ValueError("N must be positive")
        if self.mu <= 0:
            raise ValueError("mu must be positive")
        if self.A <= 0:
            raise ValueError(
                "A must be positive (offloading attractive when uncongested); "
                f"got A={self.A:.4g}"
            )
