"""SCM view of the one-shot game: edge sets of M0 and Mp, do-calculus utilities.

numpy only. Gives the interventional incentive and externality, the Pigouvian
price, plain reachability and the graphical ICI test (Everitt et al.). ICI is
stricter than reachability: X must lie on a path from the decision to a utility
the agent owns. Run with python -m causal_edge.scm.
"""
from __future__ import annotations

from typing import Dict, List, Set, Tuple

from .model import Params


def baseline_edges(n_devices: int) -> List[Tuple[str, str]]:
    """Edges of the baseline MACID M0."""
    dev = range(1, n_devices + 1)
    edges: List[Tuple[str, str]] = []
    for i in dev:
        edges.append(("Theta", f"U{i}"))
        for j in dev:
            edges.append((f"D{i}", f"U{j}"))   # own (j==i) and externality (j!=i)
        edges.append((f"D{i}", "UG"))          # externality onto global QoE
    edges.append(("Theta", "UG"))
    return edges


def mechanism_edges(n_devices: int) -> List[Tuple[str, str]]:
    """Edges of the priced MACID Mp: P -> U_i (mechanism) and P -> D_i (observed price)."""
    edges = baseline_edges(n_devices)
    dev = range(1, n_devices + 1)
    for i in dev:
        edges.append(("P", f"U{i}"))           # mechanism edge P -> U_i
        edges.append(("P", f"D{i}"))           # information edge P -> D_i
    edges.append(("P", "UG"))
    return edges


def directed_path(edges: List[Tuple[str, str]], src: str, dst: str) -> bool:
    adj: Dict[str, List[str]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
    seen: Set[str] = set()
    stack = [src]
    while stack:
        u = stack.pop()
        for v in adj.get(u, []):
            if v == dst:
                return True
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def admits_ici(edges: List[Tuple[str, str]], decision: str, node: str,
               owned_utilities: List[str]) -> bool:
    """Graphical ICI test: decision -> ... -> node -> ... -> U for some owned U.

    The trailing segment may be empty. Not the same as directed_path: in M0 a
    device reaches U_j and U_S but neither leads back to U_i, so there is
    influence without incentive.
    """
    if node in owned_utilities:
        return directed_path(edges, decision, node)
    if not directed_path(edges, decision, node):
        return False
    return any(directed_path(edges, node, u) for u in owned_utilities)


# do-calculus
def do_device_utility(p: Params, d: int, n_other: int, price: float = 0.0) -> float:
    """E[U_i | do(D_i = d), n_other other offloaders]; n_total = n_other + d."""
    n_total = n_other + d
    return p.device_utility(offload=bool(d), n=n_total, price=price)


def do_rest_utility(p: Params, d: int, n_other: int) -> float:
    """E[sum_{j!=i} U_j + U_S | do(D_i = d), n_other others]."""
    n_total = n_other + d
    others = n_other * p.device_utility(offload=True, n=n_total) \
        + (p.N - 1 - n_other) * p.device_utility(offload=False, n=n_total)
    return others + p.global_qoe(n_total)


def causal_incentive(p: Params, n_other: int, price: float = 0.0) -> float:
    """E[U_i | do(D_i=1)] - E[U_i | do(D_i=0)] = phi(n_other + 1) - price."""
    return do_device_utility(p, 1, n_other, price) - do_device_utility(p, 0, n_other, price)


def causal_externality(p: Params, n_other: int) -> float:
    """E[R | do(D_i=1)] - E[R | do(D_i=0)], R = sum_{j!=i} U_j + U_S.

    Closed form -mu n_other - nu (2 n_other + 1).
    """
    return do_rest_utility(p, 1, n_other) - do_rest_utility(p, 0, n_other)


def social_incentive(p: Params, n_other: int) -> float:
    """Own incentive + externality = W(n) - W(n-1) with n = n_other + 1."""
    return causal_incentive(p, n_other) + causal_externality(p, n_other)


def pigouvian_price(p: Params, n_other: int) -> float:
    """Corrective price p = -externality; at the optimal margin this is p*."""
    return -causal_externality(p, n_other)


def incentive_report(p: Params, n_devices: int = 2) -> dict:
    from . import game

    edges = baseline_edges(n_devices)
    medges = mechanism_edges(n_devices)
    n_dag = game.social_optimum(p)
    n_other_dag = max(0, n_dag - 1)

    return {
        # plain influence in M0
        "reach_D1_U1": directed_path(edges, "D1", "U1"),   # True
        "reach_D1_U2": directed_path(edges, "D1", "U2"),   # True
        "reach_D1_UG": directed_path(edges, "D1", "UG"),   # True
        # ICI of device 1, which owns only U1
        "ici_D1_U1": admits_ici(edges, "D1", "U1", ["U1"]),   # True
        "ici_D1_U2": admits_ici(edges, "D1", "U2", ["U1"]),   # False
        "ici_D1_UG": admits_ici(edges, "D1", "UG", ["U1"]),   # False
        # server owns UG
        "ici_P_UG": admits_ici(medges, "P", "UG", ["UG"]),    # True
        "ici_P_D1": admits_ici(medges, "P", "D1", ["UG"]),    # True
        "ici_P_U1": admits_ici(medges, "P", "U1", ["UG"]),    # False
        "causal_incentive": causal_incentive(p, n_other_dag),
        "causal_externality": causal_externality(p, n_other_dag),
        "social_incentive": social_incentive(p, n_other_dag),
        "pigouvian_price": pigouvian_price(p, n_other_dag),
        "p_star_closed_form": game.optimal_price_closed_form(p),
    }


if __name__ == "__main__":  # pragma: no cover
    from . import game
    p = Params()
    rep = incentive_report(p)
    print("do-calculus incentive report (nominal instance)")
    for k, v in rep.items():
        print(f"  {k:24s} {v}")
    print(f"  n_star={game.nash_equilibrium(p,0.0)}  n_dagger={game.social_optimum(p)}")
