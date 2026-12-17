"""PyCID versions of the baseline MACID M0 and the priced MACID Mp.

Recomputes pure NE (enumpure), SPE (get_spe), interventional utilities and
r-reachability with PyCID, and cross-checks them against game.py and scm.py.
Needs the PyCID fork (see requirements.txt); run with python -m causal_edge.macid.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

try:  # optional dependency
    import pycid
    from pycid import MACID

    _HAVE_PYCID = True
except Exception:  # pragma: no cover - exercised where pycid is absent
    _HAVE_PYCID = False
    MACID = object  # type: ignore[assignment,misc]

from .model import Params

_INSTALL_HINT = (
    "pycid is required for causal_edge.macid. Use the PyCID fork\n"
    "git+https://github.com/burattoale/pycid (pgmpy>=1.1, pygambit>=16.3,\n"
    "NumPy 2, Python>=3.10), installed from the provided specification:\n"
    "    pip install -r requirements.txt\n"
    "Then verify with: python scripts/verify_env.py\n"
    "(see https://github.com/causalincentives/pycid)."
)


def _require_pycid() -> None:
    if not _HAVE_PYCID:
        raise ImportError(_INSTALL_HINT)


class CausalEdgeMACID(MACID):  # type: ignore[misc,valid-type]
    # PyCID 0.8.2 copy_without_cpds drops agents that own utilities but no
    # decision (agent 0 in M0, the designer with only UG), and the next copy
    # raises KeyError. expected_utility copies internally, so keep empty entries.

    def copy_without_cpds(self) -> "CausalEdgeMACID":
        new = type(self)()
        new.add_nodes_from(self.nodes)
        new.add_edges_from(self.edges)
        for agent in list(self.agents):
            for decision in self.agent_decisions.get(agent, []):
                new.make_decision(decision, agent)
            for utility in self.agent_utilities.get(agent, []):
                new.make_utility(utility, agent)
            new.agent_decisions.setdefault(agent, [])
            new.agent_utilities.setdefault(agent, [])
        return new


def build_baseline(p: Params, n_devices: int = 2) -> "MACID":
    """M0: devices 1..k, global QoE UG owned by agent 0, who has no decision."""
    _require_pycid()
    dev = list(range(1, n_devices + 1))
    edges: List[Tuple[str, str]] = []
    for i in dev:
        for j in dev:
            edges.append((f"D{i}", f"U{j}"))    # own (i=j) + externality (i!=j)
        edges.append((f"D{i}", "UG"))           # externality onto global QoE
    macid = CausalEdgeMACID(
        edges,
        agent_decisions={0: [], **{i: [f"D{i}"] for i in dev}},
        agent_utilities={0: ["UG"], **{i: [f"U{i}"] for i in dev}},
    )
    _add_cpds(macid, p, dev, priced=False)
    return macid


SERVER_UTILITIES = ("eq16", "welfare", "freshness")


def build_mechanism(p: Params, n_devices: int = 2,
                    prices: Optional[List[float]] = None,
                    server_utility: str = "eq16",
                    round_to: Optional[int] = None) -> "MACID":
    """Mp: agent 0 sets the price P, which is observed by the devices (Stackelberg).

    prices is the finite action set of P; by default it brackets the aligning
    price. server_utility picks the payoff of UG, see server_payoff. round_to
    rounds payoffs so that exact ties are not broken by float noise.
    """
    _require_pycid()
    from . import game

    dev = list(range(1, n_devices + 1))
    if prices is None:
        p_star = _price_for_showcase(p, n_devices)
        prices = sorted({0.0, round(max(0.0, p_star), 4)})
    edges: List[Tuple[str, str]] = []
    for i in dev:
        for j in dev:
            edges.append((f"D{i}", f"U{j}"))
        edges.append((f"D{i}", "UG"))
        edges.append(("P", f"U{i}"))            # the corrective mechanism edge
        edges.append(("P", f"D{i}"))            # the price is observed
    edges.append(("P", "UG"))
    macid = CausalEdgeMACID(
        edges,
        agent_decisions={0: ["P"], **{i: [f"D{i}"] for i in dev}},
        agent_utilities={0: ["UG"], **{i: [f"U{i}"] for i in dev}},
    )
    _add_cpds(macid, p, dev, priced=True, prices=prices,
              server_utility=server_utility, round_to=round_to)
    return macid


def showcase_optimum(p: Params, n_devices: int) -> int:
    """Social optimum of the reduced n_devices-player instance."""
    best_n, best_w = 0, float("-inf")
    for n in range(n_devices + 1):
        w = p.A_G * n - (p.mu + p.theta_prime) * n * n
        if w > best_w:
            best_n, best_w = n, w
    return best_n


def _price_for_showcase(p: Params, n_devices: int, interior: bool = True) -> float:
    """Aligning price A - mu n_dag for the reduced n_devices-player instance.

    The upper end of the implementing interval is a tie (the marginal device is
    indifferent and Lemma 1 breaks it towards offloading), but enumpure reports
    both pure equilibria. With interior=True return the midpoint of
    (A - mu (n_dag+1), A - mu n_dag] instead, where n_dag is strict and unique.
    """
    n_dag = showcase_optimum(p, n_devices)
    upper = p.A - p.mu * n_dag
    if not interior or n_dag >= n_devices:
        return upper
    return upper - 0.5 * p.mu


def _add_cpds(macid: "MACID", p: Params, dev: List[int], priced: bool,
              prices: Optional[List[float]] = None,
              server_utility: str = "eq16",
              round_to: Optional[int] = None) -> None:
    """Attach decision domains and utility callables (PyCID binds kwargs to parents).

    UG in the priced diagram: "eq16" is -theta[tau n^2 + (N-n) L_loc] + P n,
    "welfare" is sum_i U_i + U_S (the transfer P n cancels), "freshness" is U_S
    without revenue. In the baseline UG is always the freshness utility.
    """
    if server_utility not in SERVER_UTILITIES:
        raise ValueError(f"server_utility must be one of {SERVER_UTILITIES}")
    rnd = (lambda x: round(float(x), round_to)) if round_to is not None else float
    cpds: Dict[str, object] = {f"D{i}": [0, 1] for i in dev}
    if priced:
        cpds["P"] = list(prices or [0.0])

    def dev_util(idx: int):
        if priced:
            def u(P, **dec):
                n = sum(dec[f"D{j}"] for j in dev)
                return rnd(p.device_utility(offload=bool(dec[f"D{idx}"]), n=n, price=P))
        else:
            def u(**dec):
                n = sum(dec[f"D{j}"] for j in dev)
                return rnd(p.device_utility(offload=bool(dec[f"D{idx}"]), n=n))
        return u

    def qoe_util():
        if priced:
            def u(P, **dec):
                n = sum(dec[f"D{j}"] for j in dev)
                return rnd(server_payoff(p, n, P, server_utility, n_devices=len(dev)))
        else:
            def u(**dec):
                return rnd(p.global_qoe(sum(dec[f"D{j}"] for j in dev)))
        return u

    for i in dev:
        cpds[f"U{i}"] = dev_util(i)
    cpds["UG"] = qoe_util()
    macid.add_cpds(**cpds)


def server_payoff(p: Params, n: int, price: float, kind: str = "eq16",
                  n_devices: Optional[int] = None) -> float:
    """Payoff of UG in the priced diagram: freshness + P n, total welfare, or freshness alone."""
    fresh = p.global_qoe(n)
    if kind == "freshness":
        return fresh
    if kind == "eq16":
        return fresh + price * n
    if kind == "welfare":
        nd = p.N if n_devices is None else n_devices
        devices = (n * p.device_utility(True, n, price)
                   + (nd - n) * p.device_utility(False, n, price))
        return devices + fresh + price * n
    raise ValueError(f"unknown server utility {kind!r}")


# equilibria
def _pure_action(cpd, context: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """Action of a decision rule at context, or None if the rule is mixed.

    Device rules are parentless in M0 but observe P in Mp, so they must be
    evaluated at a price.
    """
    context = context or {}
    fn = getattr(cpd, "func", None) or getattr(cpd, "stochastic_function", None)
    if fn is None:
        return None
    parents = list(getattr(cpd, "cbn", None).get_parents(cpd.variable)) \
        if getattr(cpd, "cbn", None) is not None else []
    kwargs = {q: context[q] for q in parents if q in context}
    try:
        out = fn(**kwargs)
    except TypeError:
        try:
            out = fn()
        except Exception:
            return None
    except Exception:
        return None
    if isinstance(out, dict):  # a mixed rule: {outcome: probability}
        support = [o for o, prob in out.items() if prob > 0]
        return int(support[0]) if len(support) == 1 else None
    return int(out)


def _offloaders_in_profile(macid: "MACID", profile, dev: List[int],
                           context: Optional[Dict[str, Any]] = None) -> Optional[int]:
    """Number of offloaders in an equilibrium profile, with rules evaluated at context."""
    assignment = macid.policy_profile_assignment(profile)
    total = 0
    for i in dev:
        cpd = assignment.get(f"D{i}")
        if cpd is None:
            return None
        action = _pure_action(cpd, context)
        if action is None:
            return None
        total += int(action)
    return total


def _price_in_profile(macid: "MACID", profile) -> Optional[float]:
    cpd = macid.policy_profile_assignment(profile).get("P")
    if cpd is None:
        return None
    fn = getattr(cpd, "func", None)
    if fn is None:
        return None
    try:
        out = fn()
    except Exception:
        return None
    if isinstance(out, dict):
        support = [o for o, prob in out.items() if prob > 0]
        return float(support[0]) if len(support) == 1 else None
    return float(out)


def pure_equilibria(macid: "MACID", dev: List[int],
                    context: Optional[Dict[str, Any]] = None) -> List[Dict]:
    """All pure NE, each summarised by its number of offloaders."""
    _require_pycid()
    out = []
    for profile in macid.get_ne(solver="enumpure"):
        out.append({"n_offloaders": _offloaders_in_profile(macid, profile, dev, context)})
    return out


def subgame_perfect_equilibria(macid: "MACID", dev: List[int]) -> List[Dict]:
    """SPE of the priced diagram via MACID.get_spe (backward induction over the
    condensed relevance graph), with the committed price and induced response."""
    _require_pycid()
    out = []
    for profile in macid.get_spe(solver="enumpure"):
        price = _price_in_profile(macid, profile)
        ctx = {"P": price} if price is not None else None
        out.append({
            "price": price,
            "n_offloaders": _offloaders_in_profile(macid, profile, dev, ctx),
        })
    return out


# do-calculus
def interventional_utility(macid: "MACID", agent: int, do: Dict[str, object]) -> float:
    """E[sum of agent's utilities | do(...)] via the intervention argument of expected_utility.

    Decisions not in do get a uniform random policy so the query is defined.
    """
    _require_pycid()
    m = macid.copy()
    for d in m.decisions:
        if d not in do:
            m.impute_random_decision(d)
    return m.expected_utility({}, intervention=dict(do), agent=agent)


def causal_incentive_pycid(macid: "MACID", device: int, n_devices: int) -> float:
    """E[U_i | do(D_i=1), do(D_-i=0)] - E[U_i | do(D_i=0), do(D_-i=0)]; cf. scm.causal_incentive at n_other=0."""
    others = {f"D{j}": 0 for j in range(1, n_devices + 1) if j != device}
    on = interventional_utility(macid, device, {f"D{device}": 1, **others})
    off = interventional_utility(macid, device, {f"D{device}": 0, **others})
    return on - off


def causal_externality_pycid(macid: "MACID", device: int, n_devices: int) -> float:
    """Sum of interventional utility differences over all agents but device
    (other devices and agent 0); cf. scm.causal_externality."""
    others = {f"D{j}": 0 for j in range(1, n_devices + 1) if j != device}
    total = 0.0
    for agent in [0] + [j for j in range(1, n_devices + 1) if j != device]:
        on = interventional_utility(macid, agent, {f"D{device}": 1, **others})
        off = interventional_utility(macid, agent, {f"D{device}": 0, **others})
        total += on - off
    return total


# graphical criterion
def r_reachable(macid: "MACID", decision: str, node: str) -> bool:
    """r-reachability of node from decision.

    Needs a directed path from the decision to a utility the deciding agent
    owns. In M0, D_i reaches U_j and UG but owns neither: influence without
    incentive.
    """
    _require_pycid()
    return bool(macid.is_r_reachable(decision, node))


# showcase instance and closed-form references
# price grid: zero, interior of the implementing interval (0.2, 0.6], its midpoint
# 0.4, the tied upper end 0.6, and prices above it
SHOWCASE_PRICES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.1]
# coarser grid for get_spe, which enumerates 2**K pure policies per device
SHOWCASE_SPE_PRICES = [0.0, 0.4, 0.5, 0.6, 0.8]
SHOWCASE_ROUND = 9


def showcase_params(base: Optional[Params] = None) -> Params:
    """3-device showcase: r = 5 Mbit/s, F_S = 5 Gcycle/s.

    tau = 0.4 s, A = 1, mu = 0.4 so n* = 2 < N; A_W = 1.5, mu_W = 0.6 so
    n_dag = 1; implementing interval (0.2, 0.6], p_dag = 0.6.
    """
    from dataclasses import replace
    return replace(base or Params(), N=3, r=5.0e6, F_S=5.0e9)


def expected_subgame_ne(p: Params, n_devices: int, price: float,
                        tol: float = 1e-9) -> List[int]:
    """Offloader counts of all pure NE of the subgame P = price.

    Weak inequalities, no tie-break: at an exact tie two counts are admissible.
    """
    from dataclasses import replace
    from . import game
    q = replace(p, N=n_devices)
    return [n for n in range(n_devices + 1) if game.is_equilibrium(q, n, price, tol)]


def expected_spe_outcomes(p: Params, n_devices: int, prices: List[float],
                          kind: str) -> List[Tuple[float, int]]:
    """All SPE outcomes (price, n) by enumeration, independent of PyCID.

    Every selection among the admissible counts of each subgame is a possible
    follower behaviour; the server maximizes server_payoff given it.
    """
    import itertools
    sets = [expected_subgame_ne(p, n_devices, q) for q in prices]
    out = set()
    for sel in itertools.product(*sets):
        vals = [round(server_payoff(p, n, q, kind, n_devices), 9) for q, n in zip(prices, sel)]
        best = max(vals)
        for q, n, v in zip(prices, sel, vals):
            if v >= best - 1e-9:
                out.add((float(q), int(n)))
    return sorted(out)


def subgame_ne_by_price(p: Params, n_devices: int, prices: List[float],
                        round_to: Optional[int] = SHOWCASE_ROUND) -> Dict[float, List[int]]:
    """Sorted offloader counts over PyCID pure NE of the subgame P = price (one MACID per price)."""
    dev = list(range(1, n_devices + 1))
    out = {}
    for q in prices:
        m = build_mechanism(p, n_devices, prices=[float(q)], server_utility="eq16",
                            round_to=round_to)
        ns = {e["n_offloaders"] for e in pure_equilibria(m, dev, context={"P": float(q)})}
        out[float(q)] = sorted(x for x in ns if x is not None)
    return out


def spe_by_backward_induction(p: Params, n_devices: int, prices: List[float], kind: str,
                              sub_ne: Dict[float, List[int]]) -> List[Tuple[float, int]]:
    """Like expected_spe_outcomes but with follower sets from PyCID (sub_ne).

    For grids where get_spe is intractable (exponential in the number of prices).
    """
    import itertools
    sets = [sub_ne[float(q)] for q in prices]
    out = set()
    for sel in itertools.product(*sets):
        vals = [round(server_payoff(p, n, q, kind, n_devices), 9) for q, n in zip(prices, sel)]
        best = max(vals)
        for q, n, v in zip(prices, sel, vals):
            if v >= best - 1e-9:
                out.add((float(q), int(n)))
    return sorted(out)


def spe_pycid(p: Params, n_devices: int, prices: List[float], kind: str,
              round_to: Optional[int] = SHOWCASE_ROUND) -> Dict:
    """get_spe on the priced diagram; asymmetric profiles multiply the raw list, so
    report the profile count and the distinct (price, n) outcomes."""
    dev = list(range(1, n_devices + 1))
    m = build_mechanism(p, n_devices, prices=prices, server_utility=kind, round_to=round_to)
    spes = subgame_perfect_equilibria(m, dev)
    outcomes = sorted({(e["price"], e["n_offloaders"]) for e in spes})
    return {"n_profiles": len(spes), "outcomes": outcomes}


# full analysis with cross-checks
def analyze(p: Params, n_devices: int = 2,
            prices: Optional[List[float]] = None,
            spe_prices: Optional[List[float]] = None,
            round_to: Optional[int] = None,
            variants: Tuple[str, ...] = SERVER_UTILITIES) -> Dict:
    """PyCID analysis plus closed-form references.

    prices: grid for the per-price subgames; spe_prices: smaller grid for get_spe
    (default prices), run for each server utility in variants. round_to makes
    ties exact, needed to see the tie at the upper end of the interval.
    """
    _require_pycid()
    from . import game, scm

    dev = list(range(1, n_devices + 1))
    m0 = build_baseline(p, n_devices)
    showcase_price = round(max(0.0, _price_for_showcase(p, n_devices)), 4)
    if prices is None:
        prices = sorted({0.0, showcase_price})
    if spe_prices is None:
        spe_prices = prices

    ne0 = [e["n_offloaders"] for e in pure_equilibria(m0, dev)]
    sub_ne = subgame_ne_by_price(p, n_devices, prices, round_to)

    spe: Dict[str, Dict] = {}
    for kind in variants:
        try:
            direct = spe_pycid(p, n_devices, spe_prices, kind, round_to)
        except Exception as exc:  # pragma: no cover - solver-dependent
            direct = {"error": f"unavailable: {exc}"}
        sub_small = {q: sub_ne[q] for q in spe_prices if q in sub_ne} \
            if all(q in sub_ne for q in spe_prices) else subgame_ne_by_price(
                p, n_devices, spe_prices, round_to)
        spe[kind] = {
            "pycid_get_spe": direct,
            "closed_form_outcomes_spe_grid": expected_spe_outcomes(p, n_devices, spe_prices, kind),
            "pycid_backward_induction_full_grid": spe_by_backward_induction(
                p, n_devices, prices, kind, sub_ne),
            "closed_form_outcomes_full_grid": expected_spe_outcomes(p, n_devices, prices, kind),
        }

    # analytic references on the reduced instance
    from dataclasses import replace
    q = replace(p, N=n_devices)
    analytic_ne = min(n_devices, game.nash_equilibrium_closed_form(q, 0.0))
    analytic_opt = showcase_optimum(p, n_devices)
    edges0 = scm.baseline_edges(n_devices)
    edgesp = scm.mechanism_edges(n_devices)
    mp = build_mechanism(p, n_devices, prices=[0.0], round_to=round_to)

    return {
        "pycid_version": getattr(pycid, "__version__", "unknown"),
        "M0_nodes": sorted(m0.nodes),
        "M0_edges": sorted(map(tuple, m0.edges)),
        "M0_pure_ne_offloaders": sorted(x for x in ne0 if x is not None),
        "prices": [float(x) for x in prices],
        "spe_prices": [float(x) for x in spe_prices],
        "subgame_ne": {str(k): v for k, v in sub_ne.items()},
        "expected_subgame_ne": {str(float(x)): expected_subgame_ne(p, n_devices, x)
                                for x in prices},
        "spe": spe,
        "analytic_ne_offloaders_reduced": analytic_ne,
        "analytic_optimum_reduced": analytic_opt,
        "showcase_price": showcase_price,
        # do-calculus, PyCID vs scm
        "pycid_do_incentive_D1": causal_incentive_pycid(m0, 1, n_devices),
        "scm_do_incentive_D1": scm.causal_incentive(p, n_other=0),
        "pycid_do_externality_D1": causal_externality_pycid(m0, 1, n_devices),
        "scm_do_externality_D1": scm.causal_externality(p, n_other=0),
        # graphical criterion, PyCID vs scm path test. Device 1 owns U1 only,
        # so no ICI on U2 or UG; the server (owns UG) gets one on D1 via P.
        "pycid_r_reachable_D1_U1": r_reachable(m0, "D1", "U1"),
        "pycid_r_reachable_D1_U2": r_reachable(m0, "D1", "U2"),
        "pycid_r_reachable_D1_UG": r_reachable(m0, "D1", "UG"),
        "scm_ici_D1_U1": scm.admits_ici(edges0, "D1", "U1", ["U1"]),
        "scm_ici_D1_U2": scm.admits_ici(edges0, "D1", "U2", ["U1"]),
        "scm_ici_D1_UG": scm.admits_ici(edges0, "D1", "UG", ["U1"]),
        "pycid_r_reachable_P_D1": r_reachable(mp, "P", "D1"),
        "scm_ici_P_D1": scm.admits_ici(edgesp, "P", "D1", ["UG"]),
        # plain influence, present where the incentive is absent
        "scm_reach_D1_U2": scm.directed_path(edges0, "D1", "U2"),
        "scm_reach_D1_UG": scm.directed_path(edges0, "D1", "UG"),
    }


def crosscheck(report: Dict, tol: float = 1e-9) -> List[str]:
    """Mismatches between PyCID and the theory; also flags a degenerate showcase
    (n* == n_dag), where the cross-check would be vacuous."""
    issues = []
    n_star = report.get("analytic_ne_offloaders_reduced")
    n_dag = report.get("analytic_optimum_reduced")
    if n_star is not None and n_dag is not None and n_star == n_dag:
        issues.append(f"degenerate showcase: n* = n_dagger = {n_star}; the cross-check "
                      "would be vacuous (choose parameters with n* > n_dagger)")
    pairs = [
        ("pycid_do_incentive_D1", "scm_do_incentive_D1", "own interventional incentive"),
        ("pycid_do_externality_D1", "scm_do_externality_D1", "causal externality"),
    ]
    for a, b, what in pairs:
        if a in report and b in report:
            if abs(float(report[a]) - float(report[b])) > tol * max(1.0, abs(float(report[b]))):
                issues.append(
                    f"{what}: PyCID {report[a]:.6f} vs theory {report[b]:.6f}")
    graphical = [
        ("pycid_r_reachable_D1_U1", "scm_ici_D1_U1", "ICI D1 on U1"),
        ("pycid_r_reachable_D1_U2", "scm_ici_D1_U2", "ICI D1 on U2"),
        ("pycid_r_reachable_D1_UG", "scm_ici_D1_UG", "ICI D1 on UG"),
        ("pycid_r_reachable_P_D1", "scm_ici_P_D1", "ICI P on D1"),
    ]
    for a, b, what in graphical:
        if a in report and b in report and report[a] != report[b]:
            issues.append(f"{what}: PyCID {report[a]} vs theory {report[b]}")
    # strict preferences: every pure NE has n* offloaders
    ne0 = report.get("M0_pure_ne_offloaders")
    if ne0 is not None and set(ne0) != {n_star}:
        issues.append(f"baseline NE: PyCID {sorted(set(ne0))} vs theory {n_star}")
    exp = report.get("expected_subgame_ne") or {}
    for k, got in (report.get("subgame_ne") or {}).items():
        if k in exp and sorted(got) != sorted(exp[k]):
            issues.append(f"subgame P={k}: PyCID {got} vs closed form {exp[k]}")
    for kind, rec in (report.get("spe") or {}).items():
        d = rec.get("pycid_get_spe", {})
        if "error" in d:
            issues.append(f"get_spe[{kind}] failed: {d['error']}")
        else:
            got = [tuple(map(float, x)) for x in d["outcomes"]]
            want = [tuple(map(float, x)) for x in rec["closed_form_outcomes_spe_grid"]]
            if sorted(got) != sorted(want):
                issues.append(f"SPE[{kind}] get_spe {got} vs closed form {want}")
        bi = [tuple(map(float, x)) for x in rec["pycid_backward_induction_full_grid"]]
        cf = [tuple(map(float, x)) for x in rec["closed_form_outcomes_full_grid"]]
        if sorted(bi) != sorted(cf):
            issues.append(f"SPE[{kind}] backward induction {bi} vs closed form {cf}")
    # influence without incentive
    if not (report.get("scm_reach_D1_U2") and report.get("scm_reach_D1_UG")):
        issues.append("externality edges missing from the baseline diagram")
    if report.get("scm_ici_D1_U2") or report.get("scm_ici_D1_UG"):
        issues.append("device admits an ICI on a utility it does not own")
    return issues


if __name__ == "__main__":  # pragma: no cover
    if not _HAVE_PYCID:
        print(_INSTALL_HINT)
    else:
        sp = showcase_params()
        rep = analyze(sp, n_devices=3, prices=SHOWCASE_PRICES,
                      spe_prices=SHOWCASE_SPE_PRICES, round_to=SHOWCASE_ROUND)
        problems = crosscheck(rep)
        if problems:
            print("MISMATCHES between PyCID and the closed forms:")
            for msg in problems:
                print(f"  - {msg}")
        else:
            print("PyCID agrees with the closed forms and the SCM engine.")
