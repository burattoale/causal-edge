"""Broadcast of the tariff: reach probabilities, stale tariffs, LoRa airtime, harm.

Run with python -m causal_edge.rev_broadcast. Reuses the channel and robustness
simulations with the same random streams, so the means reproduce
figures/data/bcast_lora.dat and chan_erasure_het.dat.
"""
from __future__ import annotations

from .paths import PAPER_DIR
import json
import os
from dataclasses import replace
from math import ceil, log10

import numpy as np

from .model import Params
from . import game, channel
from . import robustness as rob

# LoRa time on air and duty cycle
LORAWAN_MAC_OVERHEAD = 13  # MHDR 1 + DevAddr 4 + FCtrl 1 + FCnt 2 + FPort 1 + MIC 4
# EU868 sub-band duty cycles (ETSI EN 300 220; LoRaWAN Regional Parameters RP002).
DUTY_CYCLE = {"868.0-868.6 (1%)": 0.01, "868.7-869.2 (0.1%)": 0.001,
              "869.4-869.65 (10%)": 0.10}


def lora_airtime(sf: int, payload_bytes: int, bw: float = 125e3, cr: int = 1,
                 crc: bool = False, implicit_header: bool = False,
                 n_preamble: int = 8, low_dr_opt: bool | None = None) -> float:
    """Time on air (s) of a LoRa frame (Semtech AN1200.13).

    payload_bytes is the whole PHY payload; cr = 1..4 for coding rate 4/5..4/8.
    Low-data-rate optimisation defaults to on when t_sym > 16 ms (SF11, SF12).
    """
    t_sym = 2.0 ** sf / bw
    de = int(t_sym > 16e-3) if low_dr_opt is None else int(low_dr_opt)
    ih, c = int(implicit_header), int(crc)
    num = 8 * payload_bytes - 4 * sf + 28 + 16 * c - 20 * ih
    n_pay = 8 + max(ceil(num / (4.0 * (sf - 2 * de))) * (cr + 4), 0)
    return (n_preamble + 4.25 + n_pay) * t_sym


def tariff_frame_bytes(app_payload: int) -> int:
    """PHY payload of a LoRaWAN data frame carrying app_payload bytes."""
    return LORAWAN_MAC_OVERHEAD + app_payload


def min_off_time(t_air: float, dc: float) -> float:
    """Silence required after one transmission, T (1/dc - 1)."""
    return t_air * (1.0 / dc - 1.0)


def budget_share(K: int, t_air: float, dc: float, period_s: float) -> float:
    """Share of the duty-cycle budget dc * period used by K frames."""
    return K * t_air / (dc * period_s)


def elapsed_for_repetitions(K: int, t_air: float, dc: float) -> float:
    """Start of frame 1 to end of frame K, each starting T/dc after the previous."""
    return (K - 1) * t_air / dc + t_air


def airtime_table(app_payloads=(2, 4), sfs=range(7, 13), K=3) -> dict:
    """Airtime and duty-cycle figures for tariff frames (LoRaWAN downlink settings)."""
    out = {}
    for app in app_payloads:
        for sf in sfs:
            t = lora_airtime(sf, tariff_frame_bytes(app))
            row = {"airtime_s": t}
            for name, dc in DUTY_CYCLE.items():
                row[name] = {
                    "min_off_s": min_off_time(t, dc),
                    "spacing_s": t / dc,
                    "elapsed_K_s": elapsed_for_repetitions(K, t, dc),
                    "share_hourly_K": budget_share(K, t, dc, 3600.0),
                    "share_daily_K": budget_share(K, t, dc, 86400.0),
                }
            out[f"app{app}_sf{sf}"] = row
    return out


def class_a_share(N: int, K: int, t_air: float, dc: float, period_s: float) -> float:
    """Class A piggyback: one unicast downlink per device and repetition."""
    return budget_share(N * K, t_air, dc, period_s)


def _homog(p: Params):
    return rob.draw_population(p, 0.0, np.random.default_rng(0))


def _outcome_table(pop, price_new: float, price_other: float):
    """(n, V) when m devices hold price_new and the rest price_other; identical devices, so only m matters."""
    N = pop.N
    tab = []
    for m in range(N + 1):
        vec = np.where(np.arange(N) < m, price_new, price_other)
        tab.append(rob.equilibrium(pop, vec))
    return np.array([t[0] for t in tab]), np.array([t[1] for t in tab])


def _stats(R: np.ndarray, n: np.ndarray, n_dag: int) -> dict:
    return {
        "p_opt": float(np.mean(n == n_dag)),
        "mean": float(R.mean()),
        "median": float(np.median(R)),
        "p10": float(np.percentile(R, 10)),
        "p_neg": float(np.mean(R < -1e-9)),
        "mean_n": float(n.mean()),
    }


def _holder_counts(received: np.ndarray) -> np.ndarray:
    """Devices that hold the tariff after each repetition (K,)."""
    return (np.cumsum(received, axis=0) > 0).sum(axis=1)


def lora_distribution(base: Params, scenarios=((300.0, 12), (400.0, 9)), K=10,
                      draws=400, seed=31) -> dict:
    """Per-k statistics of R for the LoRa multicast and its iid reference (same streams as channel.sweep_repetitions)."""
    pop = _homog(base)
    n_dag = game.social_optimum(base)
    _, v_opt = rob.social_optimum(pop)
    _, v_base = rob.equilibrium(pop, 0.0)
    price = game.optimal_price(base)
    n_tab, v_tab = _outcome_table(pop, price, 0.0)
    r_tab = (v_tab - v_base) / (v_opt - v_base)
    out = {"k": np.arange(1, K + 1), "n_dag": n_dag}
    for radius, sf in scenarios:
        tag = f"r{int(radius)}sf{sf}"
        rng = np.random.default_rng(seed)
        rx = [channel.lora_reception(rng, base.N, radius, sf, K) for _ in range(draws)]
        q1 = float(np.mean([r[0].mean() for r in rx]))
        rng = np.random.default_rng(seed + 1)
        iid = [rng.random((K, base.N)) < q1 for _ in range(draws)]
        for name, ens in (("lora", rx), ("iid", iid)):
            m = np.array([_holder_counts(r) for r in ens])          # draws x K
            R, n = r_tab[m], n_tab[m]
            cols = [_stats(R[:, k], n[:, k], n_dag) for k in range(K)]
            for key in ("p_opt", "mean", "median", "p10", "p_neg"):
                out[f"{tag}_{name}_{key}"] = np.array([c[key] for c in cols])
        out[f"{tag}_q1"] = q1
        out[f"{tag}_iid_p_opt_binom"] = np.array([
            channel.full_recovery_probability(base.N, n_dag, 1 - (1 - q1) ** k)
            for k in range(1, K + 1)])
        reached = np.array([(np.cumsum(r, axis=0)[-1] > 0).sum() for r in rx])
        out[f"{tag}_never_reached_mean"] = float(base.N - reached.mean())
        out[f"{tag}_p_more_than_ndag_never_reached"] = float(
            np.mean(base.N - reached > n_dag))
    return out


# stale tariff
STALE_SCENARIOS = {
    "w_x0.5": {"w": 0.5e9},            # adaptation experiment
    "w_x2": {"w": 2.0e9},              # price increase
    "FS_x0.5": {"F_S": 5.0e9},         # change absorbed by the plateau
    "light_task": {"d": 0.25e6, "w": 0.75e9},  # n_dag up, price slightly down
}


def stale_tariff(base: Params, changes=STALE_SCENARIOS,
                 lora=((300.0, 12), (400.0, 9)), K=10, draws=400, seed=31) -> dict:
    """Recovery after a tariff update when devices still hold the old price or none.

    At k = 0 nobody has the new price; each repetition delivers it to the devices
    it reaches (LoRa multicast with persistent shadowing, or iid losses with the
    same per-packet reception). R = (V - V_base)/(V_opt - V_base) w.r.t. the NEW
    parameters. Devices without the new price keep the old one ("stale") or
    act as if p = 0 ("none").
    """
    out = {"k": np.arange(0, K + 1)}
    info = {}
    for cname, ch in changes.items():
        new = replace(base, **ch)
        pop = _homog(new)
        n_dag = game.social_optimum(new)
        p_new, p_old = game.optimal_price(new), game.optimal_price(base)
        _, v_opt = rob.social_optimum(pop)
        n_base, v_base = rob.equilibrium(pop, 0.0)
        info[cname] = {
            "n_dag_old": game.social_optimum(base), "n_dag_new": n_dag,
            "p_old": p_old, "p_new": p_new,
            "interval_new": list(game.implementing_price_interval(new)),
            "n_star_new": n_base, "V_base_new": v_base, "V_opt_new": v_opt,
            "old_price_inside_new_interval":
                bool(game.implementing_price_interval(new)[0] < p_old
                     <= game.implementing_price_interval(new)[1] + 1e-12),
        }
        for mode, other in (("stale", p_old), ("none", 0.0)):
            n_tab, v_tab = _outcome_table(pop, p_new, other)
            r_tab = (v_tab - v_base) / (v_opt - v_base)
            info[cname][f"n_all_{mode}"] = int(n_tab[0])
            info[cname][f"R_all_{mode}"] = float(r_tab[0])
            for radius, sf in lora:
                tag = f"r{int(radius)}sf{sf}"
                rng = np.random.default_rng(seed)
                rx = [channel.lora_reception(rng, base.N, radius, sf, K)
                      for _ in range(draws)]
                q1 = float(np.mean([r[0].mean() for r in rx]))
                rng = np.random.default_rng(seed + 1)
                iid = [rng.random((K, base.N)) < q1 for _ in range(draws)]
                for name, ens in (("lora", rx), ("iid", iid)):
                    m = np.array([np.r_[0, _holder_counts(r)] for r in ens])
                    R, n = r_tab[m], n_tab[m]
                    cols = [_stats(R[:, k], n[:, k], n_dag) for k in range(K + 1)]
                    for key in ("p_opt", "mean", "median", "p10", "p_neg", "mean_n"):
                        out[f"{cname}_{tag}_{name}_{mode}_{key}"] = np.array(
                            [c[key] for c in cols])
    out["info"] = info
    return out


# harm under partial coverage
def erasure_harm(base: Params, qs=None, draws=400, seed=22, sigma=0.25,
                 noise=0.10) -> dict:
    """Per-draw R and welfare change V(priced) - V(unpriced) (J) of the chan_erasure_het sweep.

    Same stream as channel.sweep_erasure. Unpriced = largest pure equilibrium
    with all p = 0 (independent of q); priced = reached devices at the broadcast
    price, the rest at 0.
    """
    qs = np.linspace(0.0, 1.0, 21) if qs is None else np.asarray(qs)
    rng = np.random.default_rng(seed)
    res = {}
    for q in qs:
        rows = []
        for _ in range(draws):
            pop = rob.draw_population(base, sigma, rng)
            n_opt, v_opt = rob.social_optimum(pop)
            n_base, v_base = rob.equilibrium(pop, 0.0)
            price = rob.mean_field_price(pop, noise, rng)
            n_pr, v_pr = rob.equilibrium(
                pop, channel.received_prices(price, pop.N, float(q), rng))
            denom = v_opt - v_base
            R = 1.0 if abs(denom) < 1e-12 else (v_pr - v_base) / denom
            rows.append((R, v_pr - v_base, v_opt - v_base, n_base, n_pr, n_opt))
        res[float(q)] = np.array(rows)
    return res


def harm_summary(rows: np.ndarray) -> dict:
    R, dW, gap = rows[:, 0], rows[:, 1], rows[:, 2]
    neg = R < 0.0
    pct = lambda a, x: float(np.percentile(a, x))  # noqa: E731
    return {
        "draws": int(R.size), "p_neg": float(neg.mean()),
        "p_neg_strict": float(np.mean(R < -1e-9)),
        "R_mean": float(R.mean()), "R_median": float(np.median(R)),
        "R_p10": pct(R, 10), "R_p90": pct(R, 90),
        "dW_mean": float(dW.mean()), "dW_median": float(np.median(dW)),
        "dW_p5": pct(dW, 5), "dW_p10": pct(dW, 10), "dW_p90": pct(dW, 90),
        "dW_min": float(dW.min()),
        "dW_mean_given_neg": float(dW[neg].mean()) if neg.any() else 0.0,
        "dW_p10_given_neg": pct(dW[neg], 10) if neg.any() else 0.0,
        "gap_mean": float(gap.mean()),
        "p_dW_below_minus_0p1J": float(np.mean(dW < -0.1)),
        "p_dW_below_minus_0p5J": float(np.mean(dW < -0.5)),
        "p_gap_zero": float(np.mean(np.abs(gap) < 1e-12)),
        "mean_n_base": float(rows[:, 3].mean()),
        "mean_n_priced": float(rows[:, 4].mean()),
        "mean_n_opt": float(rows[:, 5].mean()),
        # harmful draws with unchanged load (misallocation)
        "p_load_unchanged_given_neg": (float(np.mean(rows[neg, 4] == rows[neg, 3]))
                                       if neg.any() else 0.0),
        # percentile bootstrap of the harmful share
        "p_neg_boot95": _boot_ci(neg),
    }


def _boot_ci(x: np.ndarray, B: int = 2000, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, (B, x.size))
    m = x[idx].mean(axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def _write(path, header, cols):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.column_stack(cols)
    with open(path, "w") as f:
        f.write(" ".join(header) + "\n")
        for row in arr:
            f.write(" ".join(f"{v:.6g}" for v in row) + "\n")


def main(here: str | None = None) -> dict:
    here = here or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base = Params()
    data = os.path.join(here, PAPER_DIR, "figures", "data")
    out: dict = {}

    A = lora_distribution(base)
    keys = ("p_opt", "mean", "median", "p10", "p_neg")
    hdr, cols = ["k"], [A["k"]]
    for tag in ("r300sf12", "r400sf9"):
        for name in ("lora", "iid"):
            for key in keys:
                hdr.append(f"{tag}_{name}_{key}")
                cols.append(A[f"{tag}_{name}_{key}"])
    _write(os.path.join(data, "rev_broadcast_lora.dat"), hdr, cols)
    out["lora"] = {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                   for k, v in A.items()}

    B = stale_tariff(base)
    info = B.pop("info")
    hdr, cols = ["k"], [B["k"]]
    for key in sorted(B):
        if key != "k" and key.endswith(("_mean", "_p_opt")):
            hdr.append(key)
            cols.append(B[key])
    _write(os.path.join(data, "rev_broadcast_stale.dat"), hdr, cols)
    out["stale"] = {"info": info,
                    "curves": {k: v.tolist() for k, v in B.items()}}

    out["airtime"] = airtime_table()
    t12 = lora_airtime(12, tariff_frame_bytes(4))
    out["class_a_N20_sf12_app4"] = {
        f"{name}": {f"T_u={tu}s": class_a_share(20, 1, t12, dc, tu)
                    for tu in (3600, 86400)}
        for name, dc in DUTY_CYCLE.items()}

    E = erasure_harm(base)
    hs = {f"{q:.2f}": harm_summary(r) for q, r in E.items()}
    out["harm"] = hs
    qs = sorted(E)
    keys = ("p_neg", "R_mean", "R_median", "R_p10", "R_p90", "dW_mean",
            "dW_median", "dW_p5", "dW_p10", "dW_min", "dW_mean_given_neg")
    _write(os.path.join(data, "rev_broadcast_harm.dat"), ["q", *keys],
           [np.array(qs)] + [np.array([hs[f"{q:.2f}"][k] for q in qs]) for k in keys])

    rdir = os.path.join(here, "results", "revision")
    os.makedirs(rdir, exist_ok=True)
    with open(os.path.join(rdir, "broadcast.json"), "w") as f:
        json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":  # pragma: no cover
    main()
    print("rev_broadcast done")
