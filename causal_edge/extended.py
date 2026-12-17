"""Runner for the extended evaluation: channel, dynamics, baselines, scale, cost.

Writes the .dat files and CSV tables and merges scalar results into
results/values.json. Stages run alone, e.g. python -m causal_edge.extended --stage dynamics.
"""
from __future__ import annotations

from .paths import PAPER_DIR
import csv
import os
from typing import Dict

import numpy as np

from .model import Params
from . import madrl
from . import game, channel, dynamics, baselines, cost
from .figdata import _write_dat, update_values


# study settings (imported by the tests)
CHAN_DRAWS = 400
CHAN_QGRID = 21
DYN_SLOTS = 1500
DYN_SEEDS = (0, 1, 2)
DYN_LAMBDAS = np.linspace(0.2, 1.0, 9)
BASE_EPISODES = 5000
BASE_SEEDS = (1, 2, 3, 4, 5)
SCALE_N = (2, 3, 4, 5, 10, 20, 50, 100, 200)
COST_N = (5, 10, 20, 50, 100)


def _write_csv(path: str, rows, header) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# imperfect broadcast and link dispersion
def run_channel(p: Params, here: str) -> Dict:
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    qs = np.linspace(0.0, 1.0, CHAN_QGRID)
    s_q = channel.sweep_erasure(p, qs, draws=CHAN_DRAWS, seed=21)
    # same sweep with heterogeneous devices
    s_qh = channel.sweep_erasure(p, qs, draws=CHAN_DRAWS, seed=22,
                                 sigma=0.25, noise=0.10)
    grid_r = np.linspace(0.0, 0.5, 11)
    s_r = channel.sweep_link_dispersion(p, grid_r, draws=CHAN_DRAWS, seed=23)

    _write_dat(os.path.join(datadir, "chan_erasure.dat"),
               ["q", "mean", "median", "lo", "hi", "harm"],
               np.column_stack([s_q["x"], s_q["mean"], s_q["median"],
                                s_q["lo"], s_q["hi"], s_q["harmful"]]))
    _write_dat(os.path.join(datadir, "chan_erasure_het.dat"),
               ["q", "mean", "median", "lo", "hi", "harm"],
               np.column_stack([s_qh["x"], s_qh["mean"], s_qh["median"],
                                s_qh["lo"], s_qh["hi"], s_qh["harmful"]]))
    _write_dat(os.path.join(datadir, "chan_rate.dat"),
               ["sigmar", "mean", "median", "lo", "hi", "harm"],
               np.column_stack([s_r["x"], s_r["mean"], s_r["median"],
                                s_r["lo"], s_r["hi"], s_r["harmful"]]))

    _write_csv(os.path.join(here, "results", "channel.csv"),
               [["erasure", f"{x:.3f}", f"{m:.4f}", f"{md:.4f}", f"{h:.4f}"]
                for x, m, md, h in zip(s_q["x"], s_q["mean"], s_q["median"],
                                       s_q["harmful"])]
               + [["rate_dispersion", f"{x:.3f}", f"{m:.4f}", f"{md:.4f}",
                   f"{h:.4f}"]
                  for x, m, md, h in zip(s_r["x"], s_r["mean"], s_r["median"],
                                         s_r["harmful"])],
               ["sweep", "x", "mean_recovery", "median_recovery",
                "harmful_fraction"])

    q_onset, q_full = channel.coverage_thresholds(p)
    # smallest swept q with median recovery >= 0.99
    reached = s_q["x"][s_q["median"] >= 0.99]
    q_emp = float(reached.min()) if reached.size else float("nan")
    i90 = int(np.argmin(np.abs(s_q["x"] - 0.9)))
    return {
        "CEchanqonset": f"{q_onset:.2f}",
        "CEchanqfull": f"{q_full:.2f}",
        "CEchanqemp": f"{q_emp:.2f}",
        "CEchanrninety": f"{s_q['mean'][i90]:.3f}",
        "CEchanrhalf": f"{s_q['mean'][int(np.argmin(np.abs(s_q['x'] - 0.5)))]:.3f}",
        "CEchandraws": CHAN_DRAWS,
        "CEchanratemin": f"{s_r['mean'].min():.3f}",
        "CEchanrateharm": f"{100 * s_r['harmful'].max():.1f}",
        "CEchanratemax": f"{grid_r[-1]:.2f}",
    }


# multi-slot queueing
def run_dynamics(p: Params, here: str) -> Dict:
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    s = dynamics.sweep_arrival_rate(p, DYN_LAMBDAS, slots=DYN_SLOTS,
                                    seeds=DYN_SEEDS, progress=True)
    # R is nan at light load (dynamics.recovery) and pgfplots cannot read nan,
    # so it goes in its own file, written only where finite
    _write_dat(os.path.join(datadir, "dyn_welfare.dat"),
               ["lam", "Vun", "Vpr", "Vb", "nun", "npr", "cap", "backlog"],
               np.column_stack([s["x"], s["V_unpriced"], s["V_priced"],
                                s["V_benchmark"], s["n_unpriced"],
                                s["n_priced"], s["best_cap"],
                                s["backlog_unpriced"]]))
    ok_r = np.isfinite(s["R"])
    _write_dat(os.path.join(datadir, "dyn_recovery.dat"),
               ["lam", "R", "Rlo", "Rhi"],
               np.column_stack([s["x"][ok_r], s["R"][ok_r],
                                s["R_lo"][ok_r], s["R_hi"][ok_r]]))
    _write_csv(os.path.join(here, "results", "dynamics.csv"),
               [[f"{x:.2f}", f"{r:.4f}", f"{vu:.4f}", f"{vp:.4f}", f"{vb:.4f}",
                 f"{nu:.2f}", f"{npx:.2f}", f"{c:.2f}", f"{b:.3f}"]
                for x, r, vu, vp, vb, nu, npx, c, b in zip(
                    s["x"], s["R"], s["V_unpriced"], s["V_priced"],
                    s["V_benchmark"], s["n_unpriced"], s["n_priced"],
                    s["best_cap"], s["backlog_unpriced"])],
               ["lambda", "R", "V_unpriced", "V_priced", "V_benchmark",
                "n_unpriced", "n_priced", "best_cap", "mean_backlog"])

    ok = np.isfinite(s["R"])
    hi_load = ok & (s["x"] >= 0.4)
    # last lambda with R < 0
    harmful = s["x"][ok & (s["R"] < 0.0)]
    lam_min = float(s["x"][hi_load].min())
    return {
        "CEdynlammin": f"{lam_min:.1f}",
        "CEdynslots": DYN_SLOTS,
        "CEdynseeds": len(DYN_SEEDS),
        "CEdyncap": dynamics.derived_capacity(p),
        "CEdynrmin": f"{s['R'][hi_load].min():.2f}",
        "CEdynrmax": f"{s['R'][hi_load].max():.2f}",
        "CEdynlamharm": (f"{harmful.max():.1f}" if harmful.size else "0.0"),
        "CEdynnun": f"{s['n_unpriced'][-1]:.1f}",
        "CEdynnpr": f"{s['n_priced'][hi_load].mean():.1f}",
        "CEdyncapstar": f"{np.median(s['best_cap']):.0f}",
        "CEdynbacklog": f"{s['backlog_unpriced'].max():.2f}",
    }


# learning baselines
def run_baselines(p: Params, here: str) -> Dict:
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    out = baselines.compare(p, episodes=BASE_EPISODES, seeds=BASE_SEEDS)
    summ, curves = out["summary"], out["curves"]

    k = 50
    stride = 20
    cols, header = None, ["episode"]
    for name in ("independent", "independent_priced", "difference", "team"):
        H = curves[name]
        sm = np.vstack([np.convolve(h, np.ones(k) / k, mode="valid")
                        for h in H])
        mean = sm.mean(axis=0)
        if cols is None:
            idx = np.arange(sm.shape[1])[::stride]
            cols = [idx]
        cols.append(mean[::stride])
        header.append(name)
    _write_dat(os.path.join(datadir, "baselines.dat"), header,
               np.column_stack(cols))

    _write_csv(os.path.join(here, "results", "baselines.csv"),
               [[name, summ[name]["target"], f"{summ[name]['settled_mean']:.2f}",
                 f"{summ[name]['settled_sd']:.2f}",
                 summ[name]["converged_seeds"],
                 f"{summ[name]['episodes_to_target']:.0f}",
                 summ[name]["requires"]]
                for name in ("independent", "independent_priced",
                             "difference", "team")],
               ["arm", "target", "settled_mean", "settled_sd",
                "converged_seeds", "episodes_to_target", "requires"])

    ps, psn = summ["price_search"], summ["price_search_noisy"]
    iv = {}
    for tag, sig, nz in (("lo", 0.0, 0.01), ("hi", 0.0, 0.25),
                         ("het", 0.25, 0.25), ("hetb", 0.5, 0.25)):
        out_iv = baselines.interventional_price(p, sigma=sig, noise=nz)
        iv[f"CEivR{tag}"] = [round(float(x), 3) for x in out_iv["R"].mean(0)]
        iv[f"CEivopt{tag}"] = [round(float(x), 3) for x in out_iv["at_opt"].mean(0)]
    iv["CEivslots"] = out_iv["slots_per_iter"]
    return {**iv,
        "CEbaseepisodes": BASE_EPISODES,
        "CEbaseseeds": len(BASE_SEEDS),
        "CEbaseind": f"{summ['independent']['settled_mean']:.2f}",
        "CEbaseindpr": f"{summ['independent_priced']['settled_mean']:.2f}",
        "CEbasediff": f"{summ['difference']['settled_mean']:.2f}",
        "CEbaseteam": f"{summ['team']['settled_mean']:.2f}",
        "CEbasediffep": f"{summ['difference']['episodes_to_target']:.0f}",
        "CEbaseteamep": f"{summ['team']['episodes_to_target']:.0f}",
        "CEbaseindep": f"{summ['independent']['episodes_to_target']:.0f}",
        "CEbasepsep": f"{ps['episodes_to_settle']}",
        "CEbasepsnoisyep": f"{psn['episodes_to_settle']}",
        "CEbasepsnoise": f"{psn['noise']:.2f}",
        "CEbasepsgrid": ps["grid"],
        "CEbasepsprice": f"{ps['selected_price']:.3f}",
        "CEbasepsepmax": f"{max(ps['settle_runs'])}",
        "CEbasepsnoisyepmed": f"{np.median(psn['settle_runs']):.0f}",
        "CEbasepsnoisyepmin": f"{min(psn['settle_runs'])}",
        "CEbasepsnoisyepmax": f"{max(psn['settle_runs'])}",
        "CEbaseindtwenty": f"{summ['independent']['settled_mean_20']:.2f}",
        "CEbaseindtwentysd": f"{summ['independent']['settled_sd_20']:.2f}",
    }


# scale
SPEEDUP = (1, 2, 5, 10, 20, 40)


def run_scale(p: Params, here: str) -> Dict:
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    rows = []
    for N in SCALE_N:
        q = Params(**{**p.__dict__, "N": int(N)})
        n_star = game.nash_equilibrium(q, 0.0)
        n_dag = game.social_optimum(q)
        rows.append([N, n_star, n_dag, game.optimal_price(q),
                     game.efficiency(q, 0.0),
                     game.efficiency(q, game.optimal_price(q))])
    arr = np.array(rows, dtype=float)
    _write_dat(os.path.join(datadir, "scale.dat"),
               ["N", "nstar", "ndag", "pstar", "effbase", "effpriced"], arr)
    _write_csv(os.path.join(here, "results", "scale.csv"),
               [[int(r[0]), int(r[1]), int(r[2]), f"{r[3]:.4f}", f"{r[4]:.4f}",
                 f"{r[5]:.4f}"] for r in arr],
               ["N", "n_star", "n_dagger", "p_star", "efficiency_baseline",
                "efficiency_priced"])
    # beyond N = A/mu n_star, n_dagger, p_star and the efficiency stop depending
    # on N; below it the equilibrium is capped by N itself
    sat = p.A / p.mu
    # speed-up: server and uplink k times faster divide tau by k, both loads grow
    # by about k and the interval width mu shrinks by k
    speed = {}
    for k in SPEEDUP:
        q = Params(**{**p.__dict__, "N": 200, "r": p.r * k, "F_S": p.F_S * k})
        lo, hi = game.implementing_price_interval(q)
        speed[f"CEspeed{k}nstar"] = int(game.nash_equilibrium(q, 0.0))
        speed[f"CEspeed{k}ndag"] = int(game.social_optimum(q))
        speed[f"CEspeed{k}eff"] = f"{game.efficiency(q, 0.0):.2f}"
        speed[f"CEspeed{k}width"] = f"{hi - lo:.2f}"
    small = arr[arr[:, 0] < sat]
    large = arr[arr[:, 0] >= sat]
    return {
        "CEscalemin": min(SCALE_N),
        "CEscalemax": max(SCALE_N),
        "CEscalesat": f"{sat:.1f}",
        "CEscaleeffmin": f"{arr[:, 4].min():.2f}",
        "CEscaleeffsmall": f"{small[0, 4]:.2f}" if small.size else "n/a",
        "CEscalensmall": f"{small[0, 1]:.0f}" if small.size else "n/a",
        "CEscaleNsmall": f"{small[0, 0]:.0f}" if small.size else "n/a",
        "CEscaleefflarge": f"{large[:, 4].max():.2f}",
        "CEscaleefflargespread": f"{large[:, 4].max() - large[:, 4].min():.3f}",
        "CEscalensat": f"{arr[-1, 1]:.0f}",
        "CEscalendagsat": f"{arr[-1, 2]:.0f}",
        "CEscaleNlarge": f"{large[0, 0]:.0f}" if large.size else "n/a",
        **speed,
    }


def run_cost(p: Params, here: str) -> Dict:
    """Closed-form price vs learning cost: scaling, transfer after a shift, estimation."""
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    sw = cost.sweep_cost(p, ns=COST_N)
    _write_dat(os.path.join(datadir, "cost_scale.dat"),
               ["N", "closed_us", "diffep", "diffint", "teamep", "teamint"],
               np.column_stack([sw["N"], sw["closed_s"] * 1e6, sw["diff_ep"],
                                sw["diff_int"], sw["team_ep"], sw["team_int"]]))

    tr = cost.transfer_study(p)
    ex = cost.externality_estimation(p, game.social_optimum(p))
    _write_dat(os.path.join(datadir, "cost_estimation.dat"),
               ["m", "relerr"],
               np.column_stack([ex["m"], ex["rms_rel_error"]]))

    _write_csv(os.path.join(here, "results", "cost.csv"),
               [[int(n), f"{c * 1e6:.1f}", f"{de:.0f}", f"{di:.0f}",
                 f"{te:.0f}", f"{ti:.0f}"]
                for n, c, de, di, te, ti in zip(
                    sw["N"], sw["closed_s"], sw["diff_ep"], sw["diff_int"],
                    sw["team_ep"], sw["team_int"])],
               ["N", "closed_form_us", "difference_episodes",
                "difference_interactions", "team_episodes",
                "team_interactions"])

    m = tr["_meta"]
    d, t, fz, cf = (tr["difference"], tr["team"], tr["frozen"],
                    tr["closed_form"])
    i20 = int(np.argmin(np.abs(sw["N"] - 20)))
    ihi = -1
    return {
        "CEcostnmax": int(sw["N"][ihi]),
        "CEcostclosedus": f"{sw['closed_s'][i20] * 1e6:.0f}",
        "CEcostclosedushi": f"{sw['closed_s'][ihi] * 1e6:.0f}",
        "CEcostdiffint": f"{sw['diff_int'][i20]:.0f}",
        "CEcostteamint": f"{sw['team_int'][i20]:.0f}",
        "CEcostdiffinthi": f"{sw['diff_int'][ihi]:.0f}",
        "CEcostteaminthi": f"{sw['team_int'][ihi]:.0f}",
        "CEcostwa": f"{m['w_before'] / 1e9:.1f}",
        "CEcostwb": f"{m['w_after'] / 1e9:.1f}",
        "CEcostndaga": m["n_dagger_before"],
        "CEcostndagb": m["n_dagger_after"],
        "CEcostpricenew": f"{cf['price_new']:.2f}",
        "CEcostdiffre": f"{d['reconverge_episodes']:.0f}",
        "CEcostdiffcold": f"{d['cold_start_settled']:.2f}",
        "CEcostteamcold": f"{t['cold_start_settled']:.2f}",
        "CEcostteamshift": f"{t['settled_after_shift']:.1f}",
        "CEcostteamseeds": t["settled_seeds"],
        "CEcostseeds": m["seeds"],
        "CEcostfrozeneff": f"{fz['efficiency']:.2f}",
        "CEcostexact": f"{ex['exact']:.2f}",
        "CEcostpeer": f"{ex['peer_term']:.2f}",
        "CEcostglob": f"{ex['global_term']:.2f}",
        # + 0.0 turns -0.0 into 0.0 (freshness credit cancels freshness congestion)
        "CEcostpeerpct": f"{100 * ex['peer_term'] / ex['exact'] + 0.0:.0f}",
        "CEcostglobpct": f"{100 * ex['global_term'] / ex['exact'] + 0.0:.0f}",
        "CEcostnoise": f"{100 * ex['noise']:.0f}",
        "CEcostmforone": f"{int(ex['m'][np.argmax(ex['rms_rel_error'] < 0.01)])}",
    }


# repeated tariff over a lossy downlink
BCAST_SCENARIOS = ((300.0, 12), (400.0, 9))
BCAST_N = (5, 10, 20, 50, 100, 200)
BCAST_LOSS = (0.1, 0.3, 0.5)


def run_broadcast(p: Params, here: str) -> Dict:
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    n_dag = game.social_optimum(p)
    rows = [[N] + [channel.repetitions_needed(N, game.social_optimum(
        Params(**{**p.__dict__, "N": int(N)})), l) for l in BCAST_LOSS]
        for N in BCAST_N]
    _write_dat(os.path.join(datadir, "bcast_reps.dat"),
               ["N"] + [f"loss{int(100 * l)}" for l in BCAST_LOSS],
               np.array(rows, dtype=float))
    s = channel.sweep_repetitions(p, BCAST_SCENARIOS)
    tags = [f"r{int(r)}sf{sf}" for r, sf in BCAST_SCENARIOS]
    cols = [s["k"]] + [s[f"{t}_{m}"] for t in tags for m in ("lora", "iid")]
    _write_dat(os.path.join(datadir, "bcast_lora.dat"),
               ["k"] + [f"{t}_{m}" for t in tags for m in ("lora", "iid")],
               np.column_stack(cols))
    out = {"CEbcastq20": f"{channel.full_recovery_probability(20, n_dag, 0.95):.2f}"}
    for t in tags:
        out[f"CEbcast{t}q1"] = f"{s[f'{t}_q1']:.2f}"
        for k in (1, 3, 10):
            out[f"CEbcast{t}lora{k}"] = f"{s[f'{t}_lora'][k - 1]:.2f}"
            out[f"CEbcast{t}iid{k}"] = f"{s[f'{t}_iid'][k - 1]:.2f}"
    for N, *ks in rows:
        out[f"CEbcastreps{int(N)}"] = ks
    return out


def run_tabular(p: Params, here: str) -> Dict:
    """Tabular Q-learners, unpriced and at the midpoint price (DQN check)."""
    seeds = (1, 2, 3, 4, 5)
    out = {}
    for tag, price in (("base", 0.0), ("priced", game.robust_price(p))):
        h, _ = madrl._train_seeds(madrl.train_tabular, p, price, 5000, seeds)
        tail = h[:, -200:].mean(axis=1)
        out[f"CEtab{tag}"] = round(float(tail.mean()), 2)
        out[f"CEtab{tag}sd"] = round(float(tail.std()), 2)
    return out


STAGES = {
    "channel": run_channel,
    "broadcast": run_broadcast,
    "dynamics": run_dynamics,
    "baselines": run_baselines,
    "scale": run_scale,
    "cost": run_cost,
    "tabular": run_tabular,
}


def run(p: Params, here: str, stages: tuple | None = None,
        verbose: bool = True) -> Dict:
    """Run the named studies (all of them by default); return their scalars."""
    stored: Dict = {}

    for label in (stages or tuple(STAGES)):
        if label not in STAGES:
            raise ValueError(f"unknown stage {label!r}; "
                             f"expected one of {sorted(STAGES)}")
        if verbose:
            print(f"  [extended] {label} ...", flush=True)
        out = STAGES[label](p, here)
        update_values(here, out)
        stored.update(out)
    return stored


if __name__ == "__main__":  # pragma: no cover
    import argparse
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="Extended evaluation suite")
    ap.add_argument("--stage", action="append", choices=sorted(STAGES),
                    help="run only this stage (repeatable); default is all")
    args = ap.parse_args()
    m = run(Params(), here, stages=tuple(args.stage) if args.stage else None)
    print("extended evaluation complete")
    for k, v in m.items():
        print(f"  {k:22s} {v}")
