"""Runs all Causal Edge experiments: figure data, result tables, scalar summary.

python -m causal_edge.experiments (or python run_all.py from the repo root).
Writes figures/data/*.dat, results/*.csv and results/values.json.
"""
from __future__ import annotations

from .paths import PAPER_DIR
import csv
import os
from typing import Dict

import numpy as np

from .model import Params
from . import game
from . import figdata
from . import madrl
from . import scm
from . import robustness
from . import extended as extended_suite


# nominal instance: tau = 0.2 s, A = 1.05 J, mu = 0.2 J, nu = 0.1 J,
# n_star = 5, n_dagger = 3, p_dagger = 0.45 J
NOMINAL = Params(N=20, d=1.0e6, w=1.0e9, gamma=1.0, f_loc=1.0e9, F_S=10.0e9,
                 r=10.0e6, kappa=1.0e-10, p_tx=0.5, theta=0.5)

ROB_DRAWS = 400          # populations per sweep point
ROB_SIGMA_REF = 0.25     # dispersion held fixed while sweeping estimation noise
ROB_STRESS = (0.4, 0.3)  # joint stress point (dispersion, estimation noise)


def _write_csv(path: str, rows, header) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _run_robustness(p: Params, here: str) -> Dict:
    """Heterogeneity and estimation-error sweeps; writes .dat, CSV and macros."""
    datadir = os.path.join(here, PAPER_DIR, "figures", "data")
    resdir = os.path.join(here, "results")
    grid = np.linspace(0.0, 0.5, 11)

    s_het = robustness.sweep(p, grid, axis="sigma", draws=ROB_DRAWS,
                             seed=11, fixed=0.0)
    s_noi = robustness.sweep(p, grid, axis="noise", draws=ROB_DRAWS,
                             seed=12, fixed=ROB_SIGMA_REF)

    for name, s in (("rob_hetero.dat", s_het), ("rob_noise.dat", s_noi)):
        figdata._write_dat(
            os.path.join(datadir, name),
            ["x", "mean", "median", "lo", "hi", "harm"],
            np.column_stack([s["x"], s["mean"], s["median"], s["lo"], s["hi"],
                             s["harmful"]]),
        )

    sigma_s, noise_s = ROB_STRESS
    rng = np.random.default_rng(1000)
    stress = np.array([robustness.recovery_ratio(p, sigma_s, noise_s, rng)
                       for _ in range(ROB_DRAWS)])

    _write_csv(
        os.path.join(resdir, "robustness.csv"),
        [["heterogeneity" if k == 0 else "estimation_noise", f"{x:.3f}",
          f"{m:.4f}", f"{lo:.4f}", f"{h:.4f}"]
         for k, s in enumerate((s_het, s_noi))
         for x, m, lo, h in zip(s["x"], s["mean"], s["lo"], s["harmful"])],
        ["sweep", "x", "mean_recovery", "p10_recovery", "harmful_fraction"],
    )

    # exactly known homogeneous population on the random instances of validate.py:
    # the server prices from the continuous rule, R = 1 when the rounding matches n_dagger
    import validate as _v
    inst = [_v.random_params(np.random.default_rng(s)) for s in range(200)]
    r0 = np.array([robustness.recovery_ratio(q, 0.0, 0.0, np.random.default_rng(1))
                   for q in inst])

    macros = {
        "CErobinstances": len(inst),
        "CErobinstmean": f"{r0.mean():.3f}",
        "CErobinstmin": f"{r0.min():.3f}",
        "CErobdraws": ROB_DRAWS,
        "CErobsigmamax": f"{grid[-1]:.2f}",
        "CErobsigmaref": f"{ROB_SIGMA_REF:.2f}",
        "CErobhetmin": f"{s_het['mean'].min():.3f}",
        "CErobhetharm": f"{100 * s_het['harmful'].max():.1f}",
        "CErobnoisemin": f"{s_noi['mean'].min():.3f}",
        "CErobstresssigma": f"{sigma_s:.2f}",
        "CErobstressnoise": f"{noise_s:.2f}",
        "CErobstressmean": f"{stress.mean():.3f}",
        "CErobstressptenth": f"{np.percentile(stress, 10):.3f}",
        "CErobstressharm": f"{100 * np.mean(stress < 0):.1f}",
    }
    figdata.update_values(here, macros)
    return macros


def run(outroot: str | None = None, p: Params = NOMINAL,
        allow_numpy_fallback: bool = False,
        extended_stages: tuple | None = None) -> Dict:
    here = outroot or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    figdir = os.path.join(here, PAPER_DIR, "figures", "data")
    resdir = os.path.join(here, "results")
    p.validate()

    s = game.summarize(p)

    rows = [
        ("N", p.N),
        ("A", round(s["A"], 6)),
        ("mu", round(s["mu"], 6)),
        ("theta_prime", round(s["theta_prime"], 6)),
        ("n_star (selfish NE)", s["n_star"]),
        ("n_dagger (social optimum)", s["n_dagger"]),
        ("n_dagger_c (continuous)", round(game.social_optimum_continuous(p), 4)),
        ("over_offloading (n*-n_dagger)", s["over_offload"]),
        ("p_star (optimal price)", round(s["p_star"], 6)),
        ("p_star closed-form", round(game.optimal_price_closed_form(p), 6)),
        ("efficiency baseline", round(s["efficiency_baseline"], 6)),
        ("efficiency priced", round(s["efficiency_priced"], 6)),
        ("loss baseline (integer)", round(s["loss_baseline"], 6)),
        ("loss exact (continuous)", round(game.efficiency_loss_exact(p, 0.0), 6)),
        ("loss identity mu_W(n*-n_dagger_c)^2", round(game.efficiency_loss_identity(p, 0.0), 6)),
    ]
    _write_csv(os.path.join(resdir, "summary.csv"), rows, ("quantity", "value"))

    sweep_rows = []
    for th in np.linspace(0.0, 3.0, 31):
        q = Params(**{**p.__dict__, "theta": float(th)})
        sweep_rows.append((
            round(th, 4), game.social_optimum(q),
            game.nash_equilibrium(q, 0.0), round(game.optimal_price(q), 6),
            round(game.efficiency(q, 0.0), 6),
        ))
    _write_csv(os.path.join(resdir, "theta_sweep.csv"), sweep_rows,
               ("theta", "n_dagger", "n_star", "p_star", "efficiency_baseline"))

    figdata.export(p, here)

    # MARL: DQN for the figure, numpy learners as cross-check. The numpy
    # fallback is opt-in and recorded in the marldeep macro.
    try:
        import torch  # noqa: F401
        _deep = True
    except ImportError:
        _deep = False
        if not allow_numpy_fallback:
            raise RuntimeError(
                "PyTorch is not installed. Use the pinned environment "
                "(environment.yml), or pass --allow-numpy-fallback to run the "
                "numpy policy-gradient learner instead of the DQN of the paper."
            )
        print("WARNING: PyTorch not available, using the numpy "
              "policy-gradient learner instead of DQN.")
    marl = madrl.run(p, here, deep=_deep, episodes=5000, crosscheck=_deep)

    n_dag = game.social_optimum(p)
    extern = scm.causal_externality(p, max(0, n_dag - 1))
    lo, hi = game.implementing_price_interval(p)
    marl_vals = {
        "marlbase": marl["baseline_last200_mean"],
        "marlbasesd": marl["baseline_last200_sd"],
        "marlpriced": marl["priced_last200_mean"],
        "marlpricedsd": marl["priced_last200_sd"],
        "marlalgo": marl["algo"], "marldeep": int(_deep),
        "marlseeds": marl["seeds"], "marlepisodes": marl["episodes"],
        "extern": round(extern, 3), "plateaulo": round(lo, 3),
        "plateauhi": round(hi, 3), "prob": round(game.robust_price(p), 4),
    }
    if "crosscheck_algo" in marl:
        marl_vals.update({
            "marlxalgo": marl["crosscheck_algo"],
            "marlbasex": marl["crosscheck_baseline_final"],
            "marlpricedx": marl["crosscheck_priced_final"],
            "marlknife": marl["priced_last200_mean_at_p_star"],
        })
    figdata.update_values(here, marl_vals)

    rob = _run_robustness(p, here)

    ext = extended_suite.run(p, here, stages=extended_stages)

    print("=" * 66)
    print("Causal Edge: nominal instance")
    print("=" * 66)
    for k, v in rows:
        print(f"  {k:44s} {v}")
    print("-" * 66)
    print(f"  MARL ({marl['algo']}): baseline->{marl['baseline_last200_mean']}"
          f"  priced->{marl['priced_last200_mean']}  (n*={marl['n_star']}, "
          f"n_dagger={marl['n_dagger']})")
    print(f"  figure data -> {figdir}")
    print(f"  results     -> {resdir}")
    return {"summary": dict(rows), "marl": marl, "extended": ext,
            "figdir": figdir, "resdir": resdir}


if __name__ == "__main__":  # pragma: no cover
    import argparse
    ap = argparse.ArgumentParser(description="Causal Edge experiment suite")
    ap.add_argument("--allow-numpy-fallback", action="store_true",
                    help="permit the numpy MARL learner when PyTorch is absent")
    ap.add_argument("--stage", action="append",
                    choices=sorted(extended_suite.STAGES),
                    help="restrict the extended suite to these stages")
    args = ap.parse_args()
    run(allow_numpy_fallback=args.allow_numpy_fallback,
        extended_stages=tuple(args.stage) if args.stage else None)
