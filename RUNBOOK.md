# Runbook: reproducing every result

All commands run from the repository root, in the environment of the README.
Times are for a laptop CPU (rev_* stages: two cores).

## 1. Everything at once (about 5 minutes)

```bash
python run_all.py
```

This runs `validate.py` and every experiment.
Without PyTorch it stops with an error; `--allow-numpy-fallback` replaces the
DQN learners by the policy-gradient ones, which Section 5.3 does not describe.

## 2. Single stages

| Result in the paper | Command | Time |
|---|---|---|
| Fig. 2a-c, Sections 5.1-5.2 | `python -m causal_edge.figdata` | < 1 s |
| Fig. 3a, DQN learners | `python -m causal_edge.madrl --episodes 5000` | ~2 min |
| Fig. 4a-b, heterogeneity and estimation error | `python -c "import os; from causal_edge import experiments as e; e._run_robustness(e.NOMINAL, os.getcwd())"` | ~10 s |
| Fig. 4c-d, broadcast and link dispersion | `python -m causal_edge.extended --stage channel` | ~20 s |
| Fig. 4e-f, repeated tariff over a lossy downlink | `python -m causal_edge.extended --stage broadcast` | ~1 min |
| Fig. 5, backlogged server | `python -m causal_edge.extended --stage dynamics` | ~1-2 min |
| Fig. 3b, price search and interventional price (Section 5.3) | `python -m causal_edge.extended --stage baselines` | ~40 s |
| Tabular Q-learners (Section 5.3, Appendix A) | `python -m causal_edge.extended --stage tabular` | ~10 s |
| Learning cost and adaptation (Section 5.3) | `python -m causal_edge.extended --stage cost` | ~30 s |
| Fig. 2d, population sweep and server speed-up | `python -m causal_edge.extended --stage scale` | < 1 s |

Each stage merges its scalars into `results/values.json`, so stages can be run
in any order. Seeds are fixed in the code, and a re-run reproduces the tables
exactly (the learning-cost counts can differ by a fraction of a percent across
NumPy versions).

## 2b. Additional analyses

Each stage writes `results/revision/<stage>.json` and, where a figure needs
it, `figures/data/rev_<stage>_*.dat`.

| Result | Command | Time |
|---|---|---|
| Realized vs continuous ratio (Sec. 4.3) | `python -m causal_edge.rev_ratio` | ~5 s |
| Interventional fixed point, decomposed rule, local credit (Secs. 4.5, 5.2, 5.3) | `python -m causal_edge.rev_intervention` | ~1.5 min |
| Learning outcomes, 20 seeds, two horizons (Table 2) | `python -m causal_edge.rev_learning --seeds 20 --workers 2` | ~7 min |
| P(optimum), stale tariffs, LoRaWAN airtime, harm statistics (Sec. 5.4, Fig. 4f, Table 3) | `python -m causal_edge.rev_broadcast` | ~10 s |
| Random-access uplink (Sec. 5.4, Table 4) | `python -m causal_edge.rev_access` | ~6 min |
| Revenue-seeking operator, heterogeneity, run times (Secs. 4.5.1, 5.4, 6.2) | `python -m causal_edge.rev_operator` | ~15 min |
| PyCID cross-check, three-device instance (Sec. 4.5.1) | `python scripts/run_pycid.py` | ~30 s |

`python run_all.py --revision` runs all of them after the original pipeline.

## 3. Tests

```bash
python -m pytest tests -q
```

## 4. PyCID cross-check

```bash
pip install -r requirements.txt      # PyCID fork, pgmpy >= 1.1, pygambit >= 16.3
python scripts/verify_env.py
python scripts/run_pycid.py
```

It builds the diagrams of Fig. 1 for three devices with over-offloading
(n* = 2, n_dagger = 1, interval (0.2, 0.6] J), and recomputes with PyCID's own
solvers the pure equilibria of the baseline and of every price subgame, the
subgame-perfect equilibria for three server utilities (freshness plus revenue,
welfare, freshness only), the interventional incentive and externality, and the
r-reachability pattern, comparing them with the closed forms.
