# Causal Edge

Code and data for *Aligning Autonomous Edge Offloading via Multi-Agent Causal
Influence Diagrams* (A. Buratto). Version **1.1.0**.

Autonomous IoT devices that share an edge server offload too much, since each
weighs only its own delay. The package builds the multi-agent causal
influence diagram (MACID) of this system, derives the selfish equilibrium, the
social optimum and the corrective broadcast price in closed form, measures the
externality through interventions, and tests the price against learning
agents, heterogeneous populations, lossy LoRaWAN downlinks, random access and
a backlogged server.

## Layout

```
causal_edge/                 Python package
  paths.py                   Output locations (figures/data, results)
  model.py                   Parameters and the two-layer utility model
  game.py                    Equilibrium, optimum, price interval, efficiency,
                             best-response dynamics
  scm.py                     Structural causal model and do-calculus
  macid.py                   PyCID construction of the diagrams, equilibria, SPE
                             under three server utilities
  madrl.py                   Independent DQN (PyTorch), tabular Q and policy-gradient
                             learners
  baselines.py               Learners across informational classes, price search,
                             interventional price via admission control
  cost.py                    Learning cost, adaptation, externality estimation
  robustness.py              Heterogeneity and estimation error
  channel.py                 Imperfect broadcast, link dispersion, repeated tariff
                             over a LoRa downlink
  dynamics.py                Backlogged server
  figdata.py                 Writes figures/data and results/values.json
  experiments.py, extended.py  Stages of the main pipeline
  rev_ratio.py               Continuous vs realized over-offloading ratio,
                             operator's own price on random instances
  rev_operator.py            Revenue-seeking operator, heterogeneity, run times
  rev_intervention.py        Fixed point of the interventional price, decomposed
                             rule, local-update credit
  rev_learning.py            Learning outcomes over 20 seeds and two horizons
  rev_broadcast.py           P(optimum) vs mean recovery, stale tariffs, LoRaWAN
                             airtime and duty cycle, harm statistics
  rev_access.py              Slotted-ALOHA uplink, price interval, dynamics

validate.py                  Closed forms vs brute force over 200 random parameter sets
run_all.py                   validate.py + every experiment (--revision: also the
                             rev_* stages and the PyCID cross-check)
scripts/verify_env.py        Exercises the environment, not just the imports
scripts/run_pycid.py         PyCID cross-check of the diagrams (three devices)
scripts/run_tests.py         Test runner
tests/                       pytest suite (615 tests)
figures/data/                Tables read by the figures (.dat, space separated)
results/                     CSV tables, values.json, revision/*.json
```

## Environment

Python 3.10 to 3.13, everything from wheels:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # or: conda env create -f environment.yml
python scripts/verify_env.py
```

PyCID is installed from the fork
[burattoale/pycid](https://github.com/burattoale/pycid), which ports PyCID 0.8.2
to pgmpy >= 1.1, pygambit >= 16.3, NumPy 2 and NetworkX 3. Without it,
`requirements-core.txt` (NumPy, PyTorch, pytest) reproduces every figure and
number. Tested with Python 3.13.18, NumPy 2.5.5, PyTorch 2.15.0, pgmpy 1.1.2,
pygambit 16.7.0.

## Reproduce

```bash
python run_all.py                 # validation and all experiments (~5 min)
python run_all.py --revision      # also the rev_* analyses and PyCID (~40 min)
python -m pytest tests -q         # test suite
```

Seeds are fixed in the code, and a re-run reproduces the tables exactly; the
learning-cost and run-time measurements depend on the machine. See
`RUNBOOK.md` for single stages and run times.

## Key numbers (nominal instance, N = 20)

1 Mbit payload, 1 Gcycle task, 1 GHz device, 10 GHz server, 10 Mbit/s uplink,
0.5 W transmit power, energy per cycle 0.1 nJ; `gamma = 1 J/s` and
`theta = 0.5 J/s` are design parameters. Energies are joules per task, prices
joules per offload.

| quantity | value |
|---|---|
| per-offloader delay `tau`, private benefit `A`, congestion `mu` | 0.2 s, 1.05 J, 0.2 J |
| selfish equilibrium `n*` / continuous threshold `A/mu` | 5 / 5.25 |
| social optimum `n_dagger` / vertex `n_c` | 3 / 2.58 |
| price `p_dagger`, implementing interval | 0.45 J, (0.25, 0.45] J |
| unpriced efficiency `V(n*)/V(n_dagger)` | 0.13 |
| DQN with `p_mid`, greedy policies at `n_dagger` (20 seeds) | 17 / 20 |
| coverage thresholds `1 - n*/N`, `1 - n_dagger/N` | 0.75, 0.85 |
| LoRa multicast, 300 m, SF12, 3 repetitions: mean R, P(optimum) | 0.96, 91.5 % |
| tariff frame at SF12: airtime, 3 repetitions in a 1 % sub-band | 1.16 s, 9.6 % of the hourly budget |
| backlogged server, gap closed for `lambda >= 0.4` | 54-58 % |

## Author

Alessandro Buratto, Department of Information Engineering, University of
Florence.
