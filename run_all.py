#!/usr/bin/env python3
"""Run validation, experiments (figures and CSV tables) and, with --revision, the extra stages.

    python run_all.py

Needs numpy and torch (plus requirements.txt for the PyCID cross-check).
"""
import argparse
import os
import sys

import validate
from causal_edge import experiments


# extra stages, run as python -m causal_edge.<stage>; see RUNBOOK.md
REVISION_STAGES = ("rev_ratio", "rev_intervention", "rev_broadcast", "rev_learning",
                   "rev_access", "rev_operator")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--allow-numpy-fallback", action="store_true",
                    help="use the numpy policy-gradient learner if PyTorch is "
                         "missing (otherwise that is an error, since the paper "
                         "reports the DQN run)")
    ap.add_argument("--revision", action="store_true",
                    help="also run the rev_* analyses and the PyCID check "
                         "(results/revision/, figures/data/rev_*.dat), about 35 min on two cores")
    args = ap.parse_args(argv)

    rc = validate.main()
    if rc != 0:
        return rc
    print()
    experiments.run(allow_numpy_fallback=args.allow_numpy_fallback)

    if args.revision:
        import subprocess
        for stage in REVISION_STAGES:
            print(f"\n  [revision] {stage} ...")
            rc = subprocess.call([sys.executable, "-m", f"causal_edge.{stage}"],
                                 cwd=os.path.dirname(os.path.abspath(__file__)))
            if rc != 0:
                print(f"revision stage {stage} failed")
                return rc
        rc = subprocess.call([sys.executable, os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "scripts", "run_pycid.py")])
        if rc != 0:
            print("PyCID cross-check failed (needs requirements.txt)")
            return rc

    print()
    print("All data regenerated in results/ and figures/data/.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
