#!/usr/bin/env python3
"""Run one or more experiments and write results/{references,results}.csv.

Examples:
    python scripts/run_experiment.py E1
    python scripts/run_experiment.py all --procs 8
    python scripts/run_experiment.py E1 --seeds 1 --grid 50 --out results/smoke
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap

_bootstrap.require("pandas")

from capcov.experiments import EXPERIMENTS, N_SEEDS
from capcov.runner import run_experiments
from capcov.simulate import SimParams


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("experiments", nargs="+",
                    help=f"any of {', '.join(EXPERIMENTS[1:])}, or 'all'")
    ap.add_argument("--seeds", type=int, default=N_SEEDS, help="runs per condition")
    ap.add_argument("--grid", type=int, default=100, help="grid cells per side")
    ap.add_argument("--procs", type=int, default=0, help="worker processes (0 = auto)")
    ap.add_argument("--law", default="centroid", choices=["centroid", "gradient"])
    ap.add_argument("--kappa", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=2000)
    ap.add_argument("--out", default=None, help="output directory (default: results/)")
    ap.add_argument("--no-resume", action="store_true",
                    help="re-run conditions already present in the output files")
    ap.add_argument("--no-trajectories", action="store_true")
    args = ap.parse_args()

    which = None if "all" in args.experiments else args.experiments

    params = SimParams(
        grid_n=args.grid,
        law=args.law,
        kappa=args.kappa,
        max_iter=args.max_iter,
        record_trajectory=not args.no_trajectories,
    )

    df_ref, df_res = run_experiments(
        which=which,
        params=params,
        n_seeds=args.seeds,
        procs=args.procs,
        results_dir=Path(args.out) if args.out else None,
        resume=not args.no_resume,
    )

    print(f"\nreferences: {len(df_ref)} rows")
    print(f"results:    {len(df_res)} rows")
    bad = df_res[~df_res["monotone"].astype(bool)]
    if len(bad):
        print(f"WARNING: cost increased in {len(bad)} run(s)")
    stalled = df_res[~df_res["converged"].astype(bool)]
    if len(stalled):
        print(f"WARNING: {len(stalled)} run(s) hit the iteration cap")
    cols = ["experiment", "team", "bc_grid", "controller", "H", "rho", "steps"]
    print(df_res[cols].groupby(["experiment", "team", "controller", "bc_grid"]).mean().round(4).to_string())


if __name__ == "__main__":
    main()
