"""Extra runs requested in peer review (warm start, E6 at intermediate overlap, grid check).

Writes results/review_checks.csv. Not part of the main pipeline.
"""
import sys
from dataclasses import replace
from pathlib import Path
from multiprocessing import Pool

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from capcov import experiments as ex                      # noqa: E402
from capcov.runner import run_one, _grid, _densities, build_team, paired_references, WEIGHTS  # noqa: E402
from capcov.simulate import SimParams, initial_positions, run_episode  # noqa: E402
from capcov.teams import homogeneous, make_team            # noqa: E402
from capcov.metrics import summarize                      # noqa: E402

SEEDS = range(10)
SHARED = ("4+4+2", "2+2+4", "0+0+6")


def warm(args):
    cond, seed = args
    params = SimParams()
    grid = _grid(params.grid_n)
    dens = _densities(cond["family"], cond["sigma"], cond["d"], params.grid_n)
    team = make_team(*cond["counts"])
    start = initial_positions(len(team), seed, "home")
    # Allocate-then-cover with the balanced split, from the same start.
    base = build_team({**cond, "controller": "baseline", "baseline_assign": None})
    pos = np.zeros((len(team), 2))
    for k in base.active_capabilities():
        idx = base.carriers(k)
        r = run_episode(homogeneous(len(idx), k), {k: dens[k]}, {k: 1.0}, params,
                        seed=seed, grid=grid, positions=start[idx])
        pos[idx] = r.positions
    # Joint controller warm-started from the baseline's final configuration.
    res = run_episode(team, dens, WEIGHTS, params, seed=seed, grid=grid, positions=pos)
    row = summarize(grid, dens, team, res, WEIGHTS, params.sensing_radius)
    refs = paired_references(cond, seed, params, grid, dens)
    row["rho"] = sum(WEIGHTS[k] * row[f"H_{k}"] for k in refs) / sum(WEIGHTS[k] * refs[k] for k in refs)
    row.update(check="warm", team=cond["team"], bc_target=cond["bc_target"], seed=seed, grid_n=100)
    return row


def plain(args):
    cond, seed, grid_n, tag = args
    row = run_one(cond, seed, SimParams(grid_n=grid_n))
    row.update(check=tag)
    return row


def main():
    e1 = [c for c in ex.e1() if c["team"] in SHARED]
    jobs_w = [(c, s) for c in e1 for s in SEEDS]
    # E6 at the three intermediate overlaps.
    e6 = [ex._condition("E6", "fixed_budget", c, cfg, bc, start="uniform")
          for bc, cfg in ex.overlap_configs() if bc in (0.25, 0.5, 0.75)
          for c in ex.FIXED_BUDGET_TEAMS] if hasattr(ex, "FIXED_BUDGET_TEAMS") else None
    if e6 is None:
        e6 = [dict(c, start="uniform", experiment="E6") for c in ex.e1() if c["bc_target"] in (0.25, 0.5, 0.75)]
    jobs_p = [(c, s, 100, "e6_mid") for c in e6 for s in SEEDS]
    # Grid check: E1 fully and partly shared teams at three overlaps, three resolutions.
    gc = [c for c in ex.e1() if c["team"] in ("2+2+4", "0+0+6") and c["bc_target"] in (0.001, 0.5, 1.0)]
    jobs_p += [(c, s, g, f"grid{g}") for c in gc for s in SEEDS for g in (50, 150)]
    with Pool(2) as p:
        rows = p.map(warm, jobs_w) + p.map(plain, jobs_p)
    out = Path(__file__).resolve().parents[1] / "results" / "review_checks.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out, len(rows))


if __name__ == "__main__":
    main()
