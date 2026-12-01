"""Execute experiment conditions in parallel and write tidy result tables.

Two output files live in ``results/``:

``references.csv``
    One row per (reference condition, seed) from E0: a standalone homogeneous team of n
    robots covering one density alone. This is the validation experiment of Section 5.1
    and the source of the reference costs reported in Table 3.

A note on how the coupling penalty is actually computed. The denominator is *not* taken
from ``references.csv``. A standalone reference run draws its own start positions, so it
settles into a different local minimum than the team's carriers do, and that difference
leaks into the penalty as noise -- enough that the disjoint 6+6+0 team, which is its own
reference by construction, scores anywhere from 0.96 to 1.10 instead of exactly 1.

So each run computes its own *paired* reference: the n_k robots carrying capability k are
re-simulated covering density k alone, from the very same start positions they had in the
team. Initial-condition variance then cancels exactly, the comparison is paired rather
than unpaired, and the 6+6+0 team scores exactly 1.0 -- which doubles as a strong
built-in check that the joint controller is wired up correctly.

``results.csv``
    One row per (team condition, seed) for E1-E7, with every sweep parameter, every
    metric of Section 4.2, and the grid-computed BC.

Both are resumable: a condition already present in the file is skipped, so an
interrupted sweep can be restarted and a single experiment can be re-run in place.
Every run is fully determined by its seed, so results are reproducible.

Trajectories are bulky and only a handful of figures need them, so they are saved as
individual ``.npz`` files only for the conditions listed in ``wants_trajectory``.
"""

from __future__ import annotations

import os
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .densities import DensityConfig, bhattacharyya
from .experiments import N_SEEDS, WEIGHTS, all_conditions, reference_key
from .grid import Grid
from .metrics import summarize
from .simulate import SimParams, initial_positions, run_episode
from .teams import allocate_then_cover, homogeneous, make_team

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
TRAJ_DIR = RESULTS_DIR / "trajectories"

# Identity of a condition for resume/dedup purposes.
ID_COLS = [
    "experiment", "sweep", "team", "controller", "baseline_assign",
    "family", "sigma", "d", "start", "seed",
]

# Figure 4 shows a 3x3 grid of final configurations; Figure 10a one family 2 map.
FIG4_TEAMS = ("6+6+0", "2+2+4", "0+0+6")
FIG4_BCS = (0.001, 0.5, 1.0)


@lru_cache(maxsize=None)
def _grid(n: int) -> Grid:
    return Grid(n)


@lru_cache(maxsize=None)
def _densities(family: int, sigma: float, d: float, grid_n: int) -> dict[str, np.ndarray]:
    """Per-process density cache; rebuilding is cheap but this makes it free."""
    return DensityConfig(family=family, sigma=sigma, d=d).build(_grid(grid_n))


@lru_cache(maxsize=None)
def _bc_grid(family: int, sigma: float, d: float, grid_n: int) -> float:
    dens = _densities(family, sigma, d, grid_n)
    return bhattacharyya(dens["A"], dens["B"], _grid(grid_n))


def wants_trajectory(cond: dict) -> bool:
    """Whether this condition feeds a figure that draws robot paths."""
    if cond.get("kind") != "team" or cond["controller"] != "joint":
        return False
    if cond["experiment"] == "E1":
        return cond["team"] in FIG4_TEAMS and cond["bc_target"] in FIG4_BCS
    if cond["experiment"] == "E7":
        return cond["team"] == "2+2+4" and cond["sigma"] == 0.10
    return False


def build_team(cond: dict):
    """The team actually simulated, applying the E5 baseline reduction if needed."""
    team = make_team(*cond["counts"])
    if cond["controller"] == "baseline":
        return allocate_then_cover(team, assign_to=cond.get("baseline_assign"))
    return team


def paired_references(
    cond: dict,
    seed: int,
    params: SimParams,
    grid: Grid,
    dens: dict[str, np.ndarray],
) -> dict[str, float]:
    """Reference cost per capability, from the team's own start positions.

    For capability k, the n_k robots of the *joint* team that carry k are re-simulated
    covering density k alone with the homogeneous controller, starting exactly where
    they started in the team. Both the joint controller and the E5 baseline are scored
    against this same denominator, so the baseline's discarded second sensor shows up
    as a penalty rather than being quietly forgiven.
    """
    joint = make_team(*cond["counts"])
    start = initial_positions(len(joint), seed, cond["start"])
    return reference_costs(joint, start, dens, params, grid, seed=seed)


def reference_costs(
    team,
    start: np.ndarray,
    densities: dict[str, np.ndarray],
    params: SimParams,
    grid: Grid,
    seed: int = 0,
) -> dict[str, float]:
    """Reference cost per capability, given the team's actual start positions.

    Split out of ``paired_references`` so that a team whose robots were placed by hand
    -- dragged in the interactive app, say -- can be scored against the same reference
    the experiments use. Taking ``start`` explicitly rather than deriving it from a
    seed is the whole difference; one implementation keeps the live penalty identical
    to the reported one.
    """
    out: dict[str, float] = {}
    for k in team.active_capabilities():
        idx = team.carriers(k)
        res = run_episode(
            homogeneous(len(idx), k), {k: densities[k]}, {k: 1.0},
            replace(params, record_trajectory=False), seed=seed, grid=grid,
            positions=start[idx],
        )
        out[k] = float(res.parts[k].cost)
    return out


def run_one(cond: dict, seed: int, params: SimParams) -> dict[str, Any]:
    """Simulate one (condition, seed) and return a flat results row.

    The E5 baseline covers each capability independently, so it is run as one episode
    per capability and the per-capability costs are combined afterwards. This is what
    makes it a genuine allocate-then-cover baseline rather than a joint controller on
    a degraded team: neither sub-team sees the other's density.
    """
    # The condition owns the start mode (E6 deploys from uniformly random positions
    # rather than the home base), so fold it into params before anything samples.
    params = replace(params, start=cond["start"])
    grid = _grid(params.grid_n)
    dens = _densities(cond["family"], cond["sigma"], cond["d"], params.grid_n)
    team = build_team(cond)
    record = params.record_trajectory

    if cond["controller"] == "baseline":
        # Independent single-capability deployments, then recombine.
        # Start each sub-team exactly where those robots started in the joint team, so
        # joint-vs-baseline is a paired comparison and start-position variance cancels.
        start = initial_positions(len(team), seed, cond["start"])
        costs, parts, positions, steps, converged, monotone = {}, {}, {}, 0, True, True
        for k in team.active_capabilities():
            idx = team.carriers(k)
            sub = homogeneous(len(idx), k)
            res_k = run_episode(
                sub, {k: dens[k]}, {k: 1.0}, replace(params, record_trajectory=False),
                seed=seed, grid=grid,
                positions=start[idx],
            )
            costs[k] = res_k.parts[k].cost
            parts[k] = res_k.parts[k]
            positions[k] = res_k.positions
            steps = max(steps, res_k.steps)
            converged = converged and res_k.converged
            monotone = monotone and bool((np.diff(res_k.total_history) <= 1e-12).all())

        # Stitch the sub-team positions back into one array in team order.
        pos = np.zeros((len(team), 2))
        for k in team.active_capabilities():
            pos[team.carriers(k)] = positions[k]

        row = {
            "steps": steps,
            "converged": converged,
            "monotone": monotone,
            "H": float(sum(WEIGHTS[k] * costs[k] for k in costs)),
        }
        for k, v in costs.items():
            row[f"H_{k}"] = float(v)
        from .metrics import covered_mass_fractions
        for k, v in covered_mass_fractions(
            grid, dens, team, pos, params.sensing_radius
        ).items():
            row[f"covered_{k}"] = v
        # A baseline team has no shared robots, so there is no compromise to report.
        row["compromise_A"] = float("nan")
        row["compromise_B"] = float("nan")
        row["compromise_mean"] = float("nan")
        row["alloc_imbalance"] = 0
        row["alloc_primary"] = ""
        row["alloc_n_split"] = 0
        for k in team.active_capabilities():
            row[f"n_eff_{k}"] = team.n_carriers(k)
        traj = None
    else:
        res = run_episode(
            team, dens, WEIGHTS, replace(params, record_trajectory=record),
            seed=seed, grid=grid,
        )
        row = summarize(grid, dens, team, res, WEIGHTS, params.sensing_radius)
        traj = res.trajectory
        pos = res.positions

    row.update({
        "experiment": cond["experiment"],
        "kind": cond["kind"],
        "sweep": cond["sweep"],
        "team": cond["team"],
        "controller": cond["controller"],
        "baseline_assign": cond.get("baseline_assign"),
        "family": cond["family"],
        "sigma": cond["sigma"],
        "d": cond["d"],
        "bc_target": cond["bc_target"],
        "bc_grid": _bc_grid(cond["family"], cond["sigma"], cond["d"], params.grid_n),
        "start": cond["start"],
        "seed": seed,
        "n_robots": len(team),
        "n_A": team.n_carriers("A"),
        "n_B": team.n_carriers("B"),
        "n_shared": int(team.is_shared().sum()),
        "law": params.law,
        "grid_n": params.grid_n,
    })
    if cond["kind"] == "reference":
        row["capability"] = cond["capability"]
        row["n"] = cond["n"]
    else:
        row["ref_n_A"] = cond["ref_n_A"]
        row["ref_n_B"] = cond["ref_n_B"]
        refs = paired_references(cond, seed, params, grid, dens)
        num = den = 0.0
        for k, ref in refs.items():
            row[f"H_ref_{k}"] = ref
            row[f"rho_{k}"] = row[f"H_{k}"] / ref
            num += WEIGHTS[k] * row[f"H_{k}"]
            den += WEIGHTS[k] * ref
        row["rho"] = num / den

    if traj is not None:
        # Only joint runs ever record a trajectory, so res/parts here are the joint ones.
        TRAJ_DIR.mkdir(parents=True, exist_ok=True)
        name = (
            f"{cond['experiment']}_{cond['team']}_f{cond['family']}"
            f"_s{cond['sigma']:g}_d{cond['d']:.4f}_seed{seed}.npz"
        )
        np.savez_compressed(
            TRAJ_DIR / name,
            trajectory=traj.astype(np.float32),
            positions=pos,
            owner_A=res.parts["A"].owner.astype(np.int16),
            owner_B=res.parts["B"].owner.astype(np.int16),
            mass_A=res.parts["A"].mass,
            mass_B=res.parts["B"].mass,
            centroid_A=res.parts["A"].centroid,
            centroid_B=res.parts["B"].centroid,
            cost_history_A=res.cost_history["A"],
            cost_history_B=res.cost_history["B"],
            total_history=res.total_history,
        )
        row["trajectory_file"] = name

    return row


def _task(payload):
    cond, seed, params = payload
    return run_one(cond, seed, params)


def execute(
    conditions: Iterable[dict],
    params: SimParams,
    seeds: Iterable[int],
    procs: int = 0,
    desc: str = "",
) -> pd.DataFrame:
    """Run every (condition, seed) pair, in parallel when ``procs`` > 1."""
    from tqdm import tqdm

    payloads = []
    for cond in conditions:
        for seed in seeds:
            p = replace(params, record_trajectory=params.record_trajectory and wants_trajectory(cond))
            payloads.append((cond, seed, p))
    if not payloads:
        return pd.DataFrame()

    procs = procs or min(os.cpu_count() or 1, 8)
    if procs <= 1:
        rows = [_task(p) for p in tqdm(payloads, desc=desc)]
    else:
        import multiprocessing as mp

        with mp.get_context("fork").Pool(procs) as pool:
            rows = list(tqdm(
                pool.imap_unordered(_task, payloads, chunksize=4),
                total=len(payloads), desc=desc,
            ))
    return pd.DataFrame(rows)


def reference_table(df_ref: pd.DataFrame, grid_n: int = 100) -> dict[tuple, float]:
    """Mean standalone reference cost per (family, sigma, d, start, capability, n).

    Used for the Table 3 report of E0 reference costs. The coupling penalties in
    results.csv use paired references instead; see the module docstring.
    """
    table: dict[tuple, float] = {}
    for key, grp in df_ref.groupby(["family", "sigma", "d", "start", "capability", "n"]):
        family, sigma, d, start, cap, n = key
        cost = grp[f"H_{cap}"].mean()
        table[reference_key(family, sigma, d, start, cap, int(n))] = float(cost)
    return table


def _load(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _identity(df: pd.DataFrame, cols: list[str]) -> pd.Series:
    """A single string key per row, for comparing identities across reads and writes.

    Going through strings avoids dtype mismatches between a freshly built frame and
    one round-tripped through CSV -- an all-NaN ``baseline_assign`` comes back as
    float64 in one and object in the other, which makes a column-wise merge fail.
    """
    return df[cols].astype("object").where(df[cols].notna(), "").astype(str).agg("|".join, axis=1)


def _merge(path: Path, new: pd.DataFrame) -> pd.DataFrame:
    """Append new rows to a results file, replacing any rows with the same identity."""
    old = _load(path)
    if old.empty:
        out = new
    elif new.empty:
        out = old
    else:
        cols = [c for c in ID_COLS if c in old.columns and c in new.columns]
        superseded = set(_identity(new, cols))
        keep = old[~_identity(old, cols).isin(superseded)]
        out = pd.concat([keep, new], ignore_index=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return out


def run_experiments(
    which: Iterable[str] | None = None,
    params: SimParams | None = None,
    n_seeds: int = N_SEEDS,
    procs: int = 0,
    results_dir: Path | None = None,
    resume: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run the named experiments end to end and write both result tables."""
    params = params or SimParams(record_trajectory=True)
    out_dir = Path(results_dir) if results_dir else RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_path, res_path = out_dir / "references.csv", out_dir / "results.csv"
    seeds = list(range(n_seeds))

    ref_conds, team_conds = all_conditions(which)

    if resume:
        ref_conds = _filter_done(ref_conds, _load(ref_path), seeds)
        team_conds = _filter_done(team_conds, _load(res_path), seeds)

    df_ref = _merge(ref_path, execute(ref_conds, params, seeds, procs, desc="E0 references"))
    df_res = _merge(res_path, execute(team_conds, params, seeds, procs, desc="E1-E7 teams"))
    return df_ref, df_res


def _filter_done(conds: list[dict], done: pd.DataFrame, seeds: list[int]) -> list[dict]:
    """Drop conditions already complete for every requested seed."""
    if done.empty:
        return conds
    cols = [c for c in ID_COLS if c != "seed" and c in done.columns]
    keys = _identity(done, cols)
    have: dict[str, set[int]] = {}
    for key, seed in zip(keys, done["seed"]):
        have.setdefault(key, set()).add(int(seed))

    need = set(seeds)
    pending = pd.DataFrame(conds)
    for col in cols:
        if col not in pending.columns:
            pending[col] = ""
    cond_keys = _identity(pending, cols)
    return [c for c, k in zip(conds, cond_keys) if not need.issubset(have.get(k, set()))]
