"""Run one deployment to convergence."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .controller import control_input, partition_all
from .grid import Grid
from .partition import Partition
from .teams import Team

# Home base: a disc at the bottom center of Q that all robots deploy from.
HOME_CENTER = (0.5, 0.05)
HOME_RADIUS = 0.05


@dataclass(frozen=True)
class SimParams:
    """Simulation parameters (Table 2 of the outline)."""

    grid_n: int = 100
    kappa: float = 1.0
    max_step: float = 0.01
    tol: float = 1e-4
    max_iter: int = 2000
    law: str = "centroid"
    sensing_radius: float = 0.1
    start: str = "home"            # "home" disc, or "uniform" over Q (E6)
    record_trajectory: bool = False


@dataclass
class Result:
    """The outcome of one run."""

    positions: np.ndarray                      # (N, 2) final positions
    parts: dict[str, Partition]                # final partition per capability
    cost_history: dict[str, np.ndarray]        # per-capability H_k at every step
    total_history: np.ndarray                  # weighted H at every step
    steps: int
    converged: bool
    trajectory: np.ndarray | None = None       # (steps+1, N, 2) if recorded
    extras: dict = field(default_factory=dict)


def initial_positions(n: int, seed: int, start: str = "home") -> np.ndarray:
    """Draw N starting positions.

    "home" samples uniformly over the home-base disc (area-uniform, via sqrt of the
    radial coordinate). "uniform" samples uniformly over Q, used by E6 to test whether
    the conclusions depend on deploying from a common base.
    """
    rng = np.random.default_rng(seed)
    if start == "uniform":
        return rng.random((n, 2))
    if start != "home":
        raise ValueError(f"unknown start mode {start!r}")
    r = HOME_RADIUS * np.sqrt(rng.random(n))
    th = 2.0 * np.pi * rng.random(n)
    return np.column_stack([
        HOME_CENTER[0] + r * np.cos(th),
        HOME_CENTER[1] + r * np.sin(th),
    ])


def run_episode(
    team: Team,
    densities: dict[str, np.ndarray],
    weights: dict[str, float],
    params: SimParams,
    seed: int,
    grid: Grid | None = None,
    positions: np.ndarray | None = None,
) -> Result:
    """Deploy ``team`` and iterate the controller until it converges or runs out.

    The run stops when every robot moves less than ``params.tol`` in one step, or
    after ``params.max_iter`` steps.
    """
    grid = grid or Grid(params.grid_n)
    if positions is None:
        positions = initial_positions(len(team), seed, params.start)
    positions = np.array(positions, dtype=float, copy=True)
    # Keep robots inside Q; the home disc at the bottom edge can otherwise place a
    # robot slightly outside, which would sit outside every grid cell.
    np.clip(positions, 0.0, 1.0, out=positions)

    active = team.active_capabilities()
    history: dict[str, list[float]] = {k: [] for k in active}
    totals: list[float] = []
    traj: list[np.ndarray] = [positions.copy()] if params.record_trajectory else []

    parts = partition_all(grid, densities, team, positions)
    # Cell centroids per capability, one entry per recorded trajectory frame, so a
    # viewer can show where each robot is being pulled at every step.
    cent_traj: dict[str, list[np.ndarray]] = (
        {k: [parts[k].centroid.copy()] for k in active} if params.record_trajectory else {}
    )
    converged = False
    step = 0

    for step in range(1, params.max_iter + 1):
        for k in active:
            history[k].append(parts[k].cost)
        totals.append(sum(weights[k] * parts[k].cost for k in active))

        u = control_input(
            team, positions, parts, weights,
            law=params.law, kappa=params.kappa, max_step=params.max_step,
        )
        moved = float(np.max(np.linalg.norm(u, axis=1))) if len(u) else 0.0

        positions = np.clip(positions + u, 0.0, 1.0)
        parts = partition_all(grid, densities, team, positions)
        if params.record_trajectory:
            traj.append(positions.copy())
            for k in active:
                cent_traj[k].append(parts[k].centroid.copy())

        if moved < params.tol:
            converged = True
            break

    # Record the final cost so the history ends on the converged configuration.
    for k in active:
        history[k].append(parts[k].cost)
    totals.append(sum(weights[k] * parts[k].cost for k in active))

    return Result(
        positions=positions,
        parts=parts,
        cost_history={k: np.asarray(v) for k, v in history.items()},
        total_history=np.asarray(totals),
        steps=step,
        converged=converged,
        trajectory=np.asarray(traj) if params.record_trajectory else None,
        extras=(
            {"centroid_trajectory": {k: np.asarray(v) for k, v in cent_traj.items()}}
            if params.record_trajectory else {}
        ),
    )
