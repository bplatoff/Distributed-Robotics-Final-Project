"""The distributed capability-based coverage controller.

Each robot descends the gradient of the weighted total cost

    H(P) = sum_k w_k H_k(P),   H_k = sum_{i in R_k} int_{V_i^k} ||q-p_i||^2 phi_k dq

whose gradient with respect to robot i's position is

    dH/dp_i = 2 sum_{k in c_i} w_k M_i^k (p_i - C_i^k)

(the Voronoi boundary terms cancel). Two control laws implement this descent:

"centroid" (default)
    Move toward the mass-weighted average of the robot's own cell centroids,

        target_i = (sum_k w_k M_i^k C_i^k) / (sum_k w_k M_i^k)
        u_i      = kappa (target_i - p_i),   ||u_i|| clipped to max_step

    With the partition held fixed, H is quadratic in p_i and minimized exactly at
    target_i, so any step along the segment p_i -> target_i cannot increase the
    fixed-partition cost, and re-partitioning can only decrease it further. Monotone
    descent therefore holds for every kappa in (0, 1] and for any magnitude clip --
    there is no gain to tune. For a single-capability robot target_i is just its own
    centroid, so the law reduces exactly to the move-to-centroid law of Cortes et al.

"gradient"
    The raw gradient step u_i = -kappa sum_k w_k M_i^k (p_i - C_i^k), which is the
    expression written in the project outline. It points the same way as "centroid"
    but is scaled by the robot's total weighted cell mass, so it needs kappa large
    enough to make progress and small enough to stay monotone. Kept for comparison
    in E0.

Both laws are distributed in the same sense as Cortes et al.: computing u_i needs only
the positions of robot i's Voronoi neighbors in the partitions it belongs to.
"""

from __future__ import annotations

import numpy as np

from .grid import Grid
from .partition import Partition, partition
from .teams import Team

LAWS = ("centroid", "gradient")


def partition_all(
    grid: Grid,
    densities: dict[str, np.ndarray],
    team: Team,
    positions: np.ndarray,
) -> dict[str, Partition]:
    """One Voronoi partition per capability, among that capability's carriers."""
    out: dict[str, Partition] = {}
    for k in team.active_capabilities():
        idx = team.carriers(k)
        out[k] = partition(grid, densities[k], positions[idx])
    return out


def control_input(
    team: Team,
    positions: np.ndarray,
    parts: dict[str, Partition],
    weights: dict[str, float],
    law: str = "centroid",
    kappa: float = 1.0,
    max_step: float = 0.01,
) -> np.ndarray:
    """Per-robot velocity, (N, 2), with each robot's step magnitude clipped.

    A robot whose cells are all empty gets zero input, as does any robot carrying no
    active capability.
    """
    if law not in LAWS:
        raise ValueError(f"unknown control law {law!r}, expected one of {LAWS}")

    n = len(team)
    # Accumulate sum_k w_k M_i^k (C_i^k - p_i) and sum_k w_k M_i^k.
    pull = np.zeros((n, 2), dtype=float)
    total_mass = np.zeros(n, dtype=float)

    for k, part in parts.items():
        idx = team.carriers(k)
        wm = weights[k] * part.mass                      # (n_k,)
        pull[idx] += wm[:, None] * (part.centroid - positions[idx])
        total_mass[idx] += wm

    if law == "centroid":
        u = np.zeros_like(pull)
        live = total_mass > 0
        # pull / total_mass is exactly (target_i - p_i).
        u[live] = kappa * pull[live] / total_mass[live, None]
    else:  # "gradient"
        u = kappa * pull

    return clip_step(u, max_step)


def clip_step(u: np.ndarray, max_step: float) -> np.ndarray:
    """Scale down any row whose norm exceeds ``max_step``, preserving its direction."""
    norms = np.linalg.norm(u, axis=1)
    scale = np.ones_like(norms)
    over = norms > max_step
    scale[over] = max_step / norms[over]
    return u * scale[:, None]
