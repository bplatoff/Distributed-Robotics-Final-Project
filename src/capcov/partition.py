"""Per-capability Voronoi partitions, cell masses, centroids, and locational cost.

This is the hot path: it runs once per capability per simulation step, so everything
is a single vectorized pass over the grid.

For capability k, the partition is computed *only among the robots that carry k*.
Each grid cell is assigned to the nearest such robot, which is the standard Voronoi
partition evaluated on the discretization.

The locational cost for capability k is

    H_k = sum_{i in R_k} integral_{V_i^k} ||q - p_i||^2 phi_k(q) dq

which on the grid is just sum over cells of (squared distance to the owning robot)
times phi_k times dA -- no per-robot loop needed, since the owning robot is by
definition the nearest one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid


@dataclass(frozen=True)
class Partition:
    """The partition of Q induced by one capability's carriers.

    Attributes:
        owner: (n_cells,) index into ``positions`` of the robot owning each cell.
        mass: (n_carriers,) cell masses M_i^k.
        centroid: (n_carriers, 2) cell centroids C_i^k. For a robot whose cell is
            empty (mass 0) the centroid is set to its own position, so that it
            contributes no motion rather than a NaN.
        cost: the locational cost H_k.
    """

    owner: np.ndarray
    mass: np.ndarray
    centroid: np.ndarray
    cost: float


def partition(grid: Grid, phi: np.ndarray, positions: np.ndarray) -> Partition:
    """Partition Q among ``positions`` and return masses, centroids, and cost.

    Args:
        grid: the discretization.
        phi: (n_cells,) importance density for this capability, unit mass over Q.
        positions: (n_carriers, 2) positions of the robots carrying this capability.
    """
    pos = np.atleast_2d(np.asarray(positions, dtype=float))
    n = len(pos)
    if n == 0:
        raise ValueError("cannot partition among zero robots")

    # (n_cells, n_carriers) squared distances. n_carriers <= 12 and n_cells = 10^4,
    # so materializing this is cheap and far faster than any tree.
    diff = grid.pts[:, None, :] - pos[None, :, :]
    d2 = np.einsum("ijk,ijk->ij", diff, diff)

    owner = np.argmin(d2, axis=1)
    d2_min = d2[np.arange(len(owner)), owner]

    w = phi * grid.dA
    mass = np.bincount(owner, weights=w, minlength=n)
    cx = np.bincount(owner, weights=w * grid.x, minlength=n)
    cy = np.bincount(owner, weights=w * grid.y, minlength=n)

    centroid = np.empty((n, 2), dtype=float)
    nonempty = mass > 0
    centroid[nonempty, 0] = cx[nonempty] / mass[nonempty]
    centroid[nonempty, 1] = cy[nonempty] / mass[nonempty]
    # Empty cell: park the centroid on the robot so it generates no motion.
    centroid[~nonempty] = pos[~nonempty]

    cost = float(np.sum(d2_min * w))
    return Partition(owner=owner, mass=mass, centroid=centroid, cost=cost)


def total_cost(costs: dict[str, float], weights: dict[str, float]) -> float:
    """Weighted sum of per-capability costs, H = sum_k w_k H_k."""
    return float(sum(weights[k] * costs[k] for k in costs))
