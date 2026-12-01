"""Discretization of the environment Q.

Q is the unit square, discretized on an n x n grid of square cells. Every integral
in the project is a sum over cell centers times the cell area dA, so a single Grid
instance is threaded through the whole pipeline and no other module re-derives the
discretization.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Grid:
    """An n x n grid of cell centers over the unit square.

    Attributes:
        n: cells per side.
        pts: (n*n, 2) array of cell-center coordinates, row-major in (y, x) so that
            ``pts[:, 0]`` is x and ``pts[:, 1]`` is y, and ``values.reshape(n, n)``
            is directly plottable with ``origin="lower"``.
        dA: area of one cell.
    """

    n: int = 100

    @property
    def dA(self) -> float:
        return 1.0 / (self.n * self.n)

    @property
    def axis(self) -> np.ndarray:
        """Cell-center coordinates along one side, length n."""
        return (np.arange(self.n) + 0.5) / self.n

    @property
    def pts(self) -> np.ndarray:
        """(n*n, 2) cell centers. Row-major: index = iy * n + ix."""
        a = self.axis
        xx, yy = np.meshgrid(a, a, indexing="xy")
        return np.column_stack([xx.ravel(), yy.ravel()])

    @property
    def x(self) -> np.ndarray:
        return self.pts[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.pts[:, 1]

    def as_image(self, values: np.ndarray) -> np.ndarray:
        """Reshape a flat per-cell array to (n, n) for imshow/contour."""
        return np.asarray(values).reshape(self.n, self.n)

    def integrate(self, values: np.ndarray) -> float:
        """Approximate the integral of a per-cell field over Q."""
        return float(np.sum(values) * self.dA)
