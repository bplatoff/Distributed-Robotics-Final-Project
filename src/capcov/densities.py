"""Importance densities and the overlap measure.

Two density families, per the project outline:

Family 1 (two Gaussians): each capability's density is one isotropic Gaussian with
standard deviation sigma; the centers sit a distance d apart, symmetric about the
center of Q. For two equal isotropic Gaussians on an unbounded domain the
Bhattacharyya coefficient is BC = exp(-d^2 / 8 sigma^2), so overlap (BC) and
dispersion (sigma) can be set independently.

Family 2 (monitor and search): capability A monitors a known point of interest, so
phi_A is a Gaussian on that point; capability B searches for new points, so phi_B is
the inverse of phi_A -- highest where phi_A is lowest.

All densities are normalized to unit mass *on the grid*, so sum(phi) * dA == 1.

Note on BC: the closed form above is the continuous, unbounded-domain result. On the
truncated and renormalized unit square the grid value differs, noticeably at large
sigma where real mass falls outside Q. The convention used throughout this project is
to *choose* d from the closed form and then *report* the grid-computed BC. Use
``d_for_bc`` to pick, ``bhattacharyya`` to report.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .grid import Grid

# Capability labels. Order matters only for deterministic column ordering in results.
CAPABILITIES = ("A", "B")


@dataclass(frozen=True)
class DensityConfig:
    """A reproducible description of one pair of densities.

    This is the cache key for reference costs, so it must be hashable and must
    uniquely determine phi_A and phi_B given a grid.
    """

    family: int           # 1 = two Gaussians, 2 = monitor and search
    sigma: float
    d: float = 0.0        # center separation; unused (0.0) for family 2

    def build(self, grid: Grid) -> dict[str, np.ndarray]:
        if self.family == 1:
            return family1(grid, self.sigma, self.d)
        if self.family == 2:
            return family2(grid, self.sigma)
        raise ValueError(f"unknown density family: {self.family}")

    def label(self) -> str:
        return f"f{self.family}_s{self.sigma:g}_d{self.d:g}"


def gaussian(grid: Grid, center: tuple[float, float], sigma: float) -> np.ndarray:
    """Unnormalized isotropic Gaussian evaluated at the grid cell centers."""
    delta = grid.pts - np.asarray(center, dtype=float)
    return np.exp(-np.sum(delta * delta, axis=1) / (2.0 * sigma * sigma))


def normalize(phi: np.ndarray, grid: Grid) -> np.ndarray:
    """Scale a per-cell field to unit mass over Q: sum(phi) * dA == 1."""
    mass = np.sum(phi) * grid.dA
    if mass <= 0:
        raise ValueError("cannot normalize a density with non-positive mass")
    return phi / mass


def gaussian_pair(
    grid: Grid,
    center_a: tuple[float, float],
    sigma_a: float,
    center_b: tuple[float, float],
    sigma_b: float | None = None,
) -> dict[str, np.ndarray]:
    """Two isotropic Gaussians at arbitrary centers, with independent widths.

    The general form behind ``family1``. The experiments only ever need the symmetric,
    equal-width case, but placing the centers freely is what lets them be dragged, and
    independent widths matter for a reason the discussion records: E3 varies dispersion
    *symmetrically*, which rescales the whole configuration and makes the coupling
    penalty invariant almost by construction. Asymmetric widths are the case that
    design cannot reach.

    Args:
        sigma_b: width of the second density; defaults to ``sigma_a``.
    """
    return {
        "A": normalize(gaussian(grid, center_a, sigma_a), grid),
        "B": normalize(
            gaussian(grid, center_b, sigma_a if sigma_b is None else sigma_b), grid
        ),
    }


def family1(grid: Grid, sigma: float, d: float) -> dict[str, np.ndarray]:
    """Two isotropic Gaussians separated by d, symmetric about the center of Q."""
    return gaussian_pair(grid, (0.5 - d / 2.0, 0.5), sigma, (0.5 + d / 2.0, 0.5), sigma)


def family2(grid: Grid, sigma: float, poi: tuple[float, float] = (0.5, 0.5)) -> dict[str, np.ndarray]:
    """Monitor and search: phi_A is a Gaussian on the point of interest, phi_B its inverse.

    phi_B is proportional to max(phi_A) - phi_A, which is zero exactly at the point of
    interest and largest in the corners of Q.
    """
    raw_a = gaussian(grid, poi, sigma)
    raw_b = raw_a.max() - raw_a
    return {
        "A": normalize(raw_a, grid),
        "B": normalize(raw_b, grid),
    }


def bhattacharyya(phi_a: np.ndarray, phi_b: np.ndarray, grid: Grid) -> float:
    """Grid-computed Bhattacharyya coefficient, BC = integral sqrt(phi_A phi_B) dq.

    BC = 0 means the densities share no area; BC = 1 means they are identical.
    """
    return float(np.sum(np.sqrt(phi_a * phi_b)) * grid.dA)


def bc_analytic(d: float, sigma: float) -> float:
    """Closed-form BC for two equal isotropic Gaussians on an unbounded domain."""
    return float(np.exp(-(d * d) / (8.0 * sigma * sigma)))


def d_for_bc(bc: float, sigma: float) -> float:
    """Center separation giving a target BC, by inverting ``bc_analytic``.

    BC = 1 gives d = 0 (identical densities). BC must be in (0, 1]; use a small
    positive target such as 1e-3 to stand in for "no overlap", since BC = 0 would
    require infinite separation.
    """
    if not 0.0 < bc <= 1.0:
        raise ValueError(f"BC target must be in (0, 1], got {bc}")
    # +0.0 collapses the -0.0 that sqrt(-8*log(1.0)) produces at bc == 1.
    return float(sigma * np.sqrt(-8.0 * np.log(bc))) + 0.0


def covered_mass(phi: np.ndarray, grid: Grid, positions: np.ndarray, radius: float) -> float:
    """Fraction of a density's mass lying within ``radius`` of any given position."""
    if len(positions) == 0:
        return 0.0
    d2 = np.min(
        np.sum((grid.pts[:, None, :] - np.asarray(positions)[None, :, :]) ** 2, axis=2),
        axis=1,
    )
    return float(np.sum(phi[d2 <= radius * radius]) * grid.dA)
