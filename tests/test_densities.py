import numpy as np
import pytest

from capcov.densities import (
    bc_analytic,
    bhattacharyya,
    covered_mass,
    d_for_bc,
    family1,
    family2,
    gaussian,
    normalize,
)


@pytest.mark.parametrize("sigma", [0.05, 0.10, 0.15])
@pytest.mark.parametrize("bc", [0.001, 0.25, 0.5, 0.75, 1.0])
def test_family1_unit_mass(grid, sigma, bc):
    d = d_for_bc(bc, sigma)
    phi = family1(grid, sigma, d)
    for k in ("A", "B"):
        assert grid.integrate(phi[k]) == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize("sigma", [0.05, 0.10, 0.15])
def test_family2_unit_mass(grid, sigma):
    phi = family2(grid, sigma)
    for k in ("A", "B"):
        assert grid.integrate(phi[k]) == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize("sigma", [0.05, 0.10])
@pytest.mark.parametrize("bc", [0.25, 0.5, 0.75, 1.0])
def test_grid_bc_matches_analytic(grid, sigma, bc):
    """At the sigma values used for the overlap sweep, truncation is negligible."""
    d = d_for_bc(bc, sigma)
    phi = family1(grid, sigma, d)
    assert bhattacharyya(phi["A"], phi["B"], grid) == pytest.approx(bc, rel=0.01)


def test_grid_bc_drifts_at_large_sigma(grid):
    """At sigma = 0.15 the unit square truncates real mass, so grid BC != analytic.

    This is why the project reports grid-computed BC rather than the target value.
    """
    d = d_for_bc(0.25, 0.15)
    phi = family1(grid, 0.15, d)
    got = bhattacharyya(phi["A"], phi["B"], grid)
    assert got > 0.25 * 1.01          # measurably above the analytic target
    assert got == pytest.approx(0.25, abs=0.03)


def test_bc_bounds(grid):
    """BC = 1 exactly for identical densities, and near 0 for well-separated ones."""
    same = family1(grid, 0.10, 0.0)
    assert bhattacharyya(same["A"], same["B"], grid) == pytest.approx(1.0, rel=1e-10)
    apart = family1(grid, 0.10, d_for_bc(0.001, 0.10))
    assert bhattacharyya(apart["A"], apart["B"], grid) < 0.01


def test_d_for_bc_inverts_bc_analytic():
    for bc in (0.001, 0.25, 0.5, 0.75, 1.0):
        for sigma in (0.05, 0.10, 0.15):
            assert bc_analytic(d_for_bc(bc, sigma), sigma) == pytest.approx(bc)
    assert d_for_bc(1.0, 0.1) == 0.0
    with pytest.raises(ValueError):
        d_for_bc(0.0, 0.1)


def test_family2_b_peaks_where_a_is_lowest(grid):
    phi = family2(grid, 0.10)
    assert np.argmax(phi["B"]) == np.argmin(phi["A"])
    assert np.argmin(phi["B"]) == np.argmax(phi["A"])
    # phi_B is exactly zero at the point of interest.
    assert phi["B"][np.argmax(phi["A"])] == pytest.approx(0.0, abs=1e-12)


def test_family2_bc_increases_with_sigma(grid):
    """In family 2, overlap is set by sigma alone, and it rises with sigma.

    A tight monitoring spike leaves phi_B nearly uniform, and a narrow spike overlaps
    a flat density little; widening A raises the overlap. The three sigma values
    therefore give three increasing BC values, all strictly inside the family 1 sweep
    range, which is what makes the Figure 10b comparison meaningful.
    """
    bcs = []
    for s in (0.05, 0.10, 0.15):
        phi = family2(grid, s)
        bcs.append(bhattacharyya(phi["A"], phi["B"], grid))
    assert bcs == sorted(bcs), bcs
    assert 0.0 < bcs[0] and bcs[-1] < 1.0
    # Recorded so a change in the density definition shows up here.
    assert bcs == pytest.approx([0.197, 0.406, 0.608], abs=0.005)


def test_normalize_rejects_empty(grid):
    with pytest.raises(ValueError):
        normalize(np.zeros(grid.n * grid.n), grid)


def test_covered_mass_bounds_and_limits(grid):
    phi = family1(grid, 0.10, 0.0)["A"]
    assert covered_mass(phi, grid, np.empty((0, 2)), 0.1) == 0.0
    # A radius spanning Q covers everything; a tiny radius covers almost nothing.
    assert covered_mass(phi, grid, [[0.5, 0.5]], 5.0) == pytest.approx(1.0, rel=1e-9)
    assert 0.0 < covered_mass(phi, grid, [[0.5, 0.5]], 0.1) < 1.0


def test_gaussian_peaks_at_center(grid):
    g = gaussian(grid, (0.3, 0.7), 0.1)
    peak = grid.pts[np.argmax(g)]
    assert peak[0] == pytest.approx(0.3, abs=0.01)
    assert peak[1] == pytest.approx(0.7, abs=0.01)
