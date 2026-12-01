import numpy as np
import pytest

from capcov.densities import family1, family2
from capcov.partition import partition, total_cost


def brute_force_cost(grid, phi, positions, part):
    """H_k summed per robot over its own cell, the definition in Section 3.2."""
    total = 0.0
    for i, p in enumerate(positions):
        sel = part.owner == i
        if not sel.any():
            continue
        d2 = np.sum((grid.pts[sel] - p) ** 2, axis=1)
        total += float(np.sum(d2 * phi[sel]) * grid.dA)
    return total


def test_masses_sum_to_total_density_mass(grid, rng):
    phi = family1(grid, 0.10, 0.333)["A"]
    for n in (1, 2, 6, 12):
        part = partition(grid, phi, rng.random((n, 2)))
        assert part.mass.sum() == pytest.approx(1.0, rel=1e-9)
        assert (part.mass >= 0).all()


def test_single_robot_centroid_is_density_centroid(grid):
    phi = family1(grid, 0.10, 0.4)["A"]
    part = partition(grid, phi, [[0.8, 0.2]])
    expected = np.array([grid.integrate(phi * grid.x), grid.integrate(phi * grid.y)])
    assert part.centroid[0] == pytest.approx(expected, rel=1e-9)
    assert part.mass[0] == pytest.approx(1.0, rel=1e-9)


def test_cost_matches_brute_force(grid, rng):
    """The nearest-robot shortcut for H_k equals the per-cell definition."""
    for phi in (family1(grid, 0.10, 0.333)["A"], family2(grid, 0.10)["B"]):
        for n in (1, 3, 12):
            pos = rng.random((n, 2))
            part = partition(grid, phi, pos)
            assert part.cost == pytest.approx(brute_force_cost(grid, phi, pos, part), rel=1e-12)


def test_centroids_lie_inside_q(grid, rng):
    phi = family1(grid, 0.10, 0.333)["B"]
    part = partition(grid, phi, rng.random((8, 2)))
    assert np.isfinite(part.centroid).all()
    assert ((part.centroid >= 0.0) & (part.centroid <= 1.0)).all()


def test_empty_cell_parks_centroid_on_robot(grid):
    """Coincident robots: the loser owns nothing and must not move."""
    phi = family1(grid, 0.10, 0.0)["A"]
    pos = np.array([[0.5, 0.5], [0.5, 0.5]])
    part = partition(grid, phi, pos)
    assert part.mass[1] == 0.0
    assert part.centroid[1] == pytest.approx(pos[1])
    assert np.isfinite(part.centroid).all()


def test_cost_decreases_when_adding_robots(grid, rng):
    """More robots partitioning the same density can only lower the locational cost."""
    phi = family1(grid, 0.10, 0.333)["A"]
    pos = rng.random((12, 2))
    costs = [partition(grid, phi, pos[:n]).cost for n in (1, 2, 4, 8, 12)]
    assert costs == sorted(costs, reverse=True), costs


def test_partition_rejects_empty_team(grid):
    phi = family1(grid, 0.10, 0.0)["A"]
    with pytest.raises(ValueError):
        partition(grid, phi, np.empty((0, 2)))


def test_total_cost_is_weighted_sum():
    assert total_cost({"A": 0.2, "B": 0.4}, {"A": 0.5, "B": 0.5}) == pytest.approx(0.3)
