import numpy as np
import pytest

from capcov.controller import clip_step, control_input, partition_all
from capcov.densities import d_for_bc, family1
from capcov.partition import partition
from capcov.simulate import SimParams, initial_positions, run_episode
from capcov.teams import homogeneous, make_team, sweep

from conftest import WEIGHTS

TEAMS = [make_team(*c) for c in [(6, 6, 0), (4, 4, 2), (2, 2, 4), (0, 0, 6), (10, 0, 2)]]


def lloyd_reference(grid, phi, positions, kappa, max_step, iters):
    """Standalone move-to-centroid loop, independent of capcov.controller."""
    pos = np.array(positions, dtype=float, copy=True)
    for _ in range(iters):
        part = partition(grid, phi, pos)
        u = clip_step(kappa * (part.centroid - pos), max_step)
        pos = np.clip(pos + u, 0.0, 1.0)
    return pos


@pytest.mark.parametrize("law", ["centroid", "gradient"])
@pytest.mark.parametrize("team", TEAMS, ids=[t.name for t in TEAMS])
def test_cost_is_non_increasing(coarse, team, law):
    """H must never rise, for every team type and both control laws.

    kappa = 1 for "centroid" is provably monotone; "gradient" needs a small enough
    gain, and kappa = 1 is within that range (see test_gradient_law_needs_small_gain).
    """
    dens = family1(coarse, 0.10, d_for_bc(0.25, 0.10))
    params = SimParams(grid_n=coarse.n, law=law, max_iter=400)
    res = run_episode(team, dens, WEIGHTS, params, seed=0, grid=coarse)
    assert (np.diff(res.total_history) <= 1e-12).all()
    for k, hist in res.cost_history.items():
        assert np.isfinite(hist).all()


@pytest.mark.parametrize("seed", range(10))
def test_cost_non_increasing_from_random_configurations(coarse, seed):
    """Monotonicity is not an artifact of starting in the home base."""
    dens = family1(coarse, 0.10, d_for_bc(0.5, 0.10))
    params = SimParams(grid_n=coarse.n, max_iter=200, start="uniform")
    res = run_episode(make_team(2, 2, 4), dens, WEIGHTS, params, seed=seed, grid=coarse)
    assert (np.diff(res.total_history) <= 1e-12).all()


def test_gradient_law_needs_small_gain(coarse):
    """The raw-gradient law loses monotonicity at a large gain; "centroid" cannot.

    This is why "centroid" is the default: it is monotone for any kappa in (0, 1]
    and any step clip, with no gain to tune.
    """
    dens = family1(coarse, 0.10, d_for_bc(0.25, 0.10))
    team = make_team(2, 2, 4)
    loose = SimParams(grid_n=coarse.n, law="gradient", kappa=200.0, max_iter=300)
    res = run_episode(team, dens, WEIGHTS, loose, seed=0, grid=coarse)
    assert np.diff(res.total_history).max() > 0

    tight = SimParams(grid_n=coarse.n, law="centroid", kappa=1.0, max_iter=300)
    res2 = run_episode(team, dens, WEIGHTS, tight, seed=0, grid=coarse)
    assert (np.diff(res2.total_history) <= 1e-12).all()


def test_single_capability_team_matches_lloyd(coarse):
    """For a homogeneous team the controller is exactly move-to-centroid."""
    phi = family1(coarse, 0.10, 0.3)["A"]
    team = homogeneous(6, "A")
    pos0 = initial_positions(6, seed=3)
    params = SimParams(grid_n=coarse.n, max_iter=120, tol=0.0)
    res = run_episode(team, {"A": phi}, {"A": 1.0}, params, seed=3, grid=coarse, positions=pos0)
    ref = lloyd_reference(coarse, phi, np.clip(pos0, 0, 1), params.kappa, params.max_step, 120)
    assert res.positions == pytest.approx(ref, abs=1e-12)


def test_shared_robot_targets_mass_weighted_centroid_average(coarse):
    """An AB robot's step points at the mass-weighted average of its two centroids."""
    dens = family1(coarse, 0.10, 0.3)
    team = make_team(1, 1, 1)
    pos = np.array([[0.2, 0.5], [0.8, 0.5], [0.5, 0.3]])
    parts = partition_all(coarse, dens, team, pos)
    u = control_input(team, pos, parts, WEIGHTS, max_step=1e9)

    ab = 2
    num = np.zeros(2)
    den = 0.0
    for k in ("A", "B"):
        row = list(team.carriers(k)).index(ab)
        wm = WEIGHTS[k] * parts[k].mass[row]
        num += wm * parts[k].centroid[row]
        den += wm
    assert u[ab] == pytest.approx(num / den - pos[ab], abs=1e-12)


def test_robot_with_empty_cells_does_not_move(coarse):
    """Two coincident single-capability robots: the one owning nothing stays put."""
    phi = family1(coarse, 0.10, 0.0)["A"]
    team = homogeneous(2, "A")
    pos = np.array([[0.5, 0.5], [0.5, 0.5]])
    parts = partition_all(coarse, {"A": phi}, team, pos)
    u = control_input(team, pos, parts, {"A": 1.0})
    assert u[1] == pytest.approx([0.0, 0.0])


def test_identical_densities_reproduce_homogeneous_coverage(coarse):
    """At BC = 1 every robot carries both sensors over one density: a 6-robot Lloyd."""
    phi = family1(coarse, 0.10, 0.0)
    shared = run_episode(
        make_team(0, 0, 6), phi, WEIGHTS,
        SimParams(grid_n=coarse.n, max_iter=600), seed=1, grid=coarse,
    )
    solo = run_episode(
        homogeneous(6, "A"), {"A": phi["A"]}, {"A": 1.0},
        SimParams(grid_n=coarse.n, max_iter=600), seed=1, grid=coarse,
    )
    assert shared.parts["A"].cost == pytest.approx(solo.parts["A"].cost, rel=1e-9)


def test_clip_step_preserves_direction():
    u = np.array([[3.0, 4.0], [0.001, 0.0], [0.0, 0.0]])
    out = clip_step(u, 0.01)
    assert np.linalg.norm(out[0]) == pytest.approx(0.01)
    assert out[0] == pytest.approx(u[0] * 0.01 / 5.0)   # direction unchanged
    assert out[1] == pytest.approx(u[1])                # already under the cap
    assert out[2] == pytest.approx([0.0, 0.0])


def test_control_input_rejects_unknown_law(coarse):
    dens = family1(coarse, 0.10, 0.3)
    team = make_team(1, 1, 1)
    pos = np.array([[0.2, 0.5], [0.8, 0.5], [0.5, 0.3]])
    parts = partition_all(coarse, dens, team, pos)
    with pytest.raises(ValueError):
        control_input(team, pos, parts, WEIGHTS, law="nope")


def test_robots_stay_inside_q(coarse):
    dens = family1(coarse, 0.10, d_for_bc(0.001, 0.10))
    res = run_episode(
        make_team(2, 2, 4), dens, WEIGHTS,
        SimParams(grid_n=coarse.n, max_iter=300), seed=7, grid=coarse,
    )
    assert ((res.positions >= 0.0) & (res.positions <= 1.0)).all()


def test_convergence_is_reached_and_deterministic(coarse):
    dens = family1(coarse, 0.10, d_for_bc(0.5, 0.10))
    params = SimParams(grid_n=coarse.n)
    a = run_episode(make_team(2, 2, 4), dens, WEIGHTS, params, seed=5, grid=coarse)
    b = run_episode(make_team(2, 2, 4), dens, WEIGHTS, params, seed=5, grid=coarse)
    assert a.converged and a.steps < params.max_iter
    assert a.positions == pytest.approx(b.positions)
    assert a.steps == b.steps
