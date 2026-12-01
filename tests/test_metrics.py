import numpy as np
import pytest

from capcov.densities import d_for_bc, family1
from capcov.metrics import (
    MissingReference,
    compromise_distances,
    coupling_penalty,
    covered_mass_fractions,
    summarize,
)
from capcov.simulate import SimParams, run_episode
from capcov.teams import homogeneous, make_team

from conftest import WEIGHTS


def test_coupling_penalty_is_one_against_itself():
    costs = {"A": 0.004, "B": 0.006}
    rho = coupling_penalty(costs, dict(costs), WEIGHTS)
    assert rho["A"] == pytest.approx(1.0)
    assert rho["B"] == pytest.approx(1.0)
    assert rho["total"] == pytest.approx(1.0)


def test_coupling_penalty_values_and_total():
    costs = {"A": 0.004, "B": 0.009}
    refs = {"A": 0.002, "B": 0.003}
    rho = coupling_penalty(costs, refs, WEIGHTS)
    assert rho["A"] == pytest.approx(2.0)
    assert rho["B"] == pytest.approx(3.0)
    # Total is a ratio of weighted sums, not a mean of the per-capability ratios.
    assert rho["total"] == pytest.approx(0.0065 / 0.0025)


def test_missing_reference_raises_loudly():
    with pytest.raises(MissingReference):
        coupling_penalty({"A": 1.0, "B": 1.0}, {"A": 1.0}, WEIGHTS)


def test_covered_mass_fraction_in_unit_interval(coarse):
    dens = family1(coarse, 0.10, d_for_bc(0.5, 0.10))
    team = make_team(2, 2, 4)
    res = run_episode(team, dens, WEIGHTS, SimParams(grid_n=coarse.n), seed=0, grid=coarse)
    frac = covered_mass_fractions(coarse, dens, team, res.positions, 0.1)
    assert set(frac) == {"A", "B"}
    for v in frac.values():
        assert 0.0 <= v <= 1.0


def test_compromise_distance_only_for_shared_robots(coarse):
    dens = family1(coarse, 0.10, d_for_bc(0.25, 0.10))
    res = run_episode(
        make_team(2, 2, 4), dens, WEIGHTS, SimParams(grid_n=coarse.n), seed=0, grid=coarse
    )
    comp = compromise_distances(make_team(2, 2, 4), res)
    assert set(comp) == {"A", "B"}
    assert comp["A"].shape == (4,)      # the four AB robots
    assert comp["B"].shape == (4,)
    assert (comp["A"] >= 0).all()

    # A team with no shared robots has no compromise distance to report.
    res2 = run_episode(
        make_team(6, 6, 0), dens, WEIGHTS, SimParams(grid_n=coarse.n), seed=0, grid=coarse
    )
    comp2 = compromise_distances(make_team(6, 6, 0), res2)
    assert all(v.size == 0 for v in comp2.values())


def test_compromise_distance_grows_as_densities_separate(coarse):
    """The mechanism behind the penalty: separated peaks pull an AB robot both ways."""
    team = make_team(0, 0, 6)
    means = []
    for bc in (1.0, 0.5, 0.001):
        dens = family1(coarse, 0.10, d_for_bc(bc, 0.10))
        res = run_episode(team, dens, WEIGHTS, SimParams(grid_n=coarse.n), seed=0, grid=coarse)
        comp = compromise_distances(team, res)
        means.append(float(np.concatenate(list(comp.values())).mean()))
    assert means == sorted(means), means


def test_summarize_columns(coarse):
    dens = family1(coarse, 0.10, d_for_bc(0.5, 0.10))
    team = make_team(2, 2, 4)
    params = SimParams(grid_n=coarse.n)
    res = run_episode(team, dens, WEIGHTS, params, seed=0, grid=coarse)

    refs = {}
    for k in ("A", "B"):
        r = run_episode(
            homogeneous(6, k), {k: dens[k]}, {k: 1.0}, params, seed=0, grid=coarse
        )
        refs[k] = r.parts[k].cost

    row = summarize(coarse, dens, team, res, WEIGHTS, params.sensing_radius, refs)
    for col in ("H", "H_A", "H_B", "steps", "converged", "monotone",
                "covered_A", "covered_B", "rho_A", "rho_B", "rho",
                "compromise_A", "compromise_B", "compromise_mean"):
        assert col in row, col
    assert row["monotone"] is True
    assert row["H"] == pytest.approx(0.5 * row["H_A"] + 0.5 * row["H_B"])
    # Sharing cannot beat the dedicated reference team of the same sensor count.
    assert row["rho_A"] >= 1.0 - 1e-9
    assert row["rho_B"] >= 1.0 - 1e-9


def test_summarize_without_references_omits_penalty(coarse):
    dens = family1(coarse, 0.10, 0.3)
    team = make_team(2, 2, 4)
    res = run_episode(team, dens, WEIGHTS, SimParams(grid_n=coarse.n), seed=0, grid=coarse)
    row = summarize(coarse, dens, team, res, WEIGHTS, 0.1)
    assert "rho" not in row and "H" in row
