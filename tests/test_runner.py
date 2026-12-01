import numpy as np
import pandas as pd
import pytest

from capcov.experiments import (
    OVERLAP_BCS,
    all_conditions,
    e1,
    reference_conditions,
    team_conditions,
)
from capcov.runner import build_team, run_one, wants_trajectory
from capcov.simulate import SimParams
from capcov.teams import make_team

PARAMS = SimParams(grid_n=50, max_iter=400)


def cond_for(team, bc, **kw):
    """Pick the E1 condition for a given team level and BC target."""
    (c,) = [c for c in e1() if c["team"] == team and c["bc_target"] == bc]
    return {**c, **kw}


def test_disjoint_team_penalty_is_exactly_one():
    """The 6+6+0 team is its own paired reference, so rho must be exactly 1.

    This is the single strongest check that the per-capability partitions are built
    among the right carriers and that the paired reference is wired up correctly.
    """
    for bc in OVERLAP_BCS:
        row = run_one(cond_for("6+6+0", bc), seed=0, params=PARAMS)
        assert row["rho_A"] == pytest.approx(1.0, abs=1e-4)
        assert row["rho_B"] == pytest.approx(1.0, abs=1e-4)
        assert row["rho"] == pytest.approx(1.0, abs=1e-4)


@pytest.mark.parametrize("team", ["6+6+0", "0+0+6"])
def test_penalty_is_exactly_one_at_full_overlap_for_structural_teams(team):
    """At BC = 1, the two endpoint teams reduce exactly to their own reference.

    For 6+6+0 each capability is covered by its own dedicated six robots, and for
    0+0+6 both partitions are taken among the same six robots, so in both cases the
    joint problem decomposes into the reference problem and rho is 1.

    The identity is exact only up to the stopping rule: a joint run iterates until
    every robot has settled, so whichever capability converges first takes a few extra
    steps and ends marginally below its own reference. That residual is ~1e-4 at most,
    far below the few-percent local-minimum scatter seen elsewhere.
    """
    for seed in range(5):
        row = run_one(cond_for(team, 1.0), seed=seed, params=PARAMS)
        assert row["rho"] == pytest.approx(1.0, abs=1e-4), (team, seed)


@pytest.mark.parametrize("team", ["4+4+2", "2+2+4"])
def test_penalty_is_about_one_at_full_overlap_for_mixed_teams(team):
    """Mixed teams at BC = 1 scatter around 1 because of local minima, not coupling.

    With identical densities a mixed team's global optimum still has rho = 1, reached
    by co-locating each A-only robot with a B-only one, but gradient descent from a
    random deployment does not generally find that configuration. The mean over seeds
    sits at 1 while individual runs scatter by a few percent; this is the noise floor
    against which penalty differences elsewhere have to be judged.
    """
    rhos = [run_one(cond_for(team, 1.0), seed=s, params=PARAMS)["rho"] for s in range(10)]
    assert np.mean(rhos) == pytest.approx(1.0, abs=0.06)
    assert np.std(rhos) < 0.10


def test_penalty_grows_with_sharing_at_low_overlap():
    rhos = [
        run_one(cond_for(t, 0.001), seed=0, params=PARAMS)["rho"]
        for t in ("6+6+0", "4+4+2", "2+2+4", "0+0+6")
    ]
    assert rhos == sorted(rhos), rhos
    assert rhos[-1] > 1.3


def test_penalty_falls_as_overlap_rises():
    rhos = [run_one(cond_for("0+0+6", bc), seed=0, params=PARAMS)["rho"] for bc in OVERLAP_BCS]
    assert rhos == sorted(rhos, reverse=True), rhos


def _pair(team, bc, seed):
    joint = run_one(cond_for(team, bc), seed=seed, params=PARAMS)
    base = run_one(
        cond_for(team, bc, experiment="E5", controller="baseline"),
        seed=seed, params=PARAMS,
    )
    return joint, base


def test_joint_controller_wins_decisively_at_full_overlap():
    """When the densities coincide, using both sensors on a robot is strictly better.

    The baseline throws one sensor per shared robot away, so at BC = 1 it covers each
    density with half the robots and must lose by a wide margin.
    """
    for seed in range(3):
        joint, base = _pair("0+0+6", 1.0, seed)
        assert base["H"] > joint["H"] * 1.5


def test_baseline_beats_joint_controller_at_low_overlap():
    """A real effect, not a bug: allocate-then-cover wins when the densities are far apart.

    At low overlap the joint controller does not settle a shared robot between the two
    peaks; it commits the robot to one peak, so the team ends up with an allocation
    rather than a compromise. That allocation is a local-minimum choice and is
    sometimes unbalanced -- a 4+4+2 team can send both AB robots to A, leaving B with
    four effective robots instead of five. The baseline enforces a balanced split by
    construction, so averaged over seeds it achieves a *lower* cost at BC near 0
    despite carrying fewer sensors.

    The joint controller therefore has no advantage at all when the densities are
    disjoint, and the Figure 5 baseline line crosses the joint line between BC = 0 and
    BC = 0.25. This is the substantive thing E5 measures.
    """
    for team in ("4+4+2", "2+2+4", "0+0+6"):
        joint = [_pair(team, 0.001, s)[0]["rho"] for s in range(10)]
        base = [_pair(team, 0.001, s)[1]["rho"] for s in range(10)]
        assert np.mean(base) < np.mean(joint), (team, np.mean(base), np.mean(joint))
        # Some seeds produce an unbalanced allocation, which is the mechanism.
        imbalanced = sum(1 for s in range(10) if _pair(team, 0.001, s)[0]["alloc_imbalance"] > 0)
        assert imbalanced > 0, team


def test_joint_controller_wins_from_moderate_overlap_upward():
    """From BC = 0.25 up, using both sensors beats discarding one, by a growing margin."""
    margins = []
    for bc in (0.25, 0.5, 0.75, 1.0):
        joint = np.mean([_pair("0+0+6", bc, s)[0]["rho"] for s in range(5)])
        base = np.mean([_pair("0+0+6", bc, s)[1]["rho"] for s in range(5)])
        assert joint < base, (bc, joint, base)
        margins.append(base - joint)
    assert margins == sorted(margins), margins


def test_unshared_team_baseline_is_identical_to_joint():
    """With no shared robots there is nothing to allocate, so the two must coincide."""
    for bc in (0.001, 0.5, 1.0):
        joint, base = _pair("6+6+0", bc, 0)
        assert base["H"] == pytest.approx(joint["H"], rel=1e-9)
        assert base["rho"] == pytest.approx(1.0, abs=1e-4)


def test_baseline_has_no_shared_robots():
    team = build_team(cond_for("2+2+4", 0.5, controller="baseline"))
    assert team.is_shared().sum() == 0
    assert len(team) == len(make_team(2, 2, 4))


def test_row_invariants():
    row = run_one(cond_for("2+2+4", 0.5), seed=1, params=PARAMS)
    assert row["H"] == pytest.approx(0.5 * row["H_A"] + 0.5 * row["H_B"])
    assert 0.0 <= row["covered_A"] <= 1.0
    assert 0.0 <= row["covered_B"] <= 1.0
    assert row["monotone"] is True
    assert row["converged"] is True
    assert row["n_robots"] == 8 and row["n_A"] == 6 and row["n_B"] == 6
    assert row["bc_grid"] == pytest.approx(0.5, rel=0.01)


def test_fixed_count_upgrade_lowers_cost_at_full_overlap():
    """Adding a second sensor to every robot must help when both densities coincide."""
    conds = {c["team"]: c for c in team_conditions(["E2"])
             if c["bc_target"] == 1.0}
    disjoint = run_one(conds["6+6+0"], seed=0, params=PARAMS)
    upgraded = run_one(conds["0+0+12"], seed=0, params=PARAMS)
    assert upgraded["H"] < disjoint["H"]


def test_reference_conditions_cover_every_requirement():
    refs, teams = all_conditions()
    have = {(c["family"], c["sigma"], c["d"], c["start"], c["capability"], c["n"]) for c in refs}
    for c in teams:
        for k in ("A", "B"):
            n = c[f"ref_n_{k}"]
            if n:
                assert (c["family"], c["sigma"], c["d"], c["start"], k, n) in have


def test_trajectory_requests_are_limited():
    _, teams = all_conditions()
    wanted = [c for c in teams if wants_trajectory(c)]
    # Figure 4 needs 3 teams x 3 BC levels; Figure 10a needs one family 2 map.
    assert len(wanted) == 10
    assert all(c["controller"] == "joint" for c in wanted)


def test_e7_conditions_use_family_two():
    conds = team_conditions(["E7"])
    assert len(conds) == 12
    assert all(c["family"] == 2 for c in conds)
    assert {c["sigma"] for c in conds} == {0.05, 0.10, 0.15}


def test_allocation_marks_robots_as_split_at_full_overlap():
    """With identical densities every shared robot serves both, so none is committed."""
    row = run_one(cond_for("0+0+6", 1.0), seed=0, params=PARAMS)
    assert row["alloc_primary"] == "======"
    assert row["alloc_n_split"] == 6
    assert row["n_eff_A"] == 6 and row["n_eff_B"] == 6
    assert row["alloc_imbalance"] == 0


def test_allocation_commits_robots_at_low_overlap():
    """With separated peaks each shared robot picks one and is credited to it."""
    row = run_one(cond_for("0+0+6", 0.001), seed=0, params=PARAMS)
    assert "=" not in row["alloc_primary"]
    assert row["alloc_n_split"] == 0
    assert row["n_eff_A"] + row["n_eff_B"] == 6


def test_allocation_is_empty_for_unshared_team():
    row = run_one(cond_for("6+6+0", 0.5), seed=0, params=PARAMS)
    assert row["alloc_primary"] == ""
    assert row["alloc_imbalance"] == 0


def test_start_mode_comes_from_the_condition():
    """E6 must actually deploy from uniformly random positions, not the home base.

    Regression test: the start mode lives on the condition, and an earlier version
    left it in SimParams, so the E6 teams silently ran from the home base while their
    references ran from uniform starts. The 6+6+0 identity below is what caught it --
    that team is its own reference, so any start-mode mismatch breaks rho == 1.
    """
    from capcov.experiments import e1, e6
    from capcov.simulate import HOME_RADIUS

    (home,) = [c for c in e1() if c["team"] == "2+2+4" and c["bc_target"] == 0.001]
    (unif,) = [c for c in e6() if c["team"] == "2+2+4" and c["bc_target"] == 0.001]
    assert unif["start"] == "uniform"

    r_home = run_one(home, seed=0, params=PARAMS)
    r_unif = run_one(unif, seed=0, params=PARAMS)
    assert r_home["H"] != pytest.approx(r_unif["H"], rel=1e-9)

    # And the self-reference identity must still hold under uniform starts.
    (u66,) = [c for c in e6() if c["team"] == "6+6+0" and c["bc_target"] == 0.001]
    assert run_one(u66, seed=0, params=PARAMS)["rho"] == pytest.approx(1.0, abs=1e-4)
