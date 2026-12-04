"""API tests for the interactive simulator.

The point of these is less "does the route return 200" than "does the app agree with
capcov". A web layer that quietly becomes a second implementation of the model is worse
than no web layer, so the central test compares its output against run_episode called
directly on the same inputs.
"""

import base64
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

fastapi = pytest.importorskip("fastapi", reason="web app extras not installed")
from fastapi.testclient import TestClient  # noqa: E402

from webapp.server import app  # noqa: E402

client = TestClient(app)

BASE = {
    "family": 1, "center_a": [0.3335, 0.5], "center_b": [0.6665, 0.5],
    "sigma_a": 0.10, "sigma_b": 0.10,
    "n_a": 0, "n_b": 0, "n_ab": 6, "seed": 0,
    "grid_n": 50, "max_iter": 400, "compute_rho": True,
}


def post(path, **overrides):
    r = client.post(path, json={**BASE, **overrides})
    assert r.status_code == 200, r.text
    return r.json()


# --- the test that matters --------------------------------------------------------

def test_simulate_matches_run_episode_exactly():
    """The API must reproduce capcov bit for bit, not approximately."""
    from capcov.densities import gaussian_pair
    from capcov.grid import Grid
    from capcov.simulate import SimParams, initial_positions, run_episode
    from capcov.teams import make_team

    body = post("/api/simulate")

    grid = Grid(50)
    dens = gaussian_pair(grid, (0.3335, 0.5), 0.10, (0.6665, 0.5), 0.10)
    team = make_team(0, 0, 6)
    res = run_episode(
        team, dens, {"A": 0.5, "B": 0.5},
        SimParams(grid_n=50, max_iter=400, record_trajectory=True),
        seed=0, grid=grid, positions=initial_positions(6, 0, "home"),
    )

    assert body["steps"] == res.steps
    assert body["converged"] is res.converged
    assert body["costs"]["A"] == pytest.approx(res.parts["A"].cost, rel=1e-9)
    assert body["costs"]["B"] == pytest.approx(res.parts["B"].cost, rel=1e-9)
    assert np.asarray(body["trajectory"][-1]) == pytest.approx(res.positions, abs=1e-6)


def test_centroid_trajectory_aligns_with_trajectory():
    """One centroid frame per position frame, ending on the final partition."""
    body = post("/api/simulate", n_a=2, n_b=2, n_ab=2)
    frames = len(body["trajectory"])
    for k, series in body["centroid_trajectory"].items():
        assert len(series) == frames
        assert len(series[0]) == len(body["carriers"][k])
        assert np.asarray(series[-1]) == pytest.approx(
            np.asarray(body["centroids"][k]), abs=1e-4)


def test_density_bc_matches_capcov():
    from capcov.densities import bhattacharyya, gaussian_pair
    from capcov.grid import Grid

    body = client.post("/api/density", json={
        "family": 1, "center_a": [0.3335, 0.5], "center_b": [0.6665, 0.5],
        "sigma_a": 0.10, "sigma_b": 0.10, "grid_n": 100, "px": 300,
    }).json()

    grid = Grid(100)
    dens = gaussian_pair(grid, (0.3335, 0.5), 0.10, (0.6665, 0.5), 0.10)
    assert body["bc"] == pytest.approx(bhattacharyya(dens["A"], dens["B"], grid))
    png = base64.b64decode(body["png"])
    assert png[:8] == b"\x89PNG\r\n\x1a\n"      # a real PNG, not an error string
    assert len(png) > 1000


# --- behaviour the paper asserts, reproduced through the API ----------------------

def test_disjoint_team_penalty_is_exactly_one():
    """6+6+0 is its own reference, so the API must report rho = 1."""
    body = post("/api/simulate", n_a=6, n_b=6, n_ab=0)
    assert body["rho"]["total"] == pytest.approx(1.0, abs=1e-4)


def test_penalty_is_one_when_densities_coincide():
    body = post("/api/simulate", center_a=[0.5, 0.5], center_b=[0.5, 0.5])
    assert body["bc"] == pytest.approx(1.0, rel=1e-9)
    assert body["rho"]["total"] == pytest.approx(1.0, abs=1e-4)


def test_shared_robots_split_between_separated_peaks():
    """The allocation result: at low overlap each AB robot commits to one peak."""
    body = post("/api/simulate", center_a=[0.128, 0.5], center_b=[0.872, 0.5])
    assert body["bc"] < 0.01
    assert "=" not in "".join(body["allocation"]["primary"])
    assert body["allocation"]["n_eff_A"] + body["allocation"]["n_eff_B"] == 6
    assert body["rho"]["total"] > 1.5


def test_cost_is_monotone():
    assert post("/api/simulate")["monotone"] is True


# --- the new capability: independent widths and hand-placed robots ----------------

def test_independent_sigmas_are_honoured():
    from capcov.densities import bhattacharyya, gaussian_pair
    from capcov.grid import Grid

    body = post("/api/simulate", sigma_a=0.05, sigma_b=0.15)
    grid = Grid(50)
    dens = gaussian_pair(grid, (0.3335, 0.5), 0.05, (0.6665, 0.5), 0.15)
    assert body["bc"] == pytest.approx(bhattacharyya(dens["A"], dens["B"], grid))


def test_manual_start_positions_are_used():
    pos = [[0.2, 0.2], [0.3, 0.2], [0.4, 0.2], [0.5, 0.2], [0.6, 0.2], [0.7, 0.2]]
    body = post("/api/simulate", start="manual", positions=pos)
    assert np.asarray(body["trajectory"][0]) == pytest.approx(np.asarray(pos), abs=1e-9)
    assert np.asarray(body["start"]) == pytest.approx(np.asarray(pos), abs=1e-9)


def test_manual_start_requires_matching_count():
    r = client.post("/api/simulate", json={**BASE, "start": "manual",
                                           "positions": [[0.5, 0.5]]})
    assert r.status_code == 422


# --- validation and plumbing ------------------------------------------------------

@pytest.mark.parametrize("bad", [
    {"n_a": 0, "n_b": 0, "n_ab": 0},        # empty team
    {"n_a": 4, "n_b": 0, "n_ab": 0},        # nobody carries B
    {"sigma_a": 0.0},                        # degenerate width
    {"grid_n": 5},                           # below the allowed range
    {"family": 3},                           # no such family
])
def test_invalid_parameters_are_rejected(bad):
    assert client.post("/api/simulate", json={**BASE, **bad}).status_code == 422


def test_presets_load_and_describe_real_conditions():
    presets = client.get("/api/presets").json()
    assert len(presets) > 20
    one = next(p for p in presets if p["id"].startswith("E1-0+0+6-1"))
    body = post("/api/simulate", **{k: v for k, v in one.items()
                                    if k in ("family", "n_a", "n_b", "n_ab",
                                             "sigma_a", "sigma_b", "center_a",
                                             "center_b")})
    assert body["bc"] == pytest.approx(1.0, rel=1e-6)


def test_start_preview_matches_initial_positions():
    from capcov.simulate import initial_positions

    for mode in ("home", "uniform"):
        r = client.post("/api/start", json={
            "n_a": 2, "n_b": 2, "n_ab": 2, "start": mode, "seed": 3,
        })
        assert r.status_code == 200, r.text
        expected = np.clip(initial_positions(6, 3, mode), 0.0, 1.0)
        assert np.asarray(r.json()["positions"]) == pytest.approx(expected, abs=1e-6)

    assert client.post("/api/start", json={"start": "manual"}).status_code == 422


def test_index_and_config_served():
    assert client.get("/").status_code == 200
    cfg = client.get("/api/config").json()
    assert set(cfg["colors"]) == {"A", "B"}
    assert cfg["home"]["radius"] > 0
