"""Translate HTTP request parameters into capcov objects, and results back into JSON.

All the modelling lives in ``capcov``. This module's only job is to be a faithful,
boring adapter: it must not make a decision the batch pipeline would make differently,
because then the app and the paper would disagree.
"""

from __future__ import annotations

import base64
import io
from dataclasses import replace
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field, model_validator

# capcov is on sys.path via webapp/__main__.py (or conftest for the tests).
from capcov.densities import bhattacharyya, family2, gaussian_pair
from capcov.grid import Grid
from capcov.metrics import allocation, coupling_penalty, covered_mass_fractions
from capcov.runner import reference_costs
from capcov.simulate import HOME_CENTER, HOME_RADIUS, SimParams, initial_positions, run_episode
from capcov.teams import make_team

Point = tuple[float, float]


class SimRequest(BaseModel):
    """Every knob the app exposes, validated in one place."""

    # --- densities -------------------------------------------------------------
    family: Literal[1, 2] = 1
    center_a: Point = (0.3335, 0.5)
    center_b: Point = (0.6665, 0.5)
    sigma_a: float = Field(0.10, gt=0.005, le=0.5)
    sigma_b: float = Field(0.10, gt=0.005, le=0.5)
    poi: Point = (0.5, 0.5)          # family 2 only

    # --- team ------------------------------------------------------------------
    n_a: int = Field(0, ge=0, le=20)
    n_b: int = Field(0, ge=0, le=20)
    n_ab: int = Field(6, ge=0, le=20)
    weight_a: float = Field(0.5, ge=0.0, le=1.0)
    weight_b: float = Field(0.5, ge=0.0, le=1.0)

    # --- deployment --------------------------------------------------------------
    start: Literal["home", "uniform", "manual"] = "home"
    seed: int = Field(0, ge=0, le=10_000)
    positions: list[Point] | None = None   # required when start == "manual"

    # --- controller / integration -------------------------------------------------
    grid_n: int = Field(100, ge=20, le=200)
    law: Literal["centroid", "gradient"] = "centroid"
    kappa: float = Field(1.0, gt=0.0, le=200.0)
    max_step: float = Field(0.01, gt=0.0, le=0.2)
    tol: float = Field(1e-4, gt=0.0, le=1e-1)
    max_iter: int = Field(600, ge=1, le=2000)
    sensing_radius: float = Field(0.1, gt=0.0, le=1.0)

    # --- extras ---------------------------------------------------------------
    compute_rho: bool = True

    @model_validator(mode="after")
    def _check(self) -> "SimRequest":
        if self.n_a + self.n_b + self.n_ab < 1:
            raise ValueError("the team needs at least one robot")
        if self.family == 1 and self.n_a + self.n_ab == 0:
            raise ValueError("no robot carries capability A")
        if self.family == 1 and self.n_b + self.n_ab == 0:
            raise ValueError("no robot carries capability B")
        if self.start == "manual":
            n = self.n_a + self.n_b + self.n_ab
            if not self.positions or len(self.positions) != n:
                raise ValueError(
                    f"start='manual' needs exactly {n} positions, got "
                    f"{0 if not self.positions else len(self.positions)}"
                )
        return self


class DensityRequest(BaseModel):
    """The subset of parameters that determine the density layer."""

    family: Literal[1, 2] = 1
    center_a: Point = (0.3335, 0.5)
    center_b: Point = (0.6665, 0.5)
    sigma_a: float = Field(0.10, gt=0.005, le=0.5)
    sigma_b: float = Field(0.10, gt=0.005, le=0.5)
    poi: Point = (0.5, 0.5)
    grid_n: int = Field(100, ge=20, le=200)
    px: int = Field(560, ge=120, le=1600)    # rendered size in pixels


class StartRequest(BaseModel):
    """Parameters that determine seed-derived starting robot positions."""

    n_a: int = Field(0, ge=0, le=20)
    n_b: int = Field(0, ge=0, le=20)
    n_ab: int = Field(6, ge=0, le=20)
    start: Literal["home", "uniform"] = "home"
    seed: int = Field(0, ge=0, le=10_000)


def preview_start_positions(req: StartRequest) -> list[list[float]]:
    """Initial robot positions for previewing a deployment before running."""
    n = req.n_a + req.n_b + req.n_ab
    if n == 0:
        return []
    pos = initial_positions(n, req.seed, req.start)
    return np.clip(pos, 0.0, 1.0).round(6).tolist()


def build_densities(req: DensityRequest | SimRequest, grid: Grid) -> dict[str, np.ndarray]:
    """The density pair for a request. The single place families are dispatched."""
    if req.family == 2:
        # Family 2's shape is set by one width; sigma_a is the monitoring density's.
        return family2(grid, req.sigma_a, poi=tuple(req.poi))
    return gaussian_pair(
        grid, tuple(req.center_a), req.sigma_a, tuple(req.center_b), req.sigma_b
    )


def sim_params(req: SimRequest) -> SimParams:
    return SimParams(
        grid_n=req.grid_n, kappa=req.kappa, max_step=req.max_step, tol=req.tol,
        max_iter=req.max_iter, law=req.law, sensing_radius=req.sensing_radius,
        start="home" if req.start == "manual" else req.start,
        record_trajectory=True,
    )


def start_positions(req: SimRequest) -> np.ndarray:
    """Where the robots begin: drawn from the seed, or placed by hand in the app."""
    n = req.n_a + req.n_b + req.n_ab
    if req.start == "manual":
        return np.clip(np.asarray(req.positions, dtype=float), 0.0, 1.0)
    return initial_positions(n, req.seed, req.start)


def render_densities(densities: dict[str, np.ndarray], grid: Grid, px: int) -> str:
    """The density layer as a transparent PNG, base64-encoded.

    Rendered by ``capcov.draw.draw_densities`` -- the same function that draws Figures 2
    and 3, including its concentrated-versus-diffuse logic -- so the app cannot drift
    from the paper. It costs about 11 ms, which is fast enough to refresh while a centre
    is being dragged.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from capcov.draw import draw_densities
    from capcov.style import use_paper_style

    use_paper_style()
    dpi = 100
    fig = plt.figure(figsize=(px / dpi, px / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    draw_densities(ax, grid, densities)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_axis_off()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", transparent=True, dpi=dpi)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def run(req: SimRequest) -> dict[str, Any]:
    """Simulate one deployment and package everything the page needs to draw it."""
    grid = Grid(req.grid_n)
    densities = build_densities(req, grid)
    team = make_team(req.n_a, req.n_b, req.n_ab)
    weights = {"A": req.weight_a, "B": req.weight_b}
    params = sim_params(req)
    start = start_positions(req)

    res = run_episode(team, densities, weights, params, seed=req.seed,
                      grid=grid, positions=start)

    active = team.active_capabilities()
    costs = {k: float(res.parts[k].cost) for k in active}
    covered = covered_mass_fractions(grid, densities, team, res.positions,
                                     req.sensing_radius)
    alloc = allocation(team, res, weights)

    out: dict[str, Any] = {
        "trajectory": np.asarray(res.trajectory, dtype=float).round(6).tolist(),
        "types": [("AB" if len(c) > 1 else next(iter(c))) for c in team.caps],
        "carriers": {k: team.carriers(k).tolist() for k in active},
        "cost_history": {k: res.cost_history[k].round(8).tolist() for k in active},
        "total_history": res.total_history.round(8).tolist(),
        "centroids": {k: res.parts[k].centroid.round(6).tolist() for k in active},
        # (frames, n_carriers, 2) per capability, aligned with "trajectory".
        "centroid_trajectory": {
            k: res.extras["centroid_trajectory"][k].round(5).tolist() for k in active
        },
        "steps": int(res.steps),
        "converged": bool(res.converged),
        "monotone": bool((np.diff(res.total_history) <= 1e-12).all()),
        "bc": bhattacharyya(densities["A"], densities["B"], grid),
        "costs": costs,
        "H": float(sum(weights[k] * costs[k] for k in active)),
        "covered": covered,
        "allocation": {
            "primary": alloc["primary"],
            "imbalance": int(alloc["imbalance"]),
            "n_split": int(alloc["n_split"]),
            **{f"n_eff_{k}": int(alloc[f"n_eff_{k}"]) for k in active},
        },
        "start": np.asarray(start, dtype=float).round(6).tolist(),
    }

    if req.compute_rho:
        refs = reference_costs(team, start, densities, params, grid, seed=req.seed)
        rho = coupling_penalty(costs, refs, weights)
        out["references"] = refs
        out["rho"] = {("total" if k == "total" else k): v for k, v in rho.items()}
    return out


def home_base() -> dict[str, Any]:
    return {"center": list(HOME_CENTER), "radius": HOME_RADIUS}
