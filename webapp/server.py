"""FastAPI app serving the interactive simulator.

Three endpoints and a static page. The density layer and the simulation are both
computed by ``capcov``; see ``webapp.adapters``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# Allow `uvicorn webapp.server:app` without going through webapp/__main__.py.
SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from capcov.densities import bhattacharyya, d_for_bc
from capcov.grid import Grid
from capcov.style import CAP_COLORS

from .adapters import (
    DensityRequest,
    SimRequest,
    StartRequest,
    build_densities,
    home_base,
    preview_start_positions,
    render_densities,
    run,
)

STATIC = Path(__file__).parent / "static"

app = FastAPI(title="Capability Coverage Simulator", docs_url="/api/docs")


@app.middleware("http")
async def no_store(request, call_next):
    """Never let the browser cache the page or its assets.

    This is a local development tool that is edited while it runs; a cached stylesheet
    silently showing yesterday's layout costs more than the bandwidth ever saves.
    """
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static"):
        response.headers["Cache-Control"] = "no-store, must-revalidate"
    return response


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/api/config")
def config() -> dict[str, Any]:
    """Constants the page needs so it never hard-codes a value capcov owns."""
    return {
        "colors": CAP_COLORS,
        "home": home_base(),
        "overlap_bc": [0.001, 0.25, 0.5, 0.75, 1.0],
        # Separations that realise each BC at the paper's default width, so the page
        # can offer "set overlap to..." without duplicating the inversion formula.
        "d_for_bc": {str(bc): d_for_bc(bc, 0.10) for bc in (0.001, 0.25, 0.5, 0.75, 1.0)},
    }


@app.post("/api/density")
def density(req: DensityRequest) -> dict[str, Any]:
    grid = Grid(req.grid_n)
    dens = build_densities(req, grid)
    return {
        "png": render_densities(dens, grid, req.px),
        "bc": bhattacharyya(dens["A"], dens["B"], grid),
    }


@app.post("/api/start")
def start_positions(req: StartRequest) -> dict[str, Any]:
    return {"positions": preview_start_positions(req)}


@app.post("/api/simulate")
def simulate(req: SimRequest) -> dict[str, Any]:
    return run(req)


@app.get("/api/presets")
def presets() -> list[dict[str, Any]]:
    """The paper's conditions, offered as starting points.

    Read from ``capcov.experiments`` rather than restated, so a change to a sweep shows
    up here automatically.
    """
    from capcov.experiments import MAIN_SIGMA, team_conditions

    out = []
    for c in team_conditions(["E1", "E2", "E4", "E7"]):
        if c["controller"] != "joint":
            continue
        n_a, n_b, n_ab = c["counts"]
        item = {
            "id": f"{c['experiment']}-{c['team']}-{c['bc_target']:g}",
            "label": f"{c['experiment']}  {c['team']}  "
                     + (f"BC≈{c['bc_target']:g}" if c["family"] == 1
                        else f"family 2, σ={c['sigma']:g}"),
            "experiment": c["experiment"],
            "family": c["family"],
            "n_a": n_a, "n_b": n_b, "n_ab": n_ab,
            "sigma_a": c["sigma"], "sigma_b": c["sigma"],
            "start": c["start"],
        }
        if c["family"] == 1:
            d = c["d"]
            item["center_a"] = [0.5 - d / 2.0, 0.5]
            item["center_b"] = [0.5 + d / 2.0, 0.5]
        else:
            item["poi"] = [0.5, 0.5]
        out.append(item)
    return out


app.mount("/static", StaticFiles(directory=STATIC), name="static")
