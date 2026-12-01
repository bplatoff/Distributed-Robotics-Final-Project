# Interactive simulator

A locally hosted page for exploring capability-based coverage control: drag the density
centres and the robots, set the team and controller parameters, and watch the team settle
with the Voronoi partitions drawn live.

```bash
conda activate capcov          # needs fastapi + uvicorn
python -m webapp               # -> http://127.0.0.1:8000, opens a browser
python -m webapp --port 9000 --no-browser --reload
```

## What it is, and what it is not

The browser owns **none** of the model. Parameters go to the server, the server runs
`capcov`, and the page draws what comes back. The density layer is rendered by
`capcov.draw.draw_densities` — the same function behind Figures 2 and 3 — so the app
cannot drift from the paper visually, and `tests/test_webapp.py` asserts that
`/api/simulate` reproduces `run_episode` called directly on the same inputs.

If a number here disagrees with the paper, that is a bug, not a different model.

The one thing computed in the browser is the Voronoi overlay, because shipping a
partition for every animation frame would cost far more than recomputing it from a dozen
points. Note the consequence: the **simulation** integrates on the discretised grid, as
the paper does, while the **overlay** draws exact polygons. At display size they differ
by well under a pixel, and the page says so in a footnote.

## Why there is no streaming

A full run takes 0.1–0.6 s and the resulting trajectory is about 9 KB. The server
therefore computes the whole run on each click and sends it in one response; the page
animates and scrubs locally. That is simpler than a WebSocket, and scrubbing comes free.

## Endpoints

| Route | Purpose |
|---|---|
| `POST /api/density` | the paper-accurate density layer as a PNG, plus the grid BC (~11 ms) |
| `POST /api/simulate` | one run: trajectory, cost history, metrics, allocation, ρ |
| `GET /api/presets` | the E1/E2/E4/E7 conditions, read from `capcov.experiments` |
| `GET /api/config` | colours and the home base, taken from `capcov` so nothing is hard-coded twice |
| `GET /api/docs` | generated OpenAPI docs |

## Things worth trying

- **Set BC to 0 with a `0+0+6` team.** The six shared robots split three and three
  between the peaks rather than settling between them. That is the allocation result.
- **Drag one centre away from the other.** Watch the allocation readout: it is often
  *unbalanced*, e.g. `effective: A=4 B=2`, and ρ_B rises well above ρ_A.
- **Set BC to 1.** ρ falls to 1 — sharing costs nothing when the densities coincide.
- **Use a `6+6+0` team at any BC.** ρ is exactly 1.000; the team is its own reference,
  so this doubles as a correctness check on the whole stack.
- **Set σ_A and σ_B differently.** The paper's E3 only varied dispersion symmetrically,
  which makes ρ invariant almost by construction. Asymmetric widths are the case that
  design could not reach.
