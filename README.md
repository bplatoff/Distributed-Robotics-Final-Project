# Capability-Based Coverage Control for Heterogeneous Multi-Robot Teams

MEAM 6240 (Distributed Robotics) final project, University of Pennsylvania, Fall 2026.

## Focus

Robot teams often mix sensor payloads, and each sensing capability is needed in
different parts of the environment. This project measures coverage **per capability**
and asks:

> When robots share capabilities, does coverage improve or degrade, and how does that
> depend on how much the capabilities' importance densities overlap?

A robot carrying two sensors can only be in one place. It should serve both
capabilities well when the densities overlap and poorly when they are far apart.

## Approach

- **Model:** a known 2D environment, two capabilities (A and B), each with its own
  density, and three robot types: A-only, B-only, and AB.
- **Controller:** each capability has its own Voronoi partition among the robots that
  carry it, following Cortés et al. (2004) and Santos et al. (2018). A robot moves
  toward the mass-weighted average of its own cell centroids, which reduces exactly to
  move-to-centroid for a single-capability robot and is monotone for any gain in (0, 1].
- **Overlap measure:** the Bhattacharyya coefficient, BC = Σ √(φ_A φ_B) over the grid.

## Headline results

| Question | Answer |
|---|---|
| Cost of sharing at BC ≈ 0 (fixed budget) | penalty **1.87** for a fully shared team |
| When does sharing stop costing coverage? | only at **BC = 0.99** |
| 6 two-sensor vs 12 one-sensor robots | within 10% only for **BC ≥ 0.90** |
| Does dispersion matter at fixed BC? | **No** — spread 0.029 against noise 0.017 |
| Nested classes | B is covered worse; needs **4** AB robots to reach parity with A |

Two results run against the project proposal's expectations:

1. **The controller allocates rather than compromises.** At low overlap a shared robot
   commits to one density peak instead of settling between the two. That allocation is
   a local-minimum choice and is unbalanced in **37%** of deployments, so a simple
   allocate-then-cover baseline *beats* the joint controller at BC ≈ 0. The joint
   controller wins from BC = 0.25 upward, by a growing margin.
2. **BC does not transfer across density families.** The monitor-and-search pair pays
   up to **0.53** less penalty than two Gaussians at the same BC, because its search
   density is spread over the whole environment.

## Layout

```
src/capcov/     grid, densities, teams, partition, controller, simulate,
                metrics, experiments, runner, plotting, style
scripts/        run_experiment.py  make_figures.py  make_tables.py
                analysis.py  cross_checks.py  check_bc.py
tests/          100 tests covering the method's invariants
docs/           outline-to-paper.md -- maps the proposal to what was built
references/     reference PDFs (gitignored; see references/README.md)
paper/          IEEE-style LaTeX source; figures and numbers are generated, not typed
slides/         talk outline
results/        generated: results.csv, references.csv, trajectories/ (gitignored)
figures/        generated: fig01..fig10 as PDF and PNG (gitignored)
```

## Reproducing

```bash
conda env create -f environment.yml && conda activate capcov
python -m pytest tests/ -q                       # 100 tests
python scripts/check_bc.py                       # analytic vs grid BC for every (σ, d)
python scripts/run_experiment.py all --procs 8   # ~2000 runs, a few minutes
python scripts/cross_checks.py                   # 18 invariants over the results
python scripts/make_figures.py --all
python scripts/make_tables.py
python scripts/analysis.py                       # derived numbers → paper/numbers.tex
python scripts/animate.py --all                  # animations of four contrasting runs
cd paper && latexmk -pdf main.tex
```

Experiments are resumable and deterministic in their seeds: re-running skips conditions
already present in the result tables, and `--no-resume` forces a recompute.

## Interactive simulator

```bash
python -m webapp          # -> http://127.0.0.1:8000
```

A locally hosted page for exploring the model: drag the density centres and the robots,
set the team and controller, and watch the team settle with the Voronoi partitions drawn
live. Densities are rendered by the same function that draws Figures 2 and 3, and the API
is tested to reproduce `run_episode` exactly, so the app cannot become a second,
diverging implementation. See `webapp/README.md`.

Needs `fastapi` and `uvicorn`; everything else in the repo does not.

## Visualizing a run

The static figures show where a team ends up; the animator shows how it gets there,
which is what makes the central behaviour legible. Each run renders in about five
seconds as an MP4 (ffmpeg) or GIF, with the evolving Voronoi partitions, motion trails,
and the per-capability cost curves on a log axis beside them.

```bash
python scripts/animate.py --all                      # the four runs worth seeing
python scripts/animate.py --team 0+0+6 --bc 0.001    # one run
python scripts/animate.py --team 2+2+4 --bc 0.25 --out figures/mixed.gif
python scripts/animate.py --team 2+2+4 --family 2 --sigma 0.10
python scripts/animate.py --team 0+0+6 --bc 0.5 --start uniform --seed 3
```

The preset set:

| File | What it shows |
|---|---|
| `anim_shared_disjoint.mp4` | Six AB robots split three and three between the two peaks — the controller **allocates**, it does not compromise. |
| `anim_shared_identical.mp4` | The same team on one density: every robot serves both, penalty exactly 1. |
| `anim_mixed_disjoint.mp4` | A 4+4+2 team whose two AB robots both commit to A, leaving B four effective robots. The cost curves visibly separate. |
| `anim_monitor_search.mp4` | Monitor-and-search: the A-only robots hold the point of interest while the rest spread out. |

Videos are gitignored; regenerate with the commands above.

## Notes on method

- **Paired references.** The coupling penalty's denominator re-simulates a capability's
  carriers covering that density alone *from the same start positions they had in the
  team*. An unpaired reference injects 5–10% noise, enough that the disjoint 6+6+0 team
  — which is its own reference by construction — scored 0.96 to 1.10 instead of 1. With
  pairing it scores exactly 1, which doubles as a correctness check.
- **Grid BC is reported, not the target.** BC = exp(−d²/8σ²) is the unbounded-domain
  result; on the truncated unit square it drifts by up to 5% at σ = 0.15. We choose `d`
  from the closed form and report the grid value. `scripts/check_bc.py` prints both.
- **Noise floor.** Mixed teams scatter 3–5% even at BC = 1 where sharing provably costs
  nothing, because gradient descent does not find the co-located global optimum.
  Differences smaller than that are not findings.
