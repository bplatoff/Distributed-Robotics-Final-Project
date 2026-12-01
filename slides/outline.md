# Capability-Based Coverage Control — talk outline

Target: ~12 minutes. Every number below is in `paper/numbers.tex`; every figure is in
`figures/`. Regenerate with `scripts/analysis.py` and `scripts/make_figures.py`.

---

## 1. Motivation (1 slide, ~1 min)
- A search team: some robots carry only a camera, others a camera **and** a gas sensor.
- Each sensor type is needed in **different places** → coverage must be measured
  per capability, not per robot.
- A robot with two sensors can stand in only one place.
- **The question:** when robots share capabilities, does coverage improve or degrade,
  and what decides which?

## 2. Method (2 slides, ~3 min)
- **Figure 1** — one Voronoi partition per capability, taken among the robots carrying
  it. An AB robot owns a cell in *each* partition.
- Cost: `H = Σ_k w_k H_k`, each `H_k` the usual locational cost over `φ_k`.
- Controller: move toward the **mass-weighted average of your own cell centroids**.
  - Reduces exactly to Cortés et al. for a single-capability robot.
  - Monotone descent for any gain in (0,1] and any step clip — no tuning. Say this is
    why we use the normalized form rather than the raw gradient step.
- **Figure 2** — overlap is a knob: the Bhattacharyya coefficient, BC ∈ [0, 1].

## 3. Research questions (1 slide, ~1 min)
Q1 cost of sharing · Q2 effect of overlap · Q3 effect of dispersion · Q4 nested classes.

## 4. Results (4 slides, ~5 min)
- **Figure 4** — what the teams actually do. Lead with the bottom-left panel: at BC ≈ 0
  the six AB robots **split three and three**. They do not sit between the peaks.
- **Figure 6 / Figure 7** — the headline.
  - Fixed budget: penalty 1.87 at BC ≈ 0, falling to 1 only at BC = 0.99.
  - Fixed count: upgrading always helps, most at high BC (down to 0.55× cost).
  - Six two-sensor robots match twelve one-sensor robots only for **BC ≥ 0.90**.
- **Figure 8** — dispersion does nothing once BC is fixed (spread 0.029 vs noise 0.017).
  Overlap alone predicts the effect of sharing *within* a family.
- **Figure 5** — the surprise, and the slide to spend time on. The allocate-then-cover
  baseline **beats** the joint controller at BC ≈ 0 and loses badly from BC = 0.25 up.
  Mechanism: the joint controller's allocation is a local-minimum choice, unbalanced in
  **37%** of deployments; the baseline is balanced by construction.

## 5. The rule, and where it breaks (1 slide, ~1.5 min)
- Within a density family, BC predicts the cost of sharing well.
- **Figure 10b** — across families it does not: the monitor-and-search pair pays up to
  0.53 less than two Gaussians at the same BC.
- The quantity that actually matters is how much of a capability's mass a shared robot
  can still claim from wherever it settles. BC captures that only for similarly shaped
  densities.

## 6. Limitations and future work (1 slide, ~0.5 min)
- Local minima: mixed teams scatter 3–5% even where sharing provably costs nothing.
- Two capabilities, equal weights, convex environment, static known densities.
- Next: an explicit allocation step to remove the unbalanced minima; sensor quality;
  a third capability.

---

## Backup slides
- Figure 9 — nested classes: B needs 4 AB robots to reach parity with A at BC ≈ 0.
- Figure 3 — family 2 densities, and why BC rises with σ there.
- Validation: the 6+6+0 team is its own reference and scores exactly 1; the 0+0+6 team
  at BC = 1 reduces to six-robot Lloyd and also scores exactly 1.
- Table 2 — simulation parameters.
