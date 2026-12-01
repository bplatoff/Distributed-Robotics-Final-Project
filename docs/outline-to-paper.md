# From the proposal outline to the paper

`MEAM6240_Project_Outline.docx` (13 November 2026) is the approved project outline. This
file maps every section of it to where that content now lives, and records the places
where the implemented work **departs** from the outline, with the reason.

Read it as the provenance record: the outline is what was promised, `paper/` is what was
delivered, and the middle column says where to look.

## Section map

| Outline section | Where it lives now | Status |
|---|---|---|
| Title, Abstract | `paper/main.tex` (title block, `abstract`) | Written; numbers injected from `numbers.tex` |
| 1.1 Motivation | `paper/sections/01_introduction.tex` | Scaffold + `% TODO` prose |
| 1.2 Problem Statement | `01_introduction.tex` | Scaffold + `% TODO` prose |
| 1.3 Research Questions Q1–Q4 | `01_introduction.tex` | Written verbatim |
| 1.4 Contributions | `01_introduction.tex` | Written, **plus one new item** (see D4) |
| 2.1–2.4 Related Work | `paper/sections/02_related_work.tex` | Scaffold + `% TODO` prose; all 8 refs in `refs.bib` |
| 3.1 Environment, Robots, Capabilities | `03_method.tex` §III-A; code in `src/capcov/grid.py`, `teams.py` | Written |
| 3.2 Capability-Based Locational Cost | `03_method.tex` eq. (1); code in `partition.py` | Written |
| 3.3 Distributed Controller | `03_method.tex` eq. (2); code in `controller.py` | Written — **see D1** |
| 3.4 Team Configurations (Table 1) | `03_method.tex`; `teams.py: SWEEPS`; `paper/tables/table1_teams.tex` | Generated |
| 3.5 Density Overlap and Dispersion | `03_method.tex` §III-E; code in `densities.py` | Written — **see D2** |
| 4.1 Simulation Setup (Table 2) | `04_experiments.tex`; `simulate.py: SimParams`; `table2_parameters.tex` | Generated |
| 4.2 Metrics | `04_experiments.tex` eq. (3); code in `metrics.py` | Written — **see D3, D4** |
| 4.3 Experiments E0–E7 | `04_experiments.tex`; `experiments.py` | All run — **plus E1F, see D5** |
| 5.1 Validation (E0) | `05_results.tex` §V-A | Result stated |
| 5.2 Effect of Capability Sharing | `05_results.tex` §V-B; Figures 4, 5 | Result stated — **see D6** |
| 5.3 Effect of Density Overlap | `05_results.tex` §V-C; Figures 6, 7 | Result stated |
| 5.4 Effect of Density Dispersion | `05_results.tex` §V-D; Figure 8 | Result stated |
| 5.5 Nested Capability Classes | `05_results.tex` §V-E; Figure 9 | Result stated |
| 5.6 Sensitivity to Start Position | `05_results.tex` §V-F | Result stated |
| 5.7 Monitor and Search Densities | `05_results.tex` §V-G; Figure 10 | Result stated — **see D7** |
| Table 3 summary | `paper/tables/table3_summary.tex` | Generated |
| 6.1–6.4 Discussion | `paper/sections/06_discussion.tex` | Scaffold + `% TODO` prose |
| 7 Conclusion, Future Work | `paper/sections/07_conclusion.tex` | Scaffold + `% TODO` prose |
| Acknowledgments (AI use) | `paper/main.tex` | Written, per course policy |
| References [1]–[8] | `paper/refs.bib` | All 8 entered |

## Figure and table map

Every outline placeholder has a generated artifact. Figures come from
`scripts/make_figures.py`, tables from `scripts/make_tables.py`.

| Outline placeholder | File | Builder |
|---|---|---|
| Figure 1 schematic | `figures/fig01_schematic.pdf` | `plotting.figure1` |
| Figure 2 family 1 densities | `fig02_density_family1.pdf` | `figure2` |
| Figure 3 family 2 densities | `fig03_density_family2.pdf` | `figure3` |
| Figure 4 final configurations | `fig04_final_configurations.pdf` | `figure4` |
| Figure 5 penalty vs sharing | `fig05_penalty_vs_sharing.pdf` | `figure5` |
| Figure 6 cost vs BC | `fig06_cost_vs_overlap.pdf` | `figure6` |
| Figure 7 penalty heatmaps | `fig07_penalty_heatmaps.pdf` | `figure7` |
| Figure 8 dispersion | `fig08_dispersion.pdf` | `figure8` |
| Figure 9 nested classes | `fig09_nested.pdf` | `figure9` |
| Figure 10 monitor and search | `fig10_monitor_search.pdf` | `figure10` |
| Table 1 team configurations | `paper/tables/table1_teams.tex` | `make_tables.table1` |
| Table 2 simulation parameters | `table2_parameters.tex` | `table2` |
| Table 3 summary of results | `table3_summary.tex` | `table3` |

## Departures from the outline

Each of these is a deliberate change, implemented and documented in the code. They are
the things to mention in the paper rather than quietly absorb.

**D1 — Controller form (outline §3.3).**
The outline writes the raw gradient step `u_i = -κ Σ_k w_k M_i^k (p_i - C_i^k)`. The
reported results use the equivalent *normalized* move-to-centroid form, which targets the
mass-weighted average of the robot's own cell centroids. With the partition fixed the
cost is quadratic in `p_i` and minimized exactly at that target, so monotone descent
holds for any gain in (0, 1] and any step clip, with nothing to tune. The raw form is
implemented behind `law="gradient"`: it needs 1451 steps where the normalized form needs
165, and at κ = 50 it loses monotonicity and fails to converge within 2000 steps.

**D2 — Grid BC is reported, not the target BC (outline §3.5).**
`BC = exp(-d²/8σ²)` is the unbounded-domain result. On the truncated, renormalized unit
square the grid value drifts: under 0.1% at σ = 0.05 and 0.10, but +4.9% at σ = 0.15,
BC = 0.25. Separations `d` are chosen from the closed form and the **grid-computed** BC
is reported everywhere. `scripts/check_bc.py` prints both. The same truncation makes
BC ≈ 0 unreachable at σ = 0.15 (it would need d = 1.115 > 1), which is why the dispersion
sweep uses only BC ∈ {0.25, 0.75} — consistent with the outline, now with the reason.

**D3 — Paired reference costs (outline §4.2).**
The outline defines the coupling-penalty denominator as "a team of n_k identical robots
... started from the same home base". A reference drawing its *own* start positions
settles into a different local minimum, injecting 5–10% noise into every penalty: the
disjoint 6+6+0 team, which is its own reference by construction, scored 0.96 to 1.10
instead of 1. The denominator is therefore computed **paired** — the n_k carriers of
capability k are re-simulated covering φ_k alone from the exact positions they held in
the team. The 6+6+0 team then scores exactly 1, which doubles as a correctness check on
the whole pipeline. E0 is still run standalone to report reference costs in Table 3.

Relatedly, E0 is larger than the outline's "6 and 12 identical robots": the penalty needs
a reference at every n_k across the sweeps (n ∈ {2,4,6,8,10,12}) and for each density
configuration. `experiments.reference_conditions` derives the required set automatically.

**D4 — New metric: allocation (not in the outline).**
`metrics.allocation` records which capability each shared robot actually ends up serving,
the resulting effective robot count per capability, and an imbalance. This was added
because the outline's "compromise distance" assumes shared robots settle *between* the
density peaks, and they do not (see D6). Added as a contribution bullet in §I-D.

**D5 — New experiment: E1F (not in the outline).**
The five canonical overlap levels are too coarse to answer two questions the outline
poses: "the BC value at which sharing stops costing coverage" (Abstract) and "the BC
range in which 6 two-sensor robots perform within 10% of 12 one-sensor robots" (§6.2).
Both resolved only to "BC = 1". E1F refines the fixed-budget sweep over
BC ∈ {0.80, 0.85, 0.90, 0.94, 0.97, 0.99}, giving crossover at **BC = 0.99** and the 10%
band at **BC ≥ 0.90**.

**D6 — E5 result reverses the outline's expectation (outline §4.3, §5.2).**
The outline frames E5 as showing "what the joint controller gains over allocating robots
first and covering second." At BC ≈ 0 the joint controller **loses** at every shared team
level. At low overlap it does not position shared robots between the peaks — each robot
commits to one, so the team produces a discrete *allocation*. That allocation is a
local-minimum choice, unbalanced in 37% of deployments (a 4+4+2 team can send both AB
robots to A, leaving B with four effective robots). The baseline is balanced by
construction. From BC = 0.25 upward the joint controller wins, by a margin growing to
0.81 in ρ at BC = 1. The Figure 5 lines therefore **cross**.

**D7 — E7 result reverses the outline's expectation (outline §5.7).**
The outline expects the family 2 penalty to land "close to the family 1 value at the same
BC". It lands **0.02 to 0.53 below** it. The search density is near its maximum over most
of Q, so a shared robot placed anywhere still owns useful B mass, whereas in family 1 a
robot at the A peak owns almost none. Conclusion: BC predicts the cost of sharing well
*within* a density family but does not transfer *across* families.

**D9 — The implemented cost is NOT the cost of Santos et al. (outline §2.2, §3.2, §6.3).**
This is the most consequential departure, found on checking the paper against the code
(2026-12-01). The outline says "The control method follows [2]" and describes "one
density per sensor type, robots carry subsets of sensors, and Voronoi cells for each
sensor are computed among the robots that have it." The second half is what this project
implements; it is not what [2] does.

| | Santos et al. 2018 | This project |
|---|---|---|
| Density a robot responds to | one composite `φ_s(i) = ⊕_{j∈s(i)} φ_j` (sum or max over its sensors) | no composition; the robot acts in each capability separately |
| Partition | **one** Voronoi tessellation over all N robots | **one per capability**, among its carriers |
| Cells per robot | 1 | one per capability carried |
| Leibniz domain terms | do **not** cancel — adjacent cells hold different densities | **cancel** — all cells in a partition share `φ_k` |
| Extra gradient terms | boundary-disagreement line integrals `μ_ij(ρ_ij − p_i) − μ_ji(ρ_ji − p_i)` | none |
| Extra cost term | `H_O` over all of D, blended by regularizer σ (they use σ = 0.9) | none |
| Per-capability cost | not separable — fused into composites | measured directly; the object of study |

Both are legitimate models of the same problem. The per-capability formulation is a
*restriction*: it applies when each sensor's importance stays its own objective rather
than being fused. In exchange it is simpler (no boundary terms, no regularizer), it keeps
`H_A` and `H_B` separately measurable — without which this study has nothing to measure —
and it structurally avoids the failure [2] reports for its coordination cost alone, where
a robot carrying sensor j is stranded in low-`φ_j` territory by Delaunay neighbours that
do not carry j.

So the §3.3 claim that "the boundary terms cancel" is correct *for this formulation*, and
correct precisely because of the per-capability partitioning. The paper now says so in
§III-C (`sec:formulation-relation`) rather than claiming to follow [2]; §II-B describes
[2] accurately; §VI-C compares the two settings; and the abstract no longer says
"following Santos et al."

**D8 — Local-minimum noise floor (relevant to outline §6.4).**
Mixed teams (4+4+2, 2+2+4) scatter 3–5% in ρ even at BC = 1, where sharing provably costs
nothing: their global optimum has ρ = 1, reached by co-locating each A-only robot with a
B-only one, but gradient descent from a random deployment does not find it. Differences
below ~5% are not findings. Only 6+6+0 at any BC, and 0+0+6 at BC = 1, are exact.
