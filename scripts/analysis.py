#!/usr/bin/env python3
"""Derived numbers the Discussion quotes, computed rather than read off a plot.

Each number is written to paper/numbers.tex as a LaTeX macro so the prose cannot
drift from the data: the paper says \\CrossoverBC, not a hand-typed figure.
"""

from __future__ import annotations

from pathlib import Path

import _bootstrap

_bootstrap.require("pandas")

import numpy as np
import pandas as pd

from capcov.plotting import FIXED_BUDGET_ORDER, RESULTS, ab_count

ROOT = Path(__file__).resolve().parents[1]
macros: dict[str, str] = {}


def emit(name: str, value: str, note: str) -> None:
    macros[name] = value
    print(f"  {name:<24} {value:<28} {note}")


def crossover_bc(df: pd.DataFrame) -> None:
    """Lowest BC at which the fully shared team matches the disjoint team within 1 SD.

    The disjoint team is its own reference, so its rho is exactly 1; the test is
    therefore whether the shared team's mean rho comes within one of its own standard
    deviations of 1.
    """
    # E1F refines the high-overlap range, where the crossover actually sits.
    sub = df[df.experiment.isin(["E1", "E1F"]) & (df.controller == "joint")
             & (df.team == "0+0+6")]
    g = sub.groupby("bc_grid").rho.agg(["mean", "std"]).sort_index()
    hit = g[(g["mean"] - g["std"]) <= 1.0]
    bc = hit.index.min() if len(hit) else float("nan")
    emit("CrossoverBC", f"{bc:.2f}",
         "BC where 0+0+6 matches the disjoint team within 1 SD")
    row = g.loc[bc]
    emit("CrossoverRho", f"{row['mean']:.3f}", f"its penalty there (SD {row['std']:.3f})")

    lo = g.index.min()
    emit("PenaltyAtZeroBC", f"{g.loc[lo, 'mean']:.2f}",
         f"0+0+6 penalty at BC = {lo:.2f}")
    emit("PenaltyAtFullBC", f"{g.loc[g.index.max(), 'mean']:.2f}",
         "0+0+6 penalty at BC = 1")


def within_ten_percent(df: pd.DataFrame) -> None:
    """BC range where 6 two-sensor robots stay within 10% of 12 one-sensor robots."""
    sub = df[df.experiment.isin(["E1", "E1F"]) & (df.controller == "joint")
             & (df.team == "0+0+6")]
    g = sub.groupby("bc_grid").rho.mean().sort_index()
    ok = g[g <= 1.10]
    rng = f"BC $\\ge$ {ok.index.min():.2f}" if len(ok) else "never"
    emit("WithinTenPercentBC", rng,
         "range where 6 AB robots are within 10% of 12 single-sensor robots")


def baseline_crossover(df: pd.DataFrame) -> None:
    """Where the joint controller overtakes the allocate-then-cover baseline."""
    j = df[(df.experiment == "E1") & (df.controller == "joint")]
    b = df[(df.experiment == "E5") & (df.sweep == "fixed_budget")]
    jm = j[j.team == "0+0+6"].groupby("bc_grid").rho.mean()
    bm = b[b.team == "0+0+6"].groupby("bc_grid").rho.mean()
    wins = (jm < bm)
    first = wins[wins].index.min()
    emit("BaselineCrossoverBC", f"{first:.2f}",
         "lowest BC at which joint beats allocate-then-cover")
    lo = jm.index.min()
    emit("BaselineGapAtZero", f"{jm.loc[lo] - bm.loc[lo]:+.3f}",
         f"joint minus baseline at BC = {lo:.2f} (positive = baseline better)")
    hi = jm.index.max()
    emit("BaselineGapAtOne", f"{bm.loc[hi] - jm.loc[hi]:.2f}",
         "baseline minus joint at BC = 1 (joint advantage)")


def allocation_imbalance(df: pd.DataFrame) -> None:
    """How often the joint controller lands on an unbalanced allocation."""
    sub = df[(df.experiment == "E1") & (df.controller == "joint")
             & (df.team != "6+6+0") & (df.bc_target == 0.001)]
    frac = float((sub.alloc_imbalance > 0).mean())
    emit("ImbalanceFractionZeroBC", f"{100 * frac:.0f}\\%",
         "shared-team runs with an unbalanced allocation at BC approx 0")


def dispersion_effect(df: pd.DataFrame) -> None:
    """Does sigma matter once BC is fixed?"""
    sub = df[(df.experiment == "E3") & (df.controller == "joint") & (df.team == "0+0+6")]
    spreads = []
    for bc, g in sub.groupby("bc_target"):
        m = g.groupby("sigma").rho.mean()
        sd = g.groupby("sigma").rho.std().mean()
        spreads.append((m.max() - m.min(), sd))
    worst = max(s[0] for s in spreads)
    typ_sd = float(np.mean([s[1] for s in spreads]))
    emit("DispersionSpread", f"{worst:.3f}",
         "largest penalty change across sigma at fixed BC")
    emit("DispersionSD", f"{typ_sd:.3f}", "typical within-condition SD for comparison")


def nested_gap(df: pd.DataFrame) -> None:
    """How many AB robots B needs to reach A's coupling penalty, in the nested sweep."""
    sub = df[(df.experiment == "E4") & (df.controller == "joint")].copy()
    sub["n_ab"] = sub.team.map(ab_count)
    lo = sub[sub.bc_target == 0.001].groupby("n_ab")[["rho_A", "rho_B"]].mean()
    emit("NestedRhoBAtTwo", f"{lo.loc[2, 'rho_B']:.2f}",
         "capability B penalty with 2 AB robots at BC approx 0")
    emit("NestedRhoAAtTwo", f"{lo.loc[2, 'rho_A']:.2f}", "capability A penalty there")
    reach = lo[lo.rho_B <= lo.rho_A]
    emit("NestedAbForParity",
         f"{int(reach.index.min())}" if len(reach) else "more than 8",
         "AB robots needed for B to match A at BC approx 0")


def family2_gap(df: pd.DataFrame) -> None:
    """Does BC predict the penalty across density families?"""
    f1 = df[(df.experiment == "E1") & (df.controller == "joint") & (df.team == "0+0+6")]
    g1 = f1.groupby("bc_grid").rho.mean().sort_index()
    f2 = df[(df.experiment == "E7") & (df.team == "0+0+6")]
    g2 = f2.groupby("bc_grid").rho.mean().sort_index()
    gaps = [np.interp(bc, g1.index, g1.values) - rho for bc, rho in g2.items()]
    emit("FamilyTwoGapMax", f"{max(gaps):.2f}",
         "most family 2 falls below the family 1 curve at the same BC")
    emit("FamilyTwoGapMin", f"{min(gaps):.2f}", "least it falls below")

    # Express the worst gap against the noise it has to beat, and against the whole
    # range the penalty spans, so the paper can say how big a miss it is.
    sd = df[df.experiment.isin(["E1", "E1F"]) & (df.controller == "joint")
            & (df.team == "0+0+6")].groupby("bc_grid").rho.std()
    g1_full = df[df.experiment.isin(["E1", "E1F"]) & (df.controller == "joint")
                 & (df.team == "0+0+6")].groupby("bc_grid").rho.mean()
    rng = g1_full.max() - g1_full.min()
    emit("FamilyTwoGapInSD", f"{max(gaps) / sd.mean():.0f}",
         "worst gap as a multiple of the typical within-condition SD")
    emit("FamilyTwoGapPctRange", f"{100 * max(gaps) / rng:.0f}\\%",
         "worst gap as a share of the penalty's full range")
    emit("FamilyTwoAgreeBC", f"{max(g2.index):.2f}",
         "BC by which the two families agree to within noise")


def family2_uniformity() -> None:
    """How flat family 2's search density actually is.

    Quoted in Section III-E to justify describing it as a sheet with a hole rather
    than a graded inverse, and in Section V-G to explain why sharing is cheap there.
    """
    from capcov.densities import family2
    from capcov.grid import Grid

    grid = Grid(200)
    flats = []
    for sigma in (0.05, 0.10, 0.15):
        b = family2(grid, sigma)["B"]
        flats.append(float((b >= 0.95 * b.max()).mean()))
    emit("FamilyTwoFlatTight", f"{100 * flats[0]:.0f}\\%",
         "share of Q within 5% of max(phi_B) at sigma = 0.05")
    emit("FamilyTwoFlatWide", f"{100 * flats[-1]:.0f}\\%",
         "the same at sigma = 0.15")


def colocation_at_full_overlap(df: pd.DataFrame) -> None:
    """Does finding the co-located configuration explain the BC = 1 scatter?

    When the two densities coincide, a mixed team's optimum places each A-only robot
    on top of a B-only one, so both capabilities see the same Lloyd configuration.
    Gradient descent finds that arrangement only sometimes, and this measures whether
    the runs that find it are exactly the runs that reach rho = 1.

    Needs the saved trajectories, which are regenerable but not committed; skipped
    with a note if they are absent.
    """
    from capcov.plotting import RESULTS

    sub = df[(df.experiment == "E1") & (df.controller == "joint")
             & (df.team == "2+2+4") & (df.bc_target == 1.0)]
    pairs, rhos = [], []
    for seed in sorted(sub.seed.unique()):
        f = RESULTS / "trajectories" / f"E1_2+2+4_f1_s0.1_d0.0000_seed{seed}.npz"
        if not f.exists():
            print("  (skipped co-location analysis: trajectories not present)")
            return
        pos = np.load(f)["positions"]
        clusters: list[list[int]] = []
        for i, q in enumerate(pos):
            for c in clusters:
                if np.linalg.norm(q - pos[c[0]]) < 5e-3:
                    c.append(i)
                    break
            else:
                clusters.append([i])
        pairs.append(sum(1 for c in clusters if len(c) > 1))
        rhos.append(float(sub[sub.seed == seed].rho.iloc[0]))

    pairs_a, rhos_a = np.array(pairs), np.array(rhos)
    full = pairs_a == pairs_a.max()
    emit("ColocatedFraction", f"{full.sum()}/{len(full)}",
         "runs that find the fully co-located configuration at BC = 1")
    emit("ColocatedRho", f"{rhos_a[full].mean():.3f}", "their mean penalty")
    emit("UncolocatedRho", f"{rhos_a[~full].mean():.3f}", "the other runs' mean penalty")
    emit("ColocatedCorr", f"{np.corrcoef(pairs_a, rhos_a)[0, 1]:+.2f}",
         "correlation between pairs formed and penalty")


def settling_behaviour(df: pd.DataFrame) -> None:
    """Where shared robots actually end up, quoted in the Results narrative."""
    e1 = df[(df.experiment == "E1") & (df.controller == "joint") & (df.team == "0+0+6")]
    for bc, tag in ((0.001, "Zero"), (0.5, "Half")):
        g = e1[e1.bc_target == bc]
        emit(f"CompromiseAt{tag}BC", f"{g.compromise_mean.mean():.3f}",
             f"mean AB-robot compromise distance at BC approx {bc}")

    nested = df[(df.experiment == "E4") & (df.controller == "joint")
                & (df.bc_target == 0.001)]
    lo = nested[nested.team == "10+0+2"]
    emit("NestedCompromiseA", f"{lo.compromise_A.mean():.2f}",
         "AB robots' distance to their A centroid, nested, 2 AB, BC approx 0")
    emit("NestedCompromiseB", f"{lo.compromise_B.mean():.2f}", "and to their B centroid")
    emit("NestedCoveredBTwo", f"{lo.covered_B.mean():.2f}",
         "fraction of B covered with 2 AB robots")
    hi = nested[nested.team == "4+0+8"]
    emit("NestedCoveredBEight", f"{hi.covered_B.mean():.2f}", "and with 8")
    emit("NestedCoveredATwo", f"{lo.covered_A.mean():.2f}",
         "fraction of A covered with 2 AB robots")

    f2 = df[(df.experiment == "E7") & (df.controller == "joint")
            & (df.team == "2+2+4") & (df.sigma == 0.05)]
    emit("FamilyTwoCompromiseA", f"{f2.compromise_A.mean():.2f}",
         "AB robots' distance to their A centroid on family 2, sigma = 0.05")
    emit("FamilyTwoCompromiseB", f"{f2.compromise_B.mean():.3f}",
         "and to their B centroid -- they serve the search density")


def main() -> None:
    df = pd.read_csv(RESULTS / "results.csv")
    print("derived numbers:")
    crossover_bc(df)
    within_ten_percent(df)
    baseline_crossover(df)
    allocation_imbalance(df)
    dispersion_effect(df)
    nested_gap(df)
    family2_gap(df)
    family2_uniformity()
    colocation_at_full_overlap(df)
    settling_behaviour(df)

    out = ROOT / "paper" / "numbers.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["% Generated by scripts/analysis.py -- do not edit by hand."]
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote paper/numbers.tex ({len(macros)} macros)")


if __name__ == "__main__":
    main()
