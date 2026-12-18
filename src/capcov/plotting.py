"""The ten figures of the outline, drawn from the result tables.

Nothing here simulates: every figure reads ``results/results.csv``, the cached
trajectory ``.npz`` files, or rebuilds a density from its config. That keeps figure
work fast and guarantees the paper and the data cannot drift apart.

See ``style.py`` for the color roles and why each encoding is categorical, ordinal, or
sequential.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from .densities import DensityConfig, bhattacharyya
from .experiments import (
    DISPERSION_BCS,
    DISPERSION_SIGMAS,
    FAMILY2_SIGMAS,
    MAIN_SIGMA,
    OVERLAP_BCS,
    d_for_bc,
)
from .grid import Grid
from .partition import partition
from .draw import (
    density_legend,
    draw_densities,
    draw_partition_edges,
    draw_robots,
    errorline,
    robot_legend,
    square_axes,
)
from .style import (
    CAP_COLORS,
    CMAP_SEQ,
    COL_W,
    INK,
    INK_SECONDARY,
    MARKERS,
    MARKER_SIZES,
    PAGE_W,
    ramp,
    robot_types,
    use_paper_style,
)

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

FIXED_BUDGET_ORDER = ["6+6+0", "4+4+2", "2+2+4", "0+0+6"]
FIXED_COUNT_ORDER = ["6+6+0", "4+4+4", "2+2+8", "0+0+12"]
NESTED_ORDER = ["10+0+2", "8+0+4", "6+0+6", "4+0+8"]


# --- helpers ------------------------------------------------------------------------

def load() -> pd.DataFrame:
    return pd.read_csv(RESULTS / "results.csv")


def save(fig: plt.Figure, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / f"{name}.pdf"
    fig.savefig(out)
    fig.savefig(FIGURES / f"{name}.png")
    plt.close(fig)
    return out


def ab_count(team_name: str) -> int:
    """Number of AB robots in the team a row represents.

    The ``team`` column always names the *joint* team, so this is the right x-axis
    value for baseline rows too. Their own ``n_shared`` is 0 by construction -- an
    allocate-then-cover team has no shared robots -- so using that column instead
    collapses every baseline point onto x = 0.
    """
    return int(team_name.split("+")[2])


def agg(df: pd.DataFrame, by: list[str], col: str) -> pd.DataFrame:
    """Mean and standard deviation of ``col`` over seeds."""
    g = df.groupby(by)[col].agg(["mean", "std", "count"]).reset_index()
    return g.fillna({"std": 0.0})


# --- Figure 1: schematic ------------------------------------------------------------

def figure1() -> Path:
    """One team, both partitions: an AB robot owns a cell in each."""
    grid = Grid(200)
    dens = DensityConfig(1, MAIN_SIGMA, d_for_bc(0.25, MAIN_SIGMA)).build(grid)
    team_name = "2+2+2"
    types = robot_types(team_name)
    rng = np.random.default_rng(4)
    pos = np.clip(rng.normal([[0.35, 0.45], [0.3, 0.7], [0.72, 0.4], [0.7, 0.72],
                              [0.5, 0.3], [0.52, 0.62]], 0.02), 0.02, 0.98)

    carriers = {"A": [0, 1, 4, 5], "B": [2, 3, 4, 5]}
    fig, axes = plt.subplots(1, 2, figsize=(COL_W, COL_W * 0.56))
    for ax, k in zip(axes, ("A", "B")):
        draw_densities(ax, grid, dens)
        part = partition(grid, dens[k], pos[carriers[k]])
        draw_partition_edges(ax, grid, part.owner, CAP_COLORS[k], alpha=0.8)
        draw_robots(ax, pos, types)
        square_axes(ax, f"partition for capability {k}")
    robot_legend(fig, y=-0.14)
    fig.suptitle("")
    fig.tight_layout()
    return save(fig, "fig01_schematic")


# --- Figures 2 and 3: density families ----------------------------------------------

def figure2() -> Path:
    """Family 1 at the five overlap levels."""
    grid = Grid(200)
    fig, axes = plt.subplots(1, 5, figsize=(PAGE_W, PAGE_W / 5 * 1.18))
    for ax, bc in zip(axes, OVERLAP_BCS):
        cfg = DensityConfig(1, MAIN_SIGMA, d_for_bc(bc, MAIN_SIGMA))
        dens = cfg.build(grid)
        draw_densities(ax, grid, dens)
        got = bhattacharyya(dens["A"], dens["B"], grid)
        ax.plot([0.5], [0.05], "o", color=INK, markersize=4,
                markeredgecolor="white", markeredgewidth=0.6, zorder=6)
        square_axes(ax, f"BC = {got:.2f}")
    density_legend(fig, y=-0.08)
    fig.tight_layout()
    return save(fig, "fig02_density_family1")


def figure3() -> Path:
    """Family 2 (monitor and search) at the three sigma values."""
    grid = Grid(200)
    fig, axes = plt.subplots(1, 3, figsize=(PAGE_W * 0.72, PAGE_W * 0.72 / 3 * 1.18))
    for ax, sigma in zip(axes, FAMILY2_SIGMAS):
        dens = DensityConfig(2, sigma).build(grid)
        draw_densities(ax, grid, dens)
        got = bhattacharyya(dens["A"], dens["B"], grid)
        ax.plot([0.5], [0.5], "x", color=INK, markersize=5, markeredgewidth=1.2, zorder=6)
        ax.plot([0.5], [0.05], "o", color=INK, markersize=4,
                markeredgecolor="white", markeredgewidth=0.6, zorder=6)
        square_axes(ax, rf"$\sigma$ = {sigma:.2f},  BC = {got:.2f}")
    density_legend(fig, poi=True, y=-0.1)
    fig.tight_layout()
    return save(fig, "fig03_density_family2")


# --- Figure 4: final configurations -------------------------------------------------

def figure4(seed: int = 0) -> Path:
    """3 x 3 grid of E1 final configurations: team level by overlap level."""
    grid = Grid(100)
    teams = ["6+6+0", "2+2+4", "0+0+6"]
    bcs = [0.001, 0.5, 1.0]

    fig, axes = plt.subplots(3, 3, figsize=(PAGE_W * 0.78, PAGE_W * 0.78))
    for r, team in enumerate(teams):
        for c, bc in enumerate(bcs):
            ax = axes[r, c]
            d = d_for_bc(bc, MAIN_SIGMA)
            cfg = DensityConfig(1, MAIN_SIGMA, d)
            dens = cfg.build(grid)
            draw_densities(ax, grid, dens)

            f = RESULTS / "trajectories" / f"E1_{team}_f1_s{MAIN_SIGMA:g}_d{d:.4f}_seed{seed}.npz"
            if f.exists():
                z = np.load(f)
                pos, traj = z["positions"], z["trajectory"]
                for k, own in (("A", z["owner_A"]), ("B", z["owner_B"])):
                    draw_partition_edges(ax, grid, own, CAP_COLORS[k])
                draw_robots(ax, pos, robot_types(team), paths=traj)
            else:
                ax.text(0.5, 0.5, "no trajectory", ha="center", va="center",
                        color=INK_MUTED, transform=ax.transAxes)
            square_axes(ax)
            if r == 0:
                ax.set_title(f"BC = {bhattacharyya(dens['A'], dens['B'], grid):.2f}", pad=4)
            if c == 0:
                ax.set_ylabel(team, labelpad=6)
    robot_legend(fig, y=-0.015)
    fig.tight_layout()
    return save(fig, "fig04_final_configurations")


# --- Figure 5: penalty vs sharing, joint vs baseline --------------------------------

def figure5(df: pd.DataFrame) -> Path:
    """Total coupling penalty against the number of AB robots, joint and baseline."""
    joint = df[(df.experiment == "E1") & (df.controller == "joint")]
    base = df[(df.experiment == "E5") & (df.sweep == "fixed_budget")]

    fig, ax = plt.subplots(figsize=(COL_W, COL_W * 0.78))
    colors = ramp(len(OVERLAP_BCS))
    for color, bc in zip(colors, OVERLAP_BCS):
        for src, ls, mk, tag in ((joint, "-", "o", "joint"), (base, "--", "s", "baseline")):
            sel = src[src.bc_target == bc].copy()
            sel["n_ab"] = sel.team.map(ab_count)
            g = agg(sel, ["n_ab"], "rho").sort_values("n_ab")
            lab = f"BC = {sel.bc_grid.iloc[0]:.2f}" if tag == "joint" else "_nolegend_"
            errorline(ax, g.n_ab, g["mean"], g["std"], color, lab, ls=ls, marker=mk)

    ax.axhline(1.0, color=INK_SECONDARY, lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("AB robots in the fixed-budget team")
    ax.set_ylabel(r"total coupling penalty $\rho$")
    ax.set_xticks([0, 2, 4, 6])
    style_handles = [
        Line2D([], [], color=INK_SECONDARY, ls="-", marker="o", markersize=4, label="joint"),
        Line2D([], [], color=INK_SECONDARY, ls="--", marker="s", markersize=4, label="allocate-then-cover"),
    ]
    leg1 = ax.legend(loc="upper left", fontsize=6.5, ncol=1)
    ax.add_artist(leg1)
    ax.legend(handles=style_handles, loc="upper left", fontsize=6.5,
              bbox_to_anchor=(0.0, 0.72), handlelength=1.4, handletextpad=0.5)
    fig.tight_layout()
    return save(fig, "fig05_penalty_vs_sharing")


# --- Figure 6: cost vs BC, normalized by the disjoint team --------------------------

def figure6(df: pd.DataFrame) -> Path:
    """Total cost against BC, normalized by the disjoint team at the same BC."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.82, PAGE_W * 0.82 / 2 * 0.86),
                             sharey=True)
    panels = [
        ("E1", FIXED_BUDGET_ORDER, "(a) fixed sensor budget"),
        ("E2", FIXED_COUNT_ORDER, "(b) fixed robot count"),
    ]
    # A shared y axis leaves the right panel without tick labels, so the two plots
    # would otherwise butt together with nothing between them.
    for ax, (exp, order, title) in zip(axes, panels):
        # Panel (a) also carries the E1F refinement over BC in [0.80, 0.99], which is
        # where the crossover and ten-percent thresholds quoted in the text are read.
        exps = ("E1", "E1F") if exp == "E1" else (exp,)
        sub = df[df.experiment.isin(exps) & (df.controller == "joint")]
        ref = sub[sub.team == "6+6+0"].groupby("bc_target").H.mean()
        if exp == "E1":
            ax.axhline(1.10, color=INK_SECONDARY, lw=0.6, ls="--", zorder=1)
        for color, team in zip(ramp(len(order)), order):
            g = sub[sub.team == team].copy()
            g["norm"] = g.H / g.bc_target.map(ref)
            a = agg(g, ["bc_grid"], "norm").sort_values("bc_grid")
            errorline(ax, a.bc_grid, a["mean"], a["std"], color, team)
        ax.axhline(1.0, color=INK_SECONDARY, lw=0.6, ls=":", zorder=1)
        ax.set_xlabel("Bhattacharyya coefficient BC")
        ax.set_title(title, pad=4)
        ax.legend(fontsize=6.5, title="team", title_fontsize=6.5)
    axes[0].set_ylabel("total cost / disjoint-team cost")
    fig.tight_layout(w_pad=3.0)
    return save(fig, "fig06_cost_vs_overlap")


# --- Figure 7: penalty heatmaps -----------------------------------------------------

def figure7(df: pd.DataFrame) -> Path:
    """Total coupling penalty as BC by team level, for both sweeps."""
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.86, PAGE_W * 0.86 / 2 * 0.82),
                             gridspec_kw={"wspace": 0.30})
    panels = [
        ("E1", FIXED_BUDGET_ORDER, "(a) fixed sensor budget"),
        ("E2", FIXED_COUNT_ORDER, "(b) fixed robot count"),
    ]
    vals = []
    for exp, order, _ in panels:
        sub = df[(df.experiment == exp) & (df.controller == "joint")]
        vals.append(sub.groupby(["team", "bc_grid"]).rho.mean())
    vmin = min(v.min() for v in vals)
    vmax = max(v.max() for v in vals)

    for ax, (exp, order, title), _ in zip(axes, panels, vals):
        sub = df[(df.experiment == exp) & (df.controller == "joint")]
        piv = sub.pivot_table(index="team", columns="bc_grid", values="rho", aggfunc="mean")
        piv = piv.reindex(order)
        im = ax.imshow(piv.values, cmap=CMAP_SEQ, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"{c:.2f}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), piv.index)
        ax.grid(False)
        ax.set_xlabel("BC")
        ax.set_title(title, pad=4)
        # The mean is printed in every cell, so a light cell needs no contrast relief.
        mid = (vmin + vmax) / 2
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > mid else INK)
    axes[0].set_ylabel("team")
    fig.colorbar(im, ax=axes, label=r"total coupling penalty $\rho$", pad=0.02, fraction=0.045)
    return save(fig, "fig07_penalty_heatmaps")


# --- Figure 8: dispersion -----------------------------------------------------------

def figure8(df: pd.DataFrame) -> Path:
    """Penalty against sigma with BC held fixed: does overlap alone predict the effect?"""
    sub = df[(df.experiment == "E3") & (df.controller == "joint")]
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.82, PAGE_W * 0.82 / 2 * 0.86),
                             sharey=True)
    for ax, bc in zip(axes, DISPERSION_BCS):
        s = sub[sub.bc_target == bc]
        for color, team in zip(ramp(len(FIXED_BUDGET_ORDER)), FIXED_BUDGET_ORDER):
            a = agg(s[s.team == team], ["sigma"], "rho").sort_values("sigma")
            errorline(ax, a.sigma, a["mean"], a["std"], color, team)
        ax.axhline(1.0, color=INK_SECONDARY, lw=0.6, ls=":", zorder=1)
        ax.set_xlabel(r"density width $\sigma$")
        ax.set_xticks(list(DISPERSION_SIGMAS))
        ax.set_title(f"({'ab'[DISPERSION_BCS.index(bc)]}) BC = {bc:.2f}", pad=4)
    # The panels share a y axis, so the upper right of panel (b) is empty and one
    # legend there serves both without covering any line.
    axes[1].legend(fontsize=6.5, title="team", title_fontsize=6.5, loc="upper right",
                   handlelength=1.4, handletextpad=0.5, ncol=2)
    axes[0].set_ylabel(r"total coupling penalty $\rho$")
    fig.tight_layout()
    return save(fig, "fig08_dispersion")


# --- Figure 9: nested classes -------------------------------------------------------

def figure9(df: pd.DataFrame) -> Path:
    """Per-capability cost for the nested sweep, joint against baseline."""
    joint = df[(df.experiment == "E4") & (df.controller == "joint")]
    base = df[(df.experiment == "E5") & (df.sweep == "nested")]

    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.82, PAGE_W * 0.82 / 2 * 0.86))
    for ax, k in zip(axes, ("A", "B")):
        for color, bc in zip(ramp(len(OVERLAP_BCS)), OVERLAP_BCS):
            for src, ls, mk, tag in ((joint, "-", "o", "joint"), (base, "--", "s", "base")):
                s = src[src.bc_target == bc]
                if s.empty:
                    continue
                s = s.copy()
                s["n_ab"] = s.team.map(ab_count)
                a = agg(s, ["n_ab"], f"H_{k}").sort_values("n_ab")
                lab = f"BC = {s.bc_grid.iloc[0]:.2f}" if tag == "joint" else "_nolegend_"
                errorline(ax, a.n_ab, a["mean"], a["std"], color, lab, ls=ls, marker=mk)
        ax.set_xlabel("AB robots in the nested team")
        ax.set_xticks([2, 4, 6, 8])
        ax.set_title(f"({'ab'[k == 'B']}) capability {k}", pad=4)
        ax.set_ylabel(rf"cost $H_{k}$")
    axes[1].legend(fontsize=6.5, ncol=1, loc="upper right", handlelength=1.4,
                   handletextpad=0.5)
    handles = [
        Line2D([], [], color=INK_SECONDARY, ls="-", marker="o", markersize=4, label="joint"),
        Line2D([], [], color=INK_SECONDARY, ls="--", marker="s", markersize=4,
               label="allocate-then-cover"),
    ]
    axes[0].legend(handles=handles, fontsize=6.5, loc="upper left",
                   handlelength=1.4, handletextpad=0.5)
    fig.tight_layout()
    return save(fig, "fig09_nested")


# --- Figure 10: monitor and search --------------------------------------------------

def figure10(df: pd.DataFrame, seed: int = 0) -> Path:
    """(a) a family 2 configuration; (b) does the family 1 BC trend carry over?"""
    grid = Grid(100)
    fig, axes = plt.subplots(1, 2, figsize=(PAGE_W * 0.82, PAGE_W * 0.82 / 2 * 0.94))

    ax = axes[0]
    dens = DensityConfig(2, 0.10).build(grid)
    draw_densities(ax, grid, dens)
    f = RESULTS / "trajectories" / f"E7_2+2+4_f2_s0.1_d0.0000_seed{seed}.npz"
    if f.exists():
        z = np.load(f)
        for k, own in (("A", z["owner_A"]), ("B", z["owner_B"])):
            draw_partition_edges(ax, grid, own, CAP_COLORS[k])
        draw_robots(ax, z["positions"], robot_types("2+2+4"))
    ax.plot([0.5], [0.5], "x", color=INK, markersize=5, markeredgewidth=1.2, zorder=6)
    square_axes(ax, r"(a) 2+2+4 team, $\sigma$ = 0.10")

    ax = axes[1]
    f1 = df[(df.experiment == "E1") & (df.controller == "joint") & (df.team == "0+0+6")]
    a1 = agg(f1, ["bc_grid"], "rho").sort_values("bc_grid")
    errorline(ax, a1.bc_grid, a1["mean"], a1["std"], ramp(5)[3], "family 1 (two Gaussians)")
    f2 = df[(df.experiment == "E7") & (df.team == "0+0+6")]
    a2 = agg(f2, ["bc_grid", "sigma"], "rho").sort_values("bc_grid")
    ax.errorbar(a2.bc_grid, a2["mean"], yerr=a2["std"], color=CAP_COLORS["B"],
                ls="none", marker="D", markersize=5, capsize=2.0, elinewidth=0.7,
                markeredgecolor="white", markeredgewidth=0.6,
                label="family 2 (monitor and search)")
    for _, r in a2.iterrows():
        # Centered below the marker keeps the label off the descending family 1 curve.
        ax.annotate(rf"$\sigma$={r.sigma:.2f}", (r.bc_grid, r["mean"]),
                    textcoords="offset points", xytext=(0, -12), fontsize=6,
                    ha="center", color=INK_SECONDARY)
    ax.axhline(1.0, color=INK_SECONDARY, lw=0.6, ls=":", zorder=1)
    ax.set_xlabel("Bhattacharyya coefficient BC")
    ax.set_ylabel(r"total coupling penalty $\rho$")
    ax.set_title("(b) fully shared 0+0+6 team", pad=4)
    ax.legend(fontsize=6.5, loc="upper right")
    fig.tight_layout()
    robot_legend(fig, y=-0.08, poi=True)
    return save(fig, "fig10_monitor_search")


ALL = {
    "fig01": figure1, "fig02": figure2, "fig03": figure3, "fig04": figure4,
    "fig05": figure5, "fig06": figure6, "fig07": figure7, "fig08": figure8,
    "fig09": figure9, "fig10": figure10,
}
NEEDS_DF = {"fig05", "fig06", "fig07", "fig08", "fig09", "fig10"}


def make_all(which: list[str] | None = None) -> list[Path]:
    use_paper_style()
    df = load()
    out = []
    for name, fn in ALL.items():
        if which and name not in which:
            continue
        out.append(fn(df) if name in NEEDS_DF else fn())
        print(f"  {out[-1].relative_to(ROOT)}")
    return out
