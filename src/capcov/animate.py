"""Animate a single deployment: robots, both Voronoi partitions, and the cost curve.

The static figures show where a team ends up. This shows how it gets there, which is
what makes the central behaviour legible -- at low overlap the shared robots do not
drift to a compromise point between the two densities, they commit to one and stay.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np

from .controller import partition_all
from .densities import DensityConfig
from .grid import Grid
from .draw import draw_densities, draw_partition_edges, robot_legend, square_axes
from .simulate import SimParams, run_episode
from .style import (
    CAP_COLORS,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    MARKERS,
    MARKER_SIZES,
    PAGE_W,
    robot_types,
    use_paper_style,
)
from .teams import make_team

WEIGHTS = {"A": 0.5, "B": 0.5}


def animate_run(
    team_name: str,
    cfg: DensityConfig,
    seed: int = 0,
    out: Path | None = None,
    grid_n: int = 100,
    fps: int = 20,
    max_frames: int = 220,
    tail: int = 40,
    dpi: int = 130,
    start: str = "home",
) -> Path:
    """Simulate one run and write an animation of it.

    Args:
        team_name: a team as "a+b+ab", e.g. "0+0+6".
        cfg: the density configuration to deploy into.
        seed: deployment seed.
        out: output path; the suffix picks the writer (.mp4 via ffmpeg, .gif via pillow).
        max_frames: long runs are subsampled to at most this many frames, so the video
            length stays roughly constant whether the run took 60 steps or 500.
        tail: how many past positions to draw as a motion trail.
    """
    use_paper_style()
    grid = Grid(grid_n)
    dens = cfg.build(grid)
    team = make_team(*(int(x) for x in team_name.split("+")))
    types = robot_types(team_name)

    res = run_episode(
        team, dens, WEIGHTS,
        SimParams(grid_n=grid_n, record_trajectory=True, start=start),
        seed=seed, grid=grid,
    )
    traj = res.trajectory
    n_steps = len(traj)
    frames = np.unique(np.linspace(0, n_steps - 1, min(max_frames, n_steps)).astype(int))

    fig = plt.figure(figsize=(PAGE_W * 0.86, PAGE_W * 0.86 * 0.50))
    # Explicit margins rather than tight_layout: the figure legend sits outside the
    # axes and tight_layout does not account for it under FuncAnimation.
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.30,
                          left=0.045, right=0.985, top=0.86, bottom=0.26)
    ax_map = fig.add_subplot(gs[0])
    ax_cost = fig.add_subplot(gs[1])

    # Cost panel is static apart from the moving cursor, so draw it once.
    steps = np.arange(len(res.total_history))
    ax_cost.plot(steps, res.cost_history["A"], color=CAP_COLORS["A"], lw=1.3,
                 label=r"$H_A$")
    ax_cost.plot(steps, res.cost_history["B"], color=CAP_COLORS["B"], lw=1.3,
                 label=r"$H_B$")
    ax_cost.plot(steps, res.total_history, color=INK, lw=1.6, label=r"$H$")
    ax_cost.set_xlabel("iteration")
    ax_cost.set_ylabel("locational cost")
    # Log scale: the deployment transient from the home base spans two orders of
    # magnitude, and on a linear axis it flattens the convergence that follows.
    ax_cost.set_yscale("log")
    ax_cost.legend(fontsize=7, ncol=3, loc="upper right")
    cursor = ax_cost.axvline(0, color=INK_SECONDARY, lw=0.9, ls="--")
    dot = ax_cost.plot([], [], "o", color=INK, markersize=4,
                       markeredgecolor="white", markeredgewidth=0.6)[0]

    def draw_frame(fi: int):
        step = frames[fi]
        pos = traj[step]
        ax_map.clear()
        draw_densities(ax_map, grid, dens)

        parts = partition_all(grid, dens, team, pos)
        for k, part in parts.items():
            draw_partition_edges(ax_map, grid, part.owner, CAP_COLORS[k], alpha=0.40)

        lo = max(0, step - tail)
        if step > lo:
            seg = traj[lo:step + 1]
            for i in range(seg.shape[1]):
                ax_map.plot(seg[:, i, 0], seg[:, i, 1], color=INK_MUTED, lw=0.7,
                            alpha=0.6, zorder=3)
        for t in ("A", "B", "AB"):
            sel = [i for i, x in enumerate(types) if x == t]
            if sel:
                ax_map.plot(pos[sel, 0], pos[sel, 1], MARKERS[t], color=INK,
                            markersize=MARKER_SIZES[t], markeredgecolor="white",
                            markeredgewidth=0.8, linestyle="none", zorder=5)
        square_axes(ax_map, f"{team_name}   iteration {step}")

        cursor.set_xdata([step, step])
        dot.set_data([step], [res.total_history[min(step, len(res.total_history) - 1)]])
        return ()

    bc = cfg.build(grid)
    from .densities import bhattacharyya
    bc_val = bhattacharyya(bc["A"], bc["B"], grid)
    fig.suptitle(
        f"BC = {bc_val:.2f}   ($\\sigma$ = {cfg.sigma:g}, family {cfg.family}, "
        f"seed {seed})   converged in {res.steps} steps",
        fontsize=8, y=0.97,
    )
    robot_legend(fig, y=0.005)

    w_px = int(round(fig.get_figwidth() * dpi))
    h_px = int(round(fig.get_figheight() * dpi))
    fig.set_size_inches((w_px + w_px % 2) / dpi, (h_px + h_px % 2) / dpi)

    anim = animation.FuncAnimation(fig, draw_frame, frames=len(frames), interval=1000 / fps)

    out = Path(out) if out else Path(f"figures/anim_{team_name}_bc{bc_val:.2f}_seed{seed}.mp4")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".gif":
        anim.save(out, writer="pillow", fps=fps, dpi=dpi)
    else:
        # h264 requires even frame dimensions, and figsize x dpi is not always even.
        # Padding up to the next even size keeps any figure geometry encodable.
        anim.save(out, writer="ffmpeg", fps=fps, dpi=dpi,
                  savefig_kwargs={"facecolor": "white"},
                  extra_args=["-crf", "20"])
    plt.close(fig)
    return out
