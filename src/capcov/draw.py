"""Drawing primitives shared by the static figures and the animator.

This module deliberately depends on nothing but NumPy and Matplotlib. The figure
functions in ``plotting`` need pandas to read the result tables, but the animator does
not read them at all -- it simulates and draws. Keeping these helpers here means
``scripts/animate.py`` runs in a bare NumPy + Matplotlib environment instead of failing
on an import it never uses.
"""

from __future__ import annotations

import matplotlib.colors as mcolors
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D

from .grid import Grid
from .style import (
    CAP_COLORS,
    GRID,
    INK,
    INK_MUTED,
    INK_SECONDARY,
    MARKER_ORDER,
    MARKER_SIZES,
    MARKERS,
    TYPE_LABELS,
)


def draw_densities(ax, grid: Grid, dens: dict[str, np.ndarray], fill: bool = True) -> None:
    """Both densities over Q, A in blue and B in orange.

    Two representations, chosen by how concentrated the density is, because one
    representation cannot honestly serve both shapes used in this project.

    A *concentrated* density (every family 1 Gaussian, and family 2's monitoring
    density) gets filled contours: its structure is a peak, and contours show it.

    A *diffuse* density gets a tint whose opacity tracks the density value, plus a
    single outline at half maximum. Family 2's search density is the case in point: it
    is a near-uniform sheet with a hole punched at the point of interest -- 95% of Q
    sits within 5% of its maximum at sigma = 0.05. Contouring it puts every level
    inside a radius of 0.09, which draws rings hugging the point of interest and reads
    as "B is concentrated at the centre", the exact opposite of the truth, while the
    flat region holding ~94% of B's mass gets no ink at all. The tint shows the sheet
    and leaves the hole visibly empty.
    """
    for k in ("A", "B"):
        img = grid.as_image(dens[k])
        levels = np.linspace(img.max() * 0.08, img.max(), 5)
        # Classify on how much of Q sits at the ceiling. This separates the two shapes
        # cleanly: every peaked density used here scores under 0.01, every diffuse one
        # over 0.57, so the 0.20 threshold has two orders of magnitude of margin. An
        # earlier test on "area above 8% of max" was too tight and misfiled the
        # sigma = 0.15 Gaussian, which is broad but still plainly a peak.
        concentrated = float((img >= 0.95 * img.max()).mean()) < 0.20

        if concentrated:
            if fill:
                ax.contourf(grid.axis, grid.axis, img, levels=levels,
                            colors=CAP_COLORS[k], alpha=0.13, extend="neither")
            ax.contour(grid.axis, grid.axis, img, levels=levels,
                       colors=CAP_COLORS[k], linewidths=0.4, alpha=0.75)
            continue

        span = img.max() - img.min()
        if span <= 0:
            continue
        rgb = mcolors.to_rgb(CAP_COLORS[k])
        rgba = np.zeros(img.shape + (4,))
        rgba[..., :3] = rgb
        rgba[..., 3] = 0.22 * (img - img.min()) / span
        ax.imshow(rgba, origin="lower", extent=(0, 1, 0, 1), interpolation="bilinear",
                  zorder=1)
        # One outline at half maximum marks the edge of the hole.
        ax.contour(grid.axis, grid.axis, img, levels=[img.min() + 0.5 * span],
                   colors=CAP_COLORS[k], linewidths=0.5, alpha=0.8)


def draw_partition_edges(ax, grid: Grid, owner: np.ndarray, color: str,
                         alpha: float = 0.45) -> None:
    """Voronoi cell boundaries for one capability.

    Drawn as a masked image overlay rather than scattered points, so the boundaries
    read as continuous hairlines at print size instead of dotted trails.
    """
    img = owner.reshape(grid.n, grid.n).astype(np.int32)
    edges = np.zeros(img.shape, dtype=bool)
    edges[:, :-1] |= img[:, :-1] != img[:, 1:]
    edges[:-1, :] |= img[:-1, :] != img[1:, :]
    overlay = np.ma.masked_where(~edges, np.ones(img.shape))
    ax.imshow(overlay, extent=(0, 1, 0, 1), origin="lower",
              cmap=mcolors.ListedColormap([color]), vmin=0, vmax=1,
              alpha=alpha, interpolation="nearest", zorder=2)


def draw_robots(ax, positions: np.ndarray, types: list[str],
                paths: np.ndarray | None = None, mark_overlap: bool = True,
                tol: float = 5e-3) -> None:
    """Robots as shape-coded markers in a single ink, with optional deployment paths.

    Shape carries robot type so the color channel stays with the densities. Types are
    drawn largest first and at graded sizes so that co-located robots nest and stay
    individually visible, and any location holding more than one robot is labelled
    with a count. Both matter when the densities coincide: there each A-only robot
    settles exactly onto a B-only robot, and without this the panel appears to show
    half the team.
    """
    if paths is not None:
        for i in range(paths.shape[1]):
            ax.plot(paths[:, i, 0], paths[:, i, 1], color=INK_MUTED,
                    lw=0.45, alpha=0.55, zorder=3, label="_nolegend_")

    for t in MARKER_ORDER:
        sel = [i for i, x in enumerate(types) if x == t]
        if not sel:
            continue
        ax.plot(positions[sel, 0], positions[sel, 1], MARKERS[t], color=INK,
                markersize=MARKER_SIZES[t], markeredgecolor="white",
                markeredgewidth=0.7, linestyle="none", zorder=5,
                label="_nolegend_")

    if not mark_overlap:
        return
    # Greedy clustering is enough here: robots either coincide to within numerical
    # tolerance or are far apart, with nothing in between.
    clusters: list[list[int]] = []
    for i, p in enumerate(positions):
        for c in clusters:
            if np.linalg.norm(p - positions[c[0]]) < tol:
                c.append(i)
                break
        else:
            clusters.append([i])
    multi = [c for c in clusters if len(c) > 1]
    if not multi:
        return
    # Final configurations pack tightly -- nearest-neighbour spacing is about 0.14 of
    # the panel, against markers already 8-13pt across -- so a fixed label offset lands
    # on a neighbouring robot. Place each label in whichever of eight directions is
    # furthest from any other robot, and give it a white halo so it stays legible
    # where even the best direction is tight.
    angles = np.deg2rad(np.arange(0, 360, 45))
    radius = 0.085
    for c in multi:
        here = positions[c[0]]
        others = np.array([q for j, q in enumerate(positions) if j not in c])
        cands = here + radius * np.column_stack([np.cos(angles), np.sin(angles)])
        inside = ((cands > 0.04) & (cands < 0.96)).all(axis=1)
        if others.size:
            clearance = np.linalg.norm(cands[:, None, :] - others[None, :, :],
                                       axis=2).min(axis=1)
        else:
            clearance = np.full(len(cands), np.inf)
        clearance = np.where(inside, clearance, -np.inf)
        best = cands[int(np.argmax(clearance))]
        ax.annotate(
            f"$\\times${len(c)}", best, ha="center", va="center", fontsize=6,
            color=INK, zorder=7,
            path_effects=[pe.withStroke(linewidth=1.8, foreground="white")],
        )


def square_axes(ax, title: str = "") -> None:
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(GRID)
    if title:
        ax.set_title(title, pad=3)


def robot_legend(fig, ncol: int = 3, y: float = 0.0, poi: bool = False) -> None:
    """Legend for a figure with robots deployed into it.

    Use ``density_legend`` instead for a figure that only illustrates the densities.
    """
    handles = [
        Line2D([], [], marker=MARKERS[t], color=INK, linestyle="none",
               markersize=MARKER_SIZES[t], markeredgecolor="white",
               markeredgewidth=0.7, label=TYPE_LABELS[t])
        for t in ("A", "B", "AB")
    ]
    handles += [
        Line2D([], [], color=CAP_COLORS["A"], lw=1.2, label=r"density $\phi_A$"),
        Line2D([], [], color=CAP_COLORS["B"], lw=1.2, label=r"density $\phi_B$"),
    ]
    if poi:
        handles.append(Line2D([], [], marker="x", color=INK, linestyle="none",
                              markersize=5, markeredgewidth=1.2,
                              label="point of interest"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, y))


def density_legend(fig, poi: bool = False, y: float = 0.0) -> None:
    """Legend for a figure showing densities only, with no robots deployed.

    Figures 2 and 3 illustrate the density families; nothing is deployed into them, so
    the robot-type markers do not belong. They are also actively misleading there: the
    home base is drawn as a black dot, which is the same mark as an A-only robot.
    """
    handles = [
        Line2D([], [], color=CAP_COLORS["A"], lw=1.2, label=r"density $\phi_A$"),
        Line2D([], [], color=CAP_COLORS["B"], lw=1.2, label=r"density $\phi_B$"),
    ]
    if poi:
        handles.append(Line2D([], [], marker="x", color=INK, linestyle="none",
                              markersize=5, markeredgewidth=1.2,
                              label="point of interest"))
    handles.append(Line2D([], [], marker="o", color=INK, linestyle="none",
                          markersize=4, markeredgecolor="white", markeredgewidth=0.6,
                          label="home base"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, y))


def errorline(ax, x, mean, sd, color, label, ls="-", marker="o") -> None:
    ax.errorbar(x, mean, yerr=sd, color=color, ls=ls, marker=marker,
                markersize=4.0, lw=1.4, capsize=2.0, elinewidth=0.7,
                markeredgecolor="white", markeredgewidth=0.5, label=label)


