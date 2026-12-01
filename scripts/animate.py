#!/usr/bin/env python3
"""Render an animation of one deployment.

Examples:
    # the headline behaviour: six AB robots split between two disjoint densities
    python scripts/animate.py --team 0+0+6 --bc 0.001

    # the same team when the densities coincide
    python scripts/animate.py --team 0+0+6 --bc 1.0

    # a mixed team, as a GIF
    python scripts/animate.py --team 2+2+4 --bc 0.25 --out figures/mixed.gif

    # the monitor-and-search pair
    python scripts/animate.py --team 2+2+4 --family 2 --sigma 0.10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from capcov.animate import animate_run
from capcov.densities import DensityConfig, d_for_bc


# (team, family, sigma, BC target, output stem, what it shows)
PRESETS = [
    ("0+0+6", 1, 0.10, 0.001, "anim_shared_disjoint",
     "six AB robots split three and three: the controller allocates, it does not compromise"),
    ("0+0+6", 1, 0.10, 1.000, "anim_shared_identical",
     "the same team on one density: sharing is free, penalty exactly 1"),
    ("4+4+2", 1, 0.10, 0.001, "anim_mixed_disjoint",
     "a mixed team whose two AB robots can land unbalanced on one capability"),
    ("2+2+4", 2, 0.10, 0.000, "anim_monitor_search",
     "monitor and search: A-only holds the point of interest, the rest spread out"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", default="0+0+6", help='team as "a+b+ab" (default 0+0+6)')
    ap.add_argument("--bc", type=float, default=0.001,
                    help="target Bhattacharyya coefficient, family 1 only")
    ap.add_argument("--family", type=int, default=1, choices=[1, 2])
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", default="home", choices=["home", "uniform"])
    ap.add_argument("--grid", type=int, default=100)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--max-frames", type=int, default=220)
    ap.add_argument("--out", default=None, help=".mp4 (ffmpeg) or .gif (pillow)")
    ap.add_argument("--all", action="store_true",
                    help="render the preset set of four contrasting runs")
    args = ap.parse_args()

    if args.all:
        for team, family, sigma, bc, name, note in PRESETS:
            cfg = (DensityConfig(1, sigma, d_for_bc(bc, sigma)) if family == 1
                   else DensityConfig(2, sigma))
            out = animate_run(team, cfg, seed=args.seed,
                              out=Path(f"figures/{name}.mp4"), fps=args.fps)
            print(f"  {out}\n      {note}")
        return

    cfg = (DensityConfig(1, args.sigma, d_for_bc(args.bc, args.sigma))
           if args.family == 1 else DensityConfig(2, args.sigma))

    out = animate_run(
        args.team, cfg, seed=args.seed, out=Path(args.out) if args.out else None,
        grid_n=args.grid, fps=args.fps, max_frames=args.max_frames, start=args.start,
    )
    print(f"wrote {out}  ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
