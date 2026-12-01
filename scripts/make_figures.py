#!/usr/bin/env python3
"""Regenerate the paper figures from results/results.csv.

    python scripts/make_figures.py --all
    python scripts/make_figures.py fig04 fig05
"""

from __future__ import annotations

import argparse

import _bootstrap

_bootstrap.require("pandas")

from capcov.plotting import ALL, make_all


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("figures", nargs="*", help=f"any of {', '.join(ALL)}")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    which = None if args.all or not args.figures else args.figures
    print("writing figures:")
    make_all(which)


if __name__ == "__main__":
    main()
