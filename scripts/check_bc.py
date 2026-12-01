#!/usr/bin/env python3
"""Report analytic vs grid-computed BC for every (sigma, d) pair the sweeps use.

The closed form BC = exp(-d^2 / 8 sigma^2) assumes Gaussians on an unbounded domain.
On the truncated, renormalized unit square the grid value drifts, and at large sigma
the separation needed for a low BC does not even fit inside Q. This script documents
both effects so the paper can report grid BC and flag the truncation.
"""

from __future__ import annotations

import _bootstrap  # noqa: F401

from capcov.densities import bc_analytic, bhattacharyya, d_for_bc, family1, family2
from capcov.experiments import (
    DISPERSION_BCS,
    DISPERSION_SIGMAS,
    FAMILY2_SIGMAS,
    MAIN_SIGMA,
    OVERLAP_BCS,
)
from capcov.grid import Grid


def main() -> None:
    grid = Grid(100)
    print(f"grid: {grid.n} x {grid.n}\n")

    print("Family 1 -- main overlap sweep (E1, E2, E4, E6)")
    print(f"{'BC target':>10} {'sigma':>6} {'d':>7} {'BC grid':>9} {'rel err':>9}  fits in Q")
    rows = [(bc, MAIN_SIGMA) for bc in OVERLAP_BCS]
    rows += [("--", None)]
    rows += [(bc, s) for s in DISPERSION_SIGMAS for bc in DISPERSION_BCS]
    for bc, sigma in rows:
        if sigma is None:
            print("\nFamily 1 -- dispersion sweep (E3)")
            print(f"{'BC target':>10} {'sigma':>6} {'d':>7} {'BC grid':>9} {'rel err':>9}  fits in Q")
            continue
        d = d_for_bc(bc, sigma)
        phi = family1(grid, sigma, d)
        got = bhattacharyya(phi["A"], phi["B"], grid)
        rel = (got - bc) / bc if bc else float("nan")
        fits = "yes" if d <= 1.0 else "NO -- does not fit"
        print(f"{bc:>10.3f} {sigma:>6.2f} {d:>7.4f} {got:>9.4f} {rel:>+8.1%}  {fits}")

    print("\nFamily 2 -- monitor and search (E7); overlap is set by sigma alone")
    print(f"{'sigma':>6} {'BC grid':>9}")
    for sigma in FAMILY2_SIGMAS:
        phi = family2(grid, sigma)
        print(f"{sigma:>6.2f} {bhattacharyya(phi['A'], phi['B'], grid):>9.4f}")

    print("\nSeparations that do NOT fit in Q (excluded from the sweeps):")
    any_bad = False
    for sigma in DISPERSION_SIGMAS:
        for bc in OVERLAP_BCS:
            d = d_for_bc(bc, sigma)
            if d > 1.0:
                any_bad = True
                print(f"  sigma={sigma:.2f}, BC={bc:.3f} needs d={d:.3f} > 1")
    if not any_bad:
        print("  (none)")


if __name__ == "__main__":
    main()
