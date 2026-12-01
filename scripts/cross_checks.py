#!/usr/bin/env python3
"""Invariant checks over the finished result tables.

These are the checks that would catch a silent bug in the controller, the partition,
or the reference pairing. Each one is a property that must hold no matter what the
experiments turn up, so a failure here means the pipeline is wrong rather than the
finding being surprising.
"""

from __future__ import annotations

import sys
from pathlib import Path

import _bootstrap

_bootstrap.require("pandas")

import numpy as np
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"

failures: list[str] = []
notes: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))
    if not ok:
        failures.append(name)


def main() -> None:
    df = pd.read_csv(RESULTS / "results.csv")
    ref = pd.read_csv(RESULTS / "references.csv")
    print(f"results.csv: {len(df)} rows   references.csv: {len(ref)} rows\n")

    print("Numerical health")
    check("every run converged before the iteration cap", bool(df.converged.all()),
          f"max steps {df.steps.max()}")
    check("cost non-increasing in every run", bool(df.monotone.all()))
    check("cost non-increasing in every reference run", bool(ref.monotone.all()))
    check("no NaN in costs or penalties",
          not df[["H", "H_A", "H_B", "rho", "rho_A", "rho_B"]].isna().any().any())
    check("all costs positive", bool((df[["H", "H_A", "H_B"]] > 0).all().all()))

    # The 6+6+0 identity is exact only up to the stopping rule: a joint run iterates
    # until *every* robot has settled, so whichever capability converges first takes a
    # few extra steps and lands marginally below its own reference. The residual is
    # largest where the two densities are nearly identical and the two sub-teams'
    # convergence times differ most -- 3.5e-4 at BC = 0.99, versus under 5e-5 across
    # the rest of the sweep. Even the worst case is two orders of magnitude below the
    # few-percent local-minimum noise floor.
    STOP_TOL = 1e-3

    print("\nStructural identities (exact to the stopping rule)")
    dis = df[(df.team == "6+6+0") & (df.controller == "joint")]
    check("disjoint 6+6+0 team has rho 1 at every condition",
          bool(np.allclose(dis.rho, 1.0, atol=STOP_TOL)),
          f"n={len(dis)}, max|rho-1|={np.abs(dis.rho - 1).max():.2e} (tol {STOP_TOL:g})")
    dis_b = df[(df.team == "6+6+0") & (df.controller == "baseline")]
    check("6+6+0 baseline is identical to its joint run",
          bool(np.allclose(dis_b.rho, 1.0, atol=STOP_TOL)), f"n={len(dis_b)}")

    full = df[(df.team == "0+0+6") & (df.controller == "joint")
              & (df.bc_target == 1.0) & (df.family == 1)]
    check("fully shared 0+0+6 team has rho exactly 1 at BC = 1",
          bool(np.allclose(full.rho, 1.0, atol=1e-9)),
          f"n={len(full)}, max|rho-1|={np.abs(full.rho - 1).max():.2e}")

    check("H is the weighted sum of the per-capability costs",
          bool(np.allclose(df.H, 0.5 * df.H_A + 0.5 * df.H_B)))
    check("rho_k equals H_k over its paired reference",
          bool(np.allclose(df.rho_A, df.H_A / df.H_ref_A))
          and bool(np.allclose(df.rho_B, df.H_B / df.H_ref_B)))

    print("\nBounds and monotonicity")
    check("covered mass fractions lie in [0, 1]",
          bool(((df.covered_A.between(0, 1)) & (df.covered_B.between(0, 1))).all()))
    # rho < 1 is not forbidden: both the team and its reference settle into local
    # minima, so a team can occasionally find a better configuration for one
    # capability than the dedicated reference run did. What must hold is that no team
    # does so systematically.
    check("no team beats its dedicated reference on average",
          bool((df[df.controller == "joint"].groupby("team").rho.mean() >= 1 - STOP_TOL).all()),
          f"lowest team mean rho = {df[df.controller == 'joint'].groupby('team').rho.mean().min():.6f}")

    e1 = df[(df.experiment == "E1") & (df.controller == "joint")]
    piv = e1.groupby(["bc_target", "n_shared"]).rho.mean().unstack()
    check("penalty rises with sharing at every overlap level below 1",
          all(list(piv.loc[bc].values) == sorted(piv.loc[bc].values)
              for bc in piv.index if bc < 1.0),
          "\n" + piv.round(4).to_string().replace("\n", "\n      "))
    check("penalty falls as overlap rises, for every shared team level",
          all(list(piv[c].values) == sorted(piv[c].values, reverse=True)
              for c in piv.columns if c > 0))

    e2 = df[(df.experiment == "E2") & (df.controller == "joint")]
    at1 = e2[e2.bc_target == 1.0].groupby("team").H.mean()
    check("fixed-count upgrade to all-AB lowers cost at BC = 1",
          at1["0+0+12"] < at1["6+6+0"],
          f"0+0+12 H={at1['0+0+12']:.5f} < 6+6+0 H={at1['6+6+0']:.5f}")

    print("\nReference sanity")
    r = ref[(ref.family == 1) & (ref.sigma == 0.10) & (ref.start == "home")]
    bad = []
    for (cap, d), g in r.groupby(["capability", "d"]):
        m = g.groupby("n")[f"H_{cap}"].mean()
        if list(m.values) != sorted(m.values, reverse=True):
            bad.append((cap, round(d, 3), m.round(5).to_dict()))
    check("reference cost falls as the reference team grows", not bad, str(bad[:2]))

    print("\nBaseline comparison (the E5 finding)")
    j = df[(df.experiment == "E1") & (df.controller == "joint")]
    b = df[(df.experiment == "E5") & (df.sweep == "fixed_budget")]
    cmp = (j.groupby(["bc_target", "team"]).rho.mean().rename("joint")
           .to_frame().join(b.groupby(["bc_target", "team"]).rho.mean().rename("baseline")))
    cmp["winner"] = np.where(cmp.joint < cmp.baseline - 1e-6, "joint",
                             np.where(cmp.baseline < cmp.joint - 1e-6, "baseline", "tie"))
    print(cmp.round(4).to_string().replace("\n", "\n  "))
    shared = cmp[cmp.index.get_level_values("team") != "6+6+0"]
    lo = shared.xs(0.001, level="bc_target")
    check("baseline wins at BC approximately 0 for every shared team level",
          bool((lo.winner == "baseline").all()))
    hi = shared[shared.index.get_level_values("bc_target") >= 0.25]
    check("joint controller wins for every shared team from BC = 0.25 up",
          bool((hi.winner == "joint").all()))

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED: {failures}")
        sys.exit(1)
    print("All cross-checks passed.")


if __name__ == "__main__":
    main()
