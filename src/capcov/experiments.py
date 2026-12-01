"""Experiment definitions E0-E7 (Section 4.3 of the outline).

Every experiment is expanded into a flat list of *conditions*. A condition is a plain
dict so it can be written straight to a CSV row; ``runner.py`` turns one into a
simulation and one row of results per seed.

Reference costs for the coupling penalty are not hand-listed. Each condition declares
which references it needs via ``ref_n_A`` / ``ref_n_B``, and ``reference_conditions``
collects exactly that set into the E0 run list. This keeps E0 minimal and means a new
sweep cannot silently end up without its reference.

One subtlety about the E5 baseline. Reducing an AB robot to a single capability throws
its second sensor away, so a baseline team really does carry fewer sensors than the
joint team it stands in for (the 2+2+4 team has 6 A sensors; its baseline has 4). The
baseline is nevertheless scored against the *joint* team's reference, because Figure 5
plots the two on one axis and the discarded sensor is precisely what the comparison is
meant to expose.
"""

from __future__ import annotations

import itertools
from typing import Any, Iterable

from .densities import CAPABILITIES, DensityConfig, d_for_bc
from .teams import SWEEPS, allocate_then_cover, make_team

# --- Sweep levels ------------------------------------------------------------------

# "BC approximately 0" cannot be 0 exactly (that needs infinite separation), so the
# lowest level targets a small positive value that still fits inside Q.
OVERLAP_BCS = (0.001, 0.25, 0.5, 0.75, 1.0)
MAIN_SIGMA = 0.10

DISPERSION_SIGMAS = (0.05, 0.10, 0.15)
DISPERSION_BCS = (0.25, 0.75)

FAMILY2_SIGMAS = (0.05, 0.10, 0.15)

# E6 repeats the extremes of the overlap sweep from uniformly random starts.
START_CHECK_BCS = (0.001, 1.0)

# The five canonical overlap levels are too coarse to locate where the penalty crosses
# a threshold: the fully shared team is still at rho = 1.26 at BC = 0.75 and at exactly
# 1 at BC = 1, so both the "sharing stops costing coverage" crossover of the abstract
# and the 10% band of Section 6.2 would only resolve to "BC = 1". E1F fills in the top
# of the range for the same fixed-budget teams so those two questions get a real answer.
FINE_BCS = (0.80, 0.85, 0.90, 0.94, 0.97, 0.99)

WEIGHTS = {"A": 0.5, "B": 0.5}
N_SEEDS = 10

EXPERIMENTS = ("E0", "E1", "E1F", "E2", "E3", "E4", "E5", "E6", "E7")


def overlap_configs() -> list[tuple[float, DensityConfig]]:
    """(BC target, density config) for the main overlap sweep at sigma = 0.10."""
    return [
        (bc, DensityConfig(family=1, sigma=MAIN_SIGMA, d=d_for_bc(bc, MAIN_SIGMA)))
        for bc in OVERLAP_BCS
    ]


def dispersion_configs() -> list[tuple[float, DensityConfig]]:
    """(BC target, density config) for the dispersion sweep, BC held fixed per sigma."""
    return [
        (bc, DensityConfig(family=1, sigma=s, d=d_for_bc(bc, s)))
        for s, bc in itertools.product(DISPERSION_SIGMAS, DISPERSION_BCS)
    ]


def family2_configs() -> list[DensityConfig]:
    return [DensityConfig(family=2, sigma=s) for s in FAMILY2_SIGMAS]


def _condition(
    experiment: str,
    sweep: str,
    counts: tuple[int, int, int],
    cfg: DensityConfig,
    bc_target: float,
    controller: str = "joint",
    start: str = "home",
    baseline_assign: str | None = None,
) -> dict[str, Any]:
    """Build one team-level condition, recording the references it will need."""
    team = make_team(*counts)
    return {
        "experiment": experiment,
        "kind": "team",
        "sweep": sweep,
        "team": team.name,
        "counts": counts,
        "controller": controller,
        "baseline_assign": baseline_assign,
        "family": cfg.family,
        "sigma": cfg.sigma,
        "d": cfg.d,
        "bc_target": bc_target,
        "start": start,
        # References are keyed on the joint team's sensor counts; see module docstring.
        "ref_n_A": team.n_carriers("A"),
        "ref_n_B": team.n_carriers("B"),
    }


# --- E1 .. E7 -----------------------------------------------------------------------

def e1() -> list[dict]:
    """Fixed sensor budget: 4 team levels x 5 overlap levels. Answers Q1 and Q2."""
    return [
        _condition("E1", "fixed_budget", c, cfg, bc)
        for c, (bc, cfg) in itertools.product(SWEEPS["fixed_budget"], overlap_configs())
    ]


def e1_fine() -> list[dict]:
    """E1 refined over the high-overlap range, to locate the crossover BC."""
    cfgs = [
        (bc, DensityConfig(family=1, sigma=MAIN_SIGMA, d=d_for_bc(bc, MAIN_SIGMA)))
        for bc in FINE_BCS
    ]
    return [
        _condition("E1F", "fixed_budget", c, cfg, bc)
        for c, (bc, cfg) in itertools.product(SWEEPS["fixed_budget"], cfgs)
    ]


def e2() -> list[dict]:
    """Fixed robot count: the gain from adding a second sensor to existing robots."""
    return [
        _condition("E2", "fixed_count", c, cfg, bc)
        for c, (bc, cfg) in itertools.product(SWEEPS["fixed_count"], overlap_configs())
    ]


def e3() -> list[dict]:
    """Dispersion: 3 sigma x 2 overlap x 4 fixed-budget team levels. Answers Q3."""
    return [
        _condition("E3", "fixed_budget", c, cfg, bc)
        for c, (bc, cfg) in itertools.product(SWEEPS["fixed_budget"], dispersion_configs())
    ]


def e4() -> list[dict]:
    """Nested classes: B carried only by AB robots. Answers Q4."""
    return [
        _condition("E4", "nested", c, cfg, bc)
        for c, (bc, cfg) in itertools.product(SWEEPS["nested"], overlap_configs())
    ]


def e5() -> list[dict]:
    """Allocate-then-cover baseline for the E1 and E4 conditions.

    AB robots split half-and-half between A and B for the fixed-budget sweep, and all
    to B for the nested sweep, per Section 4.3.
    """
    out = []
    for c, (bc, cfg) in itertools.product(SWEEPS["fixed_budget"], overlap_configs()):
        out.append(_condition("E5", "fixed_budget", c, cfg, bc, controller="baseline"))
    for c, (bc, cfg) in itertools.product(SWEEPS["nested"], overlap_configs()):
        out.append(
            _condition("E5", "nested", c, cfg, bc, controller="baseline", baseline_assign="B")
        )
    return out


def e6() -> list[dict]:
    """Start-position check: E1 extremes repeated from uniformly random starts."""
    cfgs = [(bc, cfg) for bc, cfg in overlap_configs() if bc in START_CHECK_BCS]
    return [
        _condition("E6", "fixed_budget", c, cfg, bc, start="uniform")
        for c, (bc, cfg) in itertools.product(SWEEPS["fixed_budget"], cfgs)
    ]


def e7() -> list[dict]:
    """Monitor-and-search densities: does the BC trend survive inverted densities?"""
    return [
        _condition("E7", "fixed_budget", c, cfg, float("nan"))
        for c, cfg in itertools.product(SWEEPS["fixed_budget"], family2_configs())
    ]


_BUILDERS = {"E1": e1, "E1F": e1_fine, "E2": e2, "E3": e3, "E4": e4, "E5": e5, "E6": e6, "E7": e7}


def team_conditions(which: Iterable[str] | None = None) -> list[dict]:
    """All team conditions for the named experiments (default: E1 through E7)."""
    names = list(which) if which is not None else [e for e in EXPERIMENTS if e != "E0"]
    out: list[dict] = []
    for name in names:
        if name == "E0":
            continue
        if name not in _BUILDERS:
            raise ValueError(f"unknown experiment {name!r}; expected one of {EXPERIMENTS}")
        out.extend(_BUILDERS[name]())
    return out


def reference_conditions(team_conds: Iterable[dict]) -> list[dict]:
    """E0: exactly the homogeneous reference runs the given conditions require.

    A reference is identified by (density config, start mode, capability, n). Teams
    from different sweeps and experiments share references wherever those four agree,
    so the set is much smaller than the number of team conditions.
    """
    seen: set[tuple] = set()
    out: list[dict] = []
    for c in team_conds:
        for k in CAPABILITIES:
            n = c[f"ref_n_{k}"]
            if n == 0:
                continue
            key = (c["family"], c["sigma"], c["d"], c["start"], k, n)
            if key in seen:
                continue
            seen.add(key)
            out.append({
                "experiment": "E0",
                "kind": "reference",
                "sweep": "reference",
                "team": f"{n}x{k}",
                "counts": (n, 0, 0) if k == "A" else (0, n, 0),
                "controller": "joint",
                "baseline_assign": None,
                "capability": k,
                "n": n,
                "family": c["family"],
                "sigma": c["sigma"],
                "d": c["d"],
                "bc_target": c["bc_target"],
                "start": c["start"],
            })
    return out


def all_conditions(which: Iterable[str] | None = None) -> tuple[list[dict], list[dict]]:
    """(reference conditions, team conditions) for the named experiments.

    References always come back for whatever team conditions are requested, so running
    a single experiment in isolation still produces well-defined coupling penalties.
    """
    teams = team_conditions(which)
    return reference_conditions(teams), teams


def reference_key(family: int, sigma: float, d: float, start: str, capability: str, n: int) -> tuple:
    """Canonical lookup key into the cached reference costs."""
    return (int(family), round(float(sigma), 10), round(float(d), 10), str(start), str(capability), int(n))
