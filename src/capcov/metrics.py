"""Metrics computed from a finished run (Section 4.2 of the outline)."""

from __future__ import annotations

from typing import Any

import numpy as np

from .densities import covered_mass
from .grid import Grid
from .simulate import Result
from .teams import Team


class MissingReference(KeyError):
    """Raised when a coupling penalty is requested without a cached reference cost."""


def coupling_penalty(
    costs: dict[str, float],
    references: dict[str, float],
    weights: dict[str, float],
) -> dict[str, float]:
    """Coupling penalty per capability and in total.

        rho_k = H_k / H_k^ref(n_k)
        rho   = (sum_k w_k H_k) / (sum_k w_k H_k^ref(n_k))

    The reference H_k^ref(n_k) is the cost of n_k identical robots covering density k
    alone with the homogeneous controller, from the same home base. A penalty of 1
    means capability sharing cost nothing.

    Raises:
        MissingReference: if a capability present in ``costs`` has no reference. This
            is deliberately loud -- silently substituting a wrong reference would
            corrupt every reported penalty.
    """
    missing = [k for k in costs if k not in references]
    if missing:
        raise MissingReference(
            f"no reference cost for capability/ies {missing}; "
            "run experiment E0 to populate results/references.csv"
        )

    out = {k: costs[k] / references[k] for k in costs}
    num = sum(weights[k] * costs[k] for k in costs)
    den = sum(weights[k] * references[k] for k in costs)
    out["total"] = num / den
    return out


def covered_mass_fractions(
    grid: Grid,
    densities: dict[str, np.ndarray],
    team: Team,
    positions: np.ndarray,
    radius: float,
) -> dict[str, float]:
    """Fraction of each density within ``radius`` of a robot carrying that capability."""
    return {
        k: covered_mass(densities[k], grid, positions[team.carriers(k)], radius)
        for k in team.active_capabilities()
    }


def compromise_distances(
    team: Team,
    result: Result,
) -> dict[str, np.ndarray]:
    """Distance from each shared robot's final position to each of its cell centroids.

    An AB robot standing between two separated density peaks is far from both of its
    centroids; this is the mechanism behind the coupling penalty, so it is reported
    per capability and the mean over shared robots is the headline number.
    """
    shared = np.flatnonzero(team.is_shared())
    out: dict[str, np.ndarray] = {}
    for k, part in result.parts.items():
        idx = team.carriers(k)
        # Map global robot index -> row within this capability's partition.
        row = {g: r for r, g in enumerate(idx)}
        rows = [row[i] for i in shared if i in row]
        if not rows:
            out[k] = np.empty(0)
            continue
        pos = result.positions[[i for i in shared if i in row]]
        out[k] = np.linalg.norm(pos - part.centroid[rows], axis=1)
    return out


def allocation(
    team: Team,
    result: Result,
    weights: dict[str, float],
    margin: float = 0.05,
) -> dict[str, Any]:
    """Which capability each shared robot ends up actually serving.

    At low overlap the controller does not settle shared robots *between* the two
    density peaks. It commits each one to a single peak, so the team self-organizes a
    discrete allocation of its shared robots to capabilities. Which allocation it finds
    is a local-minimum choice that depends on the initial condition, and it is not
    always balanced -- a 4+4+2 team can put both of its AB robots on A, leaving B with
    four effective robots instead of five.

    A shared robot is credited to the capability contributing the larger share of the
    pull on it, w_k M_i^k -- but only if that share leads the next one by more than
    ``margin`` in relative terms. A robot pulled about equally by both is genuinely
    serving both and is marked "=" rather than being credited to either, which is the
    correct reading when the densities coincide. ``imbalance`` is 0 when the committed
    shared robots split evenly.

    Args:
        margin: relative lead one capability's pull needs before the robot counts as
            committed to it. At BC = 1 every pull ties, so every robot is marked "=".

    Returns:
        primary: per shared robot, the capability served, or "=" if it serves both.
        n_eff_<k>: effective robots on capability k (dedicated carriers plus shared
            robots committed to k). Robots marked "=" are counted for every
            capability they carry, since they are genuinely serving all of them.
        imbalance: spread between the largest and smallest committed count.
        n_split: how many shared robots are serving more than one capability.
    """
    shared = np.flatnonzero(team.is_shared())
    active = team.active_capabilities()

    primary: list[str] = []
    for i in shared:
        pulls = {}
        for k in active:
            if k not in team.caps[i]:
                continue
            row = list(team.carriers(k)).index(i)
            pulls[k] = weights[k] * result.parts[k].mass[row]
        ranked = sorted(pulls.items(), key=lambda kv: kv[1], reverse=True)
        top, second = ranked[0], (ranked[1] if len(ranked) > 1 else (None, 0.0))
        lead = (top[1] - second[1]) / top[1] if top[1] > 0 else 0.0
        primary.append(top[0] if lead > margin else "=")

    counts = {k: primary.count(k) for k in active}
    out: dict[str, Any] = {"primary": primary, "n_split": primary.count("=")}
    for k in active:
        dedicated = sum(1 for c in team.caps if c == frozenset({k}))
        splitters = sum(
            1 for i, lab in zip(shared, primary) if lab == "=" and k in team.caps[i]
        )
        out[f"n_eff_{k}"] = dedicated + counts[k] + splitters
    committed = {k: counts[k] for k in active}
    out["imbalance"] = (max(committed.values()) - min(committed.values())) if shared.size else 0
    return out


def summarize(
    grid: Grid,
    densities: dict[str, np.ndarray],
    team: Team,
    result: Result,
    weights: dict[str, float],
    radius: float,
    references: dict[str, float] | None = None,
) -> dict[str, float]:
    """Flatten one run into the columns of the results table."""
    active = team.active_capabilities()
    costs = {k: result.parts[k].cost for k in active}

    row: dict[str, float] = {
        "steps": result.steps,
        "converged": bool(result.converged),
        "H": float(sum(weights[k] * costs[k] for k in active)),
        "monotone": bool((np.diff(result.total_history) <= 1e-12).all()),
    }
    for k in active:
        row[f"H_{k}"] = float(costs[k])

    for k, v in covered_mass_fractions(grid, densities, team, result.positions, radius).items():
        row[f"covered_{k}"] = v

    comp = compromise_distances(team, result)
    for k, v in comp.items():
        row[f"compromise_{k}"] = float(v.mean()) if v.size else float("nan")
    allv = np.concatenate([v for v in comp.values() if v.size]) if any(
        v.size for v in comp.values()
    ) else np.empty(0)
    row["compromise_mean"] = float(allv.mean()) if allv.size else float("nan")

    alloc = allocation(team, result, weights)
    row["alloc_imbalance"] = int(alloc["imbalance"])
    row["alloc_primary"] = "".join(alloc["primary"])
    row["alloc_n_split"] = int(alloc["n_split"])
    for k in active:
        row[f"n_eff_{k}"] = int(alloc[f"n_eff_{k}"])

    if references is not None:
        for k, v in coupling_penalty(costs, references, weights).items():
            row[f"rho_{k}" if k != "total" else "rho"] = v

    return row
