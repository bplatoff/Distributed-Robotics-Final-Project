"""Robot teams: capability sets and the three sweeps of Table 1."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .densities import CAPABILITIES


@dataclass(frozen=True)
class Team:
    """A team, as the capability set carried by each robot.

    ``caps[i]`` is the set of capabilities robot i carries, e.g. ``frozenset({"A"})``
    for an A-only robot or ``frozenset({"A", "B"})`` for an AB robot.
    """

    caps: tuple[frozenset[str], ...]
    name: str = ""

    def __len__(self) -> int:
        return len(self.caps)

    def carriers(self, k: str) -> np.ndarray:
        """Indices of robots carrying capability k, as an int array."""
        return np.array([i for i, c in enumerate(self.caps) if k in c], dtype=int)

    def n_carriers(self, k: str) -> int:
        return int(sum(1 for c in self.caps if k in c))

    def active_capabilities(self) -> tuple[str, ...]:
        """Capabilities carried by at least one robot, in canonical order."""
        return tuple(k for k in CAPABILITIES if self.n_carriers(k) > 0)

    def counts(self) -> tuple[int, int, int]:
        """(A-only, B-only, AB) robot counts."""
        a = sum(1 for c in self.caps if c == frozenset({"A"}))
        b = sum(1 for c in self.caps if c == frozenset({"B"}))
        ab = sum(1 for c in self.caps if c == frozenset({"A", "B"}))
        return a, b, ab

    def is_shared(self) -> np.ndarray:
        """Boolean mask of robots carrying more than one capability."""
        return np.array([len(c) > 1 for c in self.caps], dtype=bool)


def make_team(n_a: int, n_b: int, n_ab: int) -> Team:
    """Build a team from (A-only, B-only, AB) counts."""
    caps = (
        [frozenset({"A"})] * n_a
        + [frozenset({"B"})] * n_b
        + [frozenset({"A", "B"})] * n_ab
    )
    return Team(caps=tuple(caps), name=f"{n_a}+{n_b}+{n_ab}")


def homogeneous(n: int, capability: str) -> Team:
    """n identical robots all carrying a single capability (the E0 reference team)."""
    return Team(caps=tuple([frozenset({capability})] * n), name=f"{n}x{capability}")


def allocate_then_cover(team: Team, assign_to: str | None = None) -> Team:
    """The E5 baseline team: every multi-capability robot is reduced to one capability.

    Each AB robot is assigned a single capability and then the two capabilities are
    covered independently, which is what you get by allocating robots to tasks first
    and running the homogeneous controller of Cortes et al. second.

    Args:
        team: the joint team to degrade.
        assign_to: if given, every shared robot is assigned this capability (used for
            the nested sweep, where all AB robots go to B). If None, shared robots are
            split alternately between the capabilities they carry, which for an even
            number of AB robots is a half-and-half split.
    """
    caps: list[frozenset[str]] = []
    seen = 0
    for c in team.caps:
        if len(c) <= 1:
            caps.append(c)
            continue
        ordered = tuple(k for k in CAPABILITIES if k in c)
        if assign_to is not None:
            if assign_to not in c:
                raise ValueError(f"robot does not carry {assign_to}: {set(c)}")
            caps.append(frozenset({assign_to}))
        else:
            caps.append(frozenset({ordered[seen % len(ordered)]}))
        seen += 1
    suffix = f"-baseline{'' if assign_to is None else assign_to}"
    return Team(caps=tuple(caps), name=team.name + suffix)


# --- Table 1: the three team sweeps, as (A-only, B-only, AB) counts -----------------

SWEEPS: dict[str, list[tuple[int, int, int]]] = {
    # Every team has 6 A sensors and 6 B sensors; robot count falls 12 -> 6.
    "fixed_budget": [(6, 6, 0), (4, 4, 2), (2, 2, 4), (0, 0, 6)],
    # Every team has 12 robots; sensor count rises 12 -> 24.
    "fixed_count": [(6, 6, 0), (4, 4, 4), (2, 2, 8), (0, 0, 12)],
    # 12 robots, A-only and AB types only, so B is carried only by AB robots.
    "nested": [(10, 0, 2), (8, 0, 4), (6, 0, 6), (4, 0, 8)],
}


def sweep(name: str) -> list[Team]:
    """The four team levels of a named sweep, in order."""
    return [make_team(*counts) for counts in SWEEPS[name]]
