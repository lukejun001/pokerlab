"""Adjusting to an opponent without opening a hole.

A solution that leans on a read of the opponent earns more if the read is right, and can be beaten if it is wrong or
a trap. ``lean`` first has a solution without the read. Then it goes on solving against an opponent who is the player of
the read with chance ``trust`` and plays as well as possible otherwise (restricted Nash response, Johanson et al. 2007).
It finds the trust at which a perfect opponent, one who knows exactly how we adjusted, wins at most ``limit`` chips a hand more
than from the balanced play. The limit does not depend on how sure the read is.

Little trust, followed all the way, is worth several times as much as a lot of trust watered down to the same limit. But how much a
perfect opponent wins jumps with the trust, and short solves overstate it. So the search aims a little above the limit, in longer
and longer solves, and the end is mixed with the balanced play until it is within the limit. The mix is made of whole plans (each
one's chance of getting somewhere times what it does there), against which a best response is worth at most the average of what it
is worth against either. (A search that aimed below the limit used half of it and won a third less.)

A read may also say which hands the opponent holds. Those are used for leaning only: the balanced solution and the limit
go by the hands it holds if it plays like the solution. Otherwise a wrong read on one street would pass for the truth on the next.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager

import numpy as np

from pokerlab.solver.street import StreetSolver

PARTS = (1, 1, 2, 4, 8)  # lengths of the solves that look for the trust; the last one is the play
GOAL = 1.5  # what they aim at, in limits

def plans(solver: StreetSolver, p: int) -> list[np.ndarray]:
    """The arrays that add up player ``p``'s average play, for this street and the later ones solved along with it."""
    out = [solver._sums[p]]
    if hasattr(solver, "_sub_sums"):
        out.append(solver._sub_sums[p])
    for turn in getattr(solver, "after", ()):
        out.append(turn.sums[p])
        if turn.sub:
            out.append(turn.sub_sums[p])
    return out


def worst(solver: StreetSolver, p: int) -> float:
    """What a perfect opponent of ``p`` wins on average (chips)."""
    q = 1 - p
    return float(solver.ranges[q] @ solver._values(0, q, solver.ranges[p], True)) / max(solver.pair_mass(), 1e-12)


def _weight(solver: StreetSolver, first: int, last: int) -> float:
    """Total weight of the iterations ``first + 1 .. last`` in the average (see ``StreetSolver._schedule``)."""
    return float(solver.weight_of(np.arange(first + 1, last + 1, dtype=float)).sum())


def lean(solver: StreetSolver, p: int, read: dict[int, tuple[float, np.ndarray]], iterations: int, limit: float,
         theirs: np.ndarray | None = None, trust: float = 0.2, most: float = 0.9) -> tuple[float, float]:
    """Go on solving against the opponent in ``read`` (node -> how sure, strategy), trusted as far as ``limit`` allows.

    ``theirs``: the weights of the opponent's hands as the read has them. ``trust`` is the first guess, ``most`` the most it may be.
    Returns the trust found and the share of the new play that was kept (1 if it is within the limit by itself).
    ``solver.balanced`` keeps the opponent without the read, its play and its hands, and ``solver.unleaned`` our play before we
    leaned. Outside ``against_balanced`` the solver then has the opponent as the read has it."""
    done, q, kept = solver.iterations, 1 - p, dict(solver.locks)
    before, held = worst(solver, p), solver.ranges
    old = [a.copy() for a in plans(solver, p)]
    solver.balanced, solver.unleaned = ([a.copy() for a in plans(solver, q)], held), old
    theirs = held[q] if theirs is None or theirs.sum() <= 0 else theirs * (held[q].sum() / theirs.sum())

    def with_hands(weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return (held[0], weights) if q == 1 else (weights, held[1])

    since, extra = done, 0.0
    for k, part in enumerate(PARTS):
        since = solver.iterations  # every part starts a new average
        for side in (p, q):
            for a in plans(solver, side):
                a[:] = 0
        solver.locks = {**kept, **{i: (trust * sure, fixed) for i, (sure, fixed) in read.items()}}
        solver.ranges = with_hands((1 - trust) * held[q] + trust * theirs)
        solver.iterate(max(1, round(iterations * part / sum(PARTS))))
        solver.ranges = held
        extra = worst(solver, p) - before
        if k < len(PARTS) - 1:
            trust = min(most, trust * float(np.clip((GOAL * limit / max(extra, 1e-9)) ** 0.7, 0.4, 2.5)))
    new = [a.copy() for a in plans(solver, p)]

    def keep(share: float) -> None:
        a, b = (1 - share) / _weight(solver, 0, done), share / _weight(solver, since, solver.iterations)
        for now, then, late in zip(plans(solver, p), old, new):
            now[:] = a * then + b * late

    share = 1.0
    keep(share)
    if extra > limit:  # the bound for a mix says limit / extra; as a rule more of it is within the limit, so look
        share, above = limit / extra, 1.0
        for _ in range(4):
            middle = (share + above) / 2
            keep(middle)
            share, above = (middle, above) if worst(solver, p) - before <= limit else (share, middle)
        keep(share)
    solver.locks, solver.ranges = {**kept, **read}, with_hands(theirs)
    return trust, share


def twin(solver: StreetSolver) -> StreetSolver:
    """A copy of a one-street solver that can go on by itself."""
    new = copy.copy(solver)
    new._regrets, new._sums, new._sigma = (tuple(a.copy() for a in arrays) for arrays in (solver._regrets, solver._sums, solver._sigma))
    new.regrets, new.strategy_sum, new._current = (new._views(arrays) for arrays in (new._regrets, new._sums, new._sigma))
    new._reach, new._values_buffer = (tuple(np.zeros_like(a) for a in arrays) for arrays in (solver._reach, solver._values_buffer))
    new.locks = dict(solver.locks)
    return new


@contextmanager
def before_leaning(solver: StreetSolver, p: int):
    """While this lasts, ``p`` plays as it would without any read."""
    live = plans(solver, p)
    held = [a.copy() for a in live]
    for a, b in zip(live, solver.unleaned):
        a[:] = b
    try:
        yield
    finally:
        for a, b in zip(live, held):
            a[:] = b


@contextmanager
def against_balanced(solver: StreetSolver, p: int):
    """While this lasts, ``p``'s opponent plays as in the solution without the read, and holds the hands it has there."""
    if getattr(solver, "balanced", None) is None:
        yield
        return
    locks, ranges, live = solver.locks, solver.ranges, plans(solver, 1 - p)
    held = [a.copy() for a in live]
    solver.locks, solver.ranges = {}, solver.balanced[1]
    for a, b in zip(live, solver.balanced[0]):
        a[:] = b
    try:
        yield
    finally:
        solver.locks, solver.ranges = locks, ranges
        for a, b in zip(live, held):
            a[:] = b
