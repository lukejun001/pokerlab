"""Adjusting to an opponent without opening a hole.

A solution that leans on a read of the opponent earns more if the read is right, and can be beaten if it is wrong or
a trap. ``lean`` first solves without the read. Then it goes on with it, and mixes the two results: as much of the
adjusted play as keeps the most a perfect opponent could win, one who knows exactly how we adjusted, within ``limit``
chips a hand of what it could win from the balanced play. The limit does not depend on how sure the read is.

The mix is made of whole plans (each one's chance of getting somewhere times what it does there), in which a best
response is worth at most the average of what it is worth against either. So two evaluations are enough to know how
much of the adjustment fits under the limit, and the promise holds for the mix.
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from pokerlab.solver.street import StreetSolver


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


def _weight(first: int, last: int) -> float:
    """Total weight of the iterations ``first + 1 .. last`` in the average (see ``StreetSolver._schedule``)."""
    t = np.arange(first + 1, last + 1, dtype=float)
    return float((t ** 3).sum())


def lean(solver: StreetSolver, p: int, locks: dict, iterations: int, limit: float) -> float:
    """Go on solving with the opponent's ``locks``, then keep as much of ``p``'s new play as ``limit`` allows.

    Returns that share (0 to 1). ``solver.balanced`` keeps how the opponent played without the read."""
    done, q = solver.iterations, 1 - p
    before = worst(solver, p)
    old = [a.copy() for a in plans(solver, p)]
    solver.balanced = [a.copy() for a in plans(solver, q)]
    for side in (p, q):
        for a in plans(solver, side):
            a[:] = 0
    solver.locks.update(locks)
    solver.iterate(iterations)
    extra = worst(solver, p) - before
    share = 1.0 if extra <= limit else limit / extra
    a, b = (1 - share) / _weight(0, done), share / _weight(done, solver.iterations)
    for now, then in zip(plans(solver, p), old):
        now *= b
        now += (a * then).astype(now.dtype, copy=False)
    return share


@contextmanager
def against_balanced(solver: StreetSolver, p: int):
    """While this lasts, ``p``'s opponent plays as in the solution without the read."""
    if getattr(solver, "balanced", None) is None:
        yield
        return
    locks, live = solver.locks, plans(solver, 1 - p)
    held = [a.copy() for a in live]
    solver.locks = {}
    for a, b in zip(live, solver.balanced):
        a[:] = b
    try:
        yield
    finally:
        solver.locks = locks
        for a, b in zip(live, held):
            a[:] = b
