"""Heads-up flop solving with the turn and the river played out: a three-street solver.

``LeafModelSolver`` ends a flop at the end of the street and asks a small network
what each hand is worth there. This solver plays the rest of the hand instead:
every end of the flop that is not all-in goes on, on a sample of turn cards, with a
``LookaheadSolver``: the turn's betting, then a round of river betting on a sample of
river cards. Every hand keeps a strategy of its own on every street.

The turn cards are one fixed sample per board, so solving again agrees with the first
time. It has the deck's suits and ranks in proportion, since a sample with one flush
card too many would change the whole flop.

Chance weights: against any opponent hand 45 of the 47 cards that our hand leaves can
come on the turn. So a hand's sampled turns (those it does not hold) share a weight of
``47 / 45``, and pairs of hands that block a card make up for it on the others.
"""

from __future__ import annotations

import random
from functools import lru_cache

import numpy as np

from pokerlab.solver import compiled as ck
from pokerlab.solver.lookahead import _C1, _C2, RIVER_SIZING, LookaheadSolver
from pokerlab.solver.postflop import ComboPayoffs
from pokerlab.solver.street import LEAF, BulkSolver, Sizing, StreetTree, build_street

TURN_SIZING = Sizing(bets=(0.75,), raises=(1.0,), max_raises=2, all_in=False)
TURNS, RIVERS = 12, 3
RARE = 1e-6  # lines the opponent takes less often than this are not played out


@lru_cache(maxsize=512)
def turn_sample(board: tuple[int, ...], size: int) -> tuple[int, ...]:
    """``size`` turn cards with suits and ranks as close to the deck's as 300 random draws allow."""
    unseen = np.array([c for c in range(52) if c not in board])
    if size >= len(unseen):
        return tuple(unseen.tolist())
    rng = random.Random(f"turns-{tuple(sorted(board))}")
    share = size / len(unseen)
    suits, ranks = np.bincount(unseen & 3, minlength=4) * share, np.bincount(unseen >> 2, minlength=13) * share
    best = None
    for _ in range(300):
        cards = np.array(sorted(rng.sample(unseen.tolist(), size)))
        off = (((np.bincount(cards & 3, minlength=4) - suits) ** 2).sum()
               + ((np.bincount(cards >> 2, minlength=13) - ranks) ** 2).sum())
        if best is None or off < best[0]:
            best = off, tuple(cards.tolist())
    return best[1]


class DeepFlopSolver(BulkSolver):
    """CFR over a flop tree whose leaves continue into turn-and-river solvers on sampled cards."""

    def __init__(self, tree: StreetTree, ranges, payoffs, combos: tuple[np.ndarray, np.ndarray],
                 board: tuple[int, ...], stacks: tuple[float, float], turns: int = TURNS, rivers: int = RIVERS,
                 turn_sizing: Sizing = TURN_SIZING, river_sizing: Sizing = RIVER_SIZING) -> None:
        super().__init__(tree, ranges, payoffs)
        if len(board) != 3:
            raise ValueError("deep flop solving needs a flop")
        self.leaves = [i for i, n in enumerate(tree.nodes) if n.kind == LEAF and not n.all_in]
        self._leaf_set = frozenset(self.leaves)
        self.turns = turn_sample(tuple(board), turns)
        later = {}
        for i in self.leaves:
            bets = tree.nodes[i].bets
            behind = (stacks[0] - bets[0], stacks[1] - bets[1])
            later[i] = build_street(tree.pot + sum(bets), (0.0, 0.0), behind, 0, turn_sizing, tree.big_blind), behind
        self.alive, self.after = [], []  # for each turn: the hands that do not hold it, and a solver for each leaf
        for card in self.turns:
            four = (*board, card)
            self.alive.append(tuple(((_C1[c] != card) & (_C2[c] != card)).astype(float) for c in combos))
            equity, cards = ComboPayoffs(combos[0], combos[1], four, 48), None
            solvers = []
            for i in self.leaves:
                turn, behind = later[i]
                solvers.append(LookaheadSolver(turn, self.ranges, equity, combos, four, behind, river_sizing, rivers,
                                               cards))
                cards = solvers[-1].river
            self.after.append(solvers)
        self.weight = [47.0 / (45.0 * np.maximum(sum(a[p] for a in self.alive), 1.0)) for p in (0, 1)]

    def _terminals(self, p, reach_o, reach_p, values, skip=()):
        super()._terminals(p, reach_o, reach_p, values, skip=self._leaf_set)
        o = 1 - p
        whole = reach_o[0].sum()
        for k, i in enumerate(self.leaves):
            total = np.zeros(len(self.ranges[p]))
            if reach_o[i].sum() > RARE * whole:
                for alive, solvers in zip(self.alive, self.after):
                    total += self._later(solvers[k], p, reach_p[i] * alive[p], reach_o[i] * alive[o]) * alive[p]
                total = total * self.weight[p] - self.flat.bets[i, p] * self.payoffs.mass(p, reach_o[i])
            values[i] = total

    def _later(self, solver: LookaheadSolver, p: int, mine: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        """Value of a turn for each of ``p``'s hands, given how both arrive; in training this also improves its play."""
        solver.ranges = (mine, theirs) if p == 0 else (theirs, mine)
        if self._mode != ck.TRAIN:
            return solver._values(0, p, theirs, self._mode == ck.BEST)
        solver.iterations = self.iterations
        solver._update_current(p)
        solver._traverse(p)
        return solver._values_buffer[p][0]
