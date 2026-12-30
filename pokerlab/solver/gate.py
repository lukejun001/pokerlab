"""Solving the river without trusting too much what came before.

A new solve at the start of the river takes both ranges as the turn left them. Ours is right, because we know how
we play. The other player's is only right if it played the turn the way our solution does: hands that should have bet are
missing after a check, so nothing in the solve stops us from playing badly against them, and a player who knows this can
check them on purpose.

``GatedSolver`` lets those hands in again. Besides the expected range, every hand the other player had before the turn may
come along, but it only does if the river pays it more than ``worth``: what it was worth on this river card in the turn
solution, where we had to answer all of its choices together. So we play well against the hands we expect, and the others
find nothing. This is the gadget of CFR-D and DeepStack (Burch et al. 2014) with the expected range kept in the game.

When an unusual bet makes us solve a river again from the middle, ``worth`` comes from the river solution before.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pokerlab.solver.lookahead import LookaheadSolver
from pokerlab.solver.postflop import ComboPayoffs, SpotSolution
from pokerlab.solver.street import DECISION, StreetSolver


@dataclass
class Gate:
    """Hands of ``player`` that may come along (1326 weights, on the scale of its range), and what they get otherwise.

    ``worth(ours, weights, theirs)``: chips per hand of ``theirs`` (combo indices), times the weight of our hands it can face.
    """

    player: int
    extra: np.ndarray
    worth: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class GatedSolver(StreetSolver):
    """``ranges`` stay the expected ones; only the solve itself also meets the hands that come through the gate."""

    def __init__(self, tree, ranges, payoffs, player: int, extra: np.ndarray, worth: np.ndarray) -> None:
        super().__init__(tree, ranges, payoffs)
        self.player, self.extra, self.worth = player, extra, worth
        self.come = np.ones_like(extra)  # how often each hand comes along
        self._gain, self._loss = np.zeros_like(extra), np.zeros_like(extra)

    def _traverse(self, p: int) -> None:
        expected, q = self.ranges, self.player
        met = expected[q] + self.extra * self.come
        self.ranges = (met, expected[1]) if q == 0 else (expected[0], met)
        try:
            super()._traverse(p)
        finally:
            self.ranges = expected
        if p == q:  # regret matching at the gate, as at every other decision
            value, discount = self._values_buffer[p][0], self._schedule()[1]
            now = self.come * value + (1 - self.come) * self.worth
            self._gain = np.maximum(discount * self._gain + value - now, 0.0)
            self._loss = np.maximum(discount * self._loss + self.worth - now, 0.0)
            total = self._gain + self._loss
            self.come = np.where(total > 0, self._gain / np.where(total > 0, total, 1.0), 1.0)


def river_gate(spot: SpotSolution, node: int, player: int, extra: np.ndarray, card: int | None = None) -> Gate | None:
    """The gate for ``player`` at a point of a solution we hold: at ``node`` of a river solution, or where ``card`` falls
    after leaf ``node`` of a turn solution (None if that one did not play this river out).

    ``extra``: the hands that may come along, before they did anything that made them unlikely.
    """
    solver, hero, hands = spot.solver, 1 - player, spot.combos[1 - player]
    if card is None:
        tree, start, board = spot.tree, node, spot.board
        known = {i: solver.average_strategy(i) for i, n in enumerate(tree.nodes) if n.kind == DECISION and n.player == hero}
    elif isinstance(solver, LookaheadSolver) and node in solver.subtrees and card in solver.cards:
        tree, start, board = solver.subtrees[node], 0, (*spot.board, card)
        known = solver.river_strategy(node, card, hero)
    else:
        return None
    reach = solver.average_reach(hero)[node]
    play = {}
    for i, strategy in known.items():
        usual = (strategy @ reach) / max(reach.sum(), 1e-12)  # for hands the solution left out
        play[i] = np.repeat(usual[:, None], len(extra), axis=1)
        play[i][:, hands] = strategy

    def worth(ours: np.ndarray, weights: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        combos, ones = (ours, theirs) if player == 1 else (theirs, ours), np.ones(len(theirs))
        fixed = StreetSolver(tree, (weights, ones) if player == 1 else (ones, weights), ComboPayoffs(*combos, board))
        fixed.locks.update({i: (1.0, s[:, ours]) for i, s in play.items()})
        return fixed._values(start, player, weights, True)

    return Gate(player, extra, worth)
