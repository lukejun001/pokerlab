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

``turn_gate`` does the same when the turn card falls. It needs a flop solution that played this very card out
(``solver.deepflop`` with all 49 of them). Or, after an unusual bet, the turn solution before.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from pokerlab.solver.deepflop import DeepFlopSolver
from pokerlab.solver.lookahead import LookaheadSolver
from pokerlab.solver.postflop import ComboPayoffs, SpotSolution
from pokerlab.solver.ranges import _CARD1, _CARD2, COMBOS
from pokerlab.solver.street import DECISION, StreetSolver, build_street


@dataclass
class Gate:
    """Hands of ``player`` that may come along (1326 weights, on the scale of its range), and what they get otherwise.

    ``worth(ours, weights, theirs)``: chips per hand of ``theirs`` (combo indices), times the weight of our hands it can face.
    """

    player: int
    extra: np.ndarray
    worth: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]


class _AtGate:
    """``ranges`` stay the expected ones; only the solve itself also meets the hands that come through the gate."""

    def let_in(self, player: int, extra: np.ndarray, worth: np.ndarray):
        self.player, self.extra, self.worth = player, extra, worth
        self.come = np.ones_like(extra)  # how often each hand comes along
        self._gain, self._loss = np.zeros_like(extra), np.zeros_like(extra)
        return self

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


class GatedSolver(_AtGate, StreetSolver):
    """A street with a gate, for the river."""

    def __init__(self, tree, ranges, payoffs, player: int, extra: np.ndarray, worth: np.ndarray) -> None:
        super().__init__(tree, ranges, payoffs)
        self.let_in(player, extra, worth)


class GatedTurn(_AtGate, LookaheadSolver):
    """A turn with the river played out, and a gate (``let_in``)."""


def _all_hands(strategy: np.ndarray, hands: np.ndarray, reach: np.ndarray, count: int) -> np.ndarray:
    """A strategy for every combo; hands the solution left out play like the average one."""
    usual = (strategy @ reach) / max(reach.sum(), 1e-12)
    out = np.repeat(usual[:, None], count, axis=1)
    out[:, hands] = strategy
    return out


def turn_gate(spot: SpotSolution, node: int, player: int, extra: np.ndarray, card: int | None = None, even: bool = True) -> Gate | None:
    """The gate for ``player`` where ``card`` falls after leaf ``node`` of a flop solution (None if it did not play this card out), or
    without ``card`` at ``node`` of a turn solution (None if that one did not play the river out).

    ``extra`` as in ``river_gate``. ``worth`` is the most a hand could win on this card against our play in the flop solution; with
    ``even`` what its few river cards get wrong about a hand that is checked down is put right (``lookahead.check_down``)."""
    solver, hero = spot.solver, 1 - player
    if card is None:
        return _same_turn(spot, node, player, extra) if isinstance(solver, LookaheadSolver) else None
    if not isinstance(solver, DeepFlopSolver) or node not in solver.leaves or card not in solver.turns:
        return None
    turn, line = solver.after[solver.turns.index(card)], solver.leaves.index(node)
    tree, stacks, hands = turn.trees[line], turn.stacks[line], spot.combos[hero]
    reach = solver.average_reach(hero)[node] * turn.alive[hero]
    root, count = turn.flat.roots[line], len(extra)

    def average(sums: np.ndarray) -> np.ndarray:
        sums = sums.astype(np.float64)
        total = sums.sum(axis=0)
        return np.where(total > 0, sums / np.where(total > 0, total, 1.0), 1.0 / len(sums))

    play = {}  # node of the turn tree -> (actions, combos)
    for i, n in enumerate(tree.nodes):
        if n.kind == DECISION and n.player == hero:
            row = turn.flat.row[root + i]
            play[i] = _all_hands(average(turn.sums[hero][row:row + len(n.actions)]), hands, reach, count)
    first = {int(o): j for j, o in enumerate(turn.open)}  # node of all the turn trees -> its river tree
    later = {}  # (leaf of the turn tree, which river card, node of its river tree) -> (actions, combos)
    for i, n in enumerate(tree.nodes):
        if root + i not in first:
            continue
        start = turn.sub.roots[first[root + i]]
        river = build_street(tree.pot + sum(n.bets), (0.0, 0.0), tuple(stacks[q] - n.bets[q] for q in (0, 1)), 0,
                             turn.river_sizing, tree.big_blind, rake=tree.rake)
        for m, after in enumerate(river.nodes):
            if after.kind != DECISION or after.player != hero:
                continue
            row = turn.sub.row[start + m]
            for k, left in enumerate(turn.river.count[hero]):
                live = turn.river.live[hero][k, :left]
                later[i, k, m] = _all_hands(average(turn.sub_sums[hero][k, row:row + len(after.actions), :left]), hands[live],
                                            reach[live], count)

    def worth(ours: np.ndarray, weights: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        combos, ones = (ours, theirs) if player == 1 else (theirs, ours), np.ones(len(theirs))
        fixed = LookaheadSolver(tree, (weights, ones) if player == 1 else (ones, weights), ComboPayoffs(*combos, turn.board, 48),
                                combos, turn.board, stacks, turn.river_sizing, len(turn.river.count[0]), even=even)
        for i, s in play.items():
            fixed.strategy_sum[i][:] = s[:, ours]
        for (i, k, m), s in later.items():
            row, left = fixed.sub.row[fixed.sub.roots[fixed.leaves.index(i)] + m], fixed.river.count[hero][k]
            fixed._sub_sums[hero][k, row:row + len(s), :left] = s[:, ours[fixed.river.live[hero][k, :left]]]
        return fixed._values(0, player, weights, True)

    return Gate(player, extra, worth)


def after_several(player: int, extra: np.ndarray, worth: np.ndarray) -> Gate:
    """The gate on a river for two after a turn with more players. ``worth`` comes from ``AheadSolver.worth``: chips per deal a hand can be in."""

    def of(ours: np.ndarray, weights: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        w = np.zeros(len(COMBOS))
        w[ours] = weights
        cards = np.bincount(_CARD1, w, 52) + np.bincount(_CARD2, w, 52)
        return worth[theirs] * (w.sum() - cards[_CARD1[theirs]] - cards[_CARD2[theirs]] + w[theirs])

    return Gate(player, extra, of)


def _same_turn(spot: SpotSolution, node: int, player: int, extra: np.ndarray) -> Gate:
    """The gate at ``node`` of a turn solution, when the rest of the turn is solved again."""
    solver, hero, hands = spot.solver, 1 - player, spot.combos[1 - player]
    reach = solver.average_reach(hero)[node]

    def worth(ours: np.ndarray, weights: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        combos, ones = (ours, theirs) if player == 1 else (theirs, ours), np.ones(len(theirs))
        fixed = LookaheadSolver(spot.tree, (weights, ones) if player == 1 else (ones, weights), ComboPayoffs(*combos, spot.board, 48),
                                combos, spot.board, spot.stacks, solver.river_sizing, len(solver.cards))
        at = np.full(len(extra), -1)  # where each of our hands is in the solution; the others play like the average one
        at[hands] = np.arange(len(hands))

        def play(strategy: np.ndarray, known: np.ndarray, asked: np.ndarray) -> np.ndarray:
            usual = (strategy[:, known] @ reach[known]) / max(reach[known].sum(), 1e-12)
            return np.where(at[asked] >= 0, strategy[:, at[asked]], usual[:, None])

        for i, n in enumerate(spot.tree.nodes):
            if n.kind == DECISION and n.player == hero:
                fixed.strategy_sum[i][:] = play(solver.average_strategy(i), np.arange(len(hands)), ours)
        for j, leaf in enumerate(solver.leaves):
            for k, card in enumerate(solver.cards):
                known = solver.river.live[hero][k, :solver.river.count[hero][k]]
                live = fixed.river.live[hero][k, :fixed.river.count[hero][k]]
                for m, strategy in solver.river_strategy(leaf, int(card), hero).items():
                    row = fixed.sub.row[fixed.sub.roots[j] + m]
                    fixed._sub_sums[hero][k, row:row + len(strategy), :len(live)] = play(strategy, known, ours[live])
        return fixed._values(node, player, weights, True)

    return Gate(player, extra, worth)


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
        play[i] = _all_hands(strategy, hands, reach, len(extra))

    def worth(ours: np.ndarray, weights: np.ndarray, theirs: np.ndarray) -> np.ndarray:
        combos, ones = (ours, theirs) if player == 1 else (theirs, ours), np.ones(len(theirs))
        fixed = StreetSolver(tree, (weights, ones) if player == 1 else (ones, weights), ComboPayoffs(*combos, board))
        fixed.locks.update({i: (1.0, s[:, ours]) for i, s in play.items()})
        return fixed._values(start, player, weights, True)

    return Gate(player, extra, worth)
