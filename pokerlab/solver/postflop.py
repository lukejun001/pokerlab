"""Heads-up postflop spots: card-exact payoffs and a one-call solver.

``ComboPayoffs`` evaluates terminals for combo ranges without 1326x1326
matrix products where it can:

* the opponent weight a hand can face (needed at every terminal) comes from
  per-card sums: everything, minus combos sharing either card, plus the
  identical combo counted twice;
* on the river, the weight a hand beats comes from sorting the opponent's
  combos by strength and the same per-card correction;
* with cards to come, equity is precomputed as a matrix over runouts
  (``ranges.equity_matrices``), so the leaf is a depth-limited estimate.

``solve_spot`` builds the street tree from a game state, prunes empty hands,
runs CFR+ and returns the solver with the combo indices it used.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pokerlab.solver.ranges import COMBO_INDEX, COMBOS, _strengths, card_mask, equity_matrices
from pokerlab.solver.street import Sizing, StreetSolver, StreetTree, build_street

_C1 = np.array([c[0] for c in COMBOS])
_C2 = np.array([c[1] for c in COMBOS])


class ComboPayoffs:
    def __init__(self, rows: np.ndarray, cols: np.ndarray, board: tuple[int, ...],
                 samples: int = 60, seed: int = 0) -> None:
        self.idx = (np.asarray(rows), np.asarray(cols))
        self.c1 = (_C1[self.idx[0]], _C1[self.idx[1]])
        self.c2 = (_C2[self.idx[0]], _C2[self.idx[1]])
        # position of the identical combo in the other player's list (-1 if absent)
        self.same = (self._match(self.idx[0], self.idx[1]), self._match(self.idx[1], self.idx[0]))
        self.river = len(board) == 5
        if self.river:
            self.strength = (_strengths(self.idx[0], board), _strengths(self.idx[1], board))
            self.order = (np.argsort(self.strength[1], kind="stable"), np.argsort(self.strength[0], kind="stable"))
            self.sorted_strength = (self.strength[1][self.order[0]], self.strength[0][self.order[1]])
            self.lt = (np.searchsorted(self.sorted_strength[0], self.strength[0], "left"),
                       np.searchsorted(self.sorted_strength[1], self.strength[1], "left"))
            self.le = (np.searchsorted(self.sorted_strength[0], self.strength[0], "right"),
                       np.searchsorted(self.sorted_strength[1], self.strength[1], "right"))
            self.card_tables = (self._card_table(0), self._card_table(1))
        else:
            equity, valid = equity_matrices(self.idx[0], self.idx[1], board, samples, seed)
            self.ev = (equity, (valid - equity).T)

    @staticmethod
    def _match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        pos = {c: k for k, c in enumerate(b)}
        return np.array([pos.get(c, -1) for c in a])

    def _card_sums(self, o: int, reach_o: np.ndarray) -> np.ndarray:
        return np.bincount(self.c1[o], reach_o, 52) + np.bincount(self.c2[o], reach_o, 52)

    def _same_weight(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        same = self.same[p]
        return np.where(same >= 0, reach_o[np.maximum(same, 0)], 0.0)

    def mass(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        """Opponent weight each hand can face; ``reach_o`` may be a matrix of reach columns."""
        o = 1 - p
        if reach_o.ndim == 2:
            cs = self._onehot(o, reach_o.dtype) @ reach_o  # (52, columns); same dtype keeps it in BLAS
            same = self.same[p]
            same_w = np.where((same >= 0)[:, None], reach_o[np.maximum(same, 0)], 0.0)
            return reach_o.sum(axis=0) - cs[self.c1[p]] - cs[self.c2[p]] + same_w
        cs = self._card_sums(o, reach_o)
        return reach_o.sum() - cs[self.c1[p]] - cs[self.c2[p]] + self._same_weight(p, reach_o)

    def _onehot(self, o: int, dtype=np.float64) -> np.ndarray:
        if not hasattr(self, "_onehots"):
            self._onehots = {}
        key = (o, np.dtype(dtype))
        if key not in self._onehots:
            m = np.zeros((52, len(self.idx[o])), dtype=dtype)
            cols = np.arange(len(self.idx[o]))
            m[self.c1[o], cols] += 1
            m[self.c2[o], cols] += 1
            self._onehots[key] = m
        return self._onehots[key]

    def _card_table(self, p: int):
        """Index tables for river equity: the opponent's combos sorted by strength are
        listed once per card they hold (grouped by card), so the weight of weaker
        opponent combos that share a card with ours is a difference of one cumulative sum."""
        o = 1 - p
        order = self.order[p]
        pos = np.arange(len(order))
        cards = np.concatenate([self.c1[o][order], self.c2[o][order]])
        where = np.concatenate([pos, pos])
        sort = np.lexsort((where, cards))
        cards, where = cards[sort], where[sort]
        start = np.searchsorted(cards, np.arange(53))
        strength = self.sorted_strength[p][where]

        def counted(card: np.ndarray, side: str) -> np.ndarray:
            out = np.empty(len(card), dtype=np.int64)
            for c in np.unique(card):
                mine = card == c
                seg = strength[start[c]:start[c + 1]]
                out[mine] = start[c] + np.searchsorted(seg, self.strength[p][mine], side)
            return out

        c1, c2 = self.c1[p], self.c2[p]
        return (where, start[c1], start[c2], counted(c1, "left"), counted(c1, "right"),
                counted(c2, "left"), counted(c2, "right"))

    def equity(self, p: int, reach_o: np.ndarray, all_in: bool = True) -> np.ndarray:
        if not self.river:
            return self.ev[p] @ reach_o
        if reach_o.ndim == 1:
            return self.equity(p, reach_o[:, None], all_in)[:, 0]
        where, s1, s2, l1, e1, l2, e2 = self.card_tables[p]
        w = reach_o[self.order[p]]
        zero = np.zeros((1, w.shape[1]))
        cum = np.concatenate((zero, np.cumsum(w, axis=0)))
        card_cum = np.concatenate((zero, np.cumsum(w[where], axis=0)))
        lt, le = self.lt[p], self.le[p]
        below = cum[lt] - (card_cum[l1] - card_cum[s1]) - (card_cum[l2] - card_cum[s2])
        upto = cum[le] - (card_cum[e1] - card_cum[s1]) - (card_cum[e2] - card_cum[s2])
        same = self.same[p]
        same_w = np.where((same >= 0)[:, None], reach_o[np.maximum(same, 0)], 0.0)
        return below + 0.5 * (upto - below + same_w)  # the identical combo was subtracted twice

    def _equity_reference(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        """Straightforward river equity, kept to test the indexed version."""
        o = 1 - p
        order = self.order[p]
        w = reach_o[order]
        cum = np.concatenate(([0.0], np.cumsum(w)))
        n = len(w)
        card_cum = np.zeros((52, n + 1))
        np.add.at(card_cum, (self.c1[o][order], np.arange(1, n + 1)), w)
        np.add.at(card_cum, (self.c2[o][order], np.arange(1, n + 1)), w)
        np.cumsum(card_cum, axis=1, out=card_cum)
        lt, le = self.lt[p], self.le[p]
        c1, c2 = self.c1[p], self.c2[p]
        wins = cum[lt] - card_cum[c1, lt] - card_cum[c2, lt]
        ties = (cum[le] - cum[lt]) - (card_cum[c1, le] - card_cum[c1, lt]) - (card_cum[c2, le] - card_cum[c2, lt])
        ties += self._same_weight(p, reach_o)  # the identical combo was subtracted twice
        return wins + 0.5 * ties


@dataclass
class SpotSolution:
    solver: StreetSolver
    combos: tuple[np.ndarray, np.ndarray]  # combo index of each solver hand, per player

    @property
    def tree(self) -> StreetTree:
        return self.solver.tree

    def strategy(self, node: int, combo: tuple[int, int] | int) -> dict[str, float]:
        """Action probabilities at ``node`` for one combo of the acting player."""
        n = self.tree.nodes[node]
        index = combo if isinstance(combo, (int, np.integer)) else COMBO_INDEX[tuple(sorted(combo))]
        where = np.flatnonzero(self.combos[n.player] == index)
        sigma = self.solver.average_strategy(node)
        if not len(where):  # combo not in the range: fall back to the range's average play
            weights = self.solver.ranges[n.player]
            mix = (sigma * weights).sum(axis=1) / max(weights.sum(), 1e-12)
            return dict(zip(n.actions, mix))
        return dict(zip(n.actions, sigma[:, where[0]]))

    def full_strategy(self, node: int) -> np.ndarray:
        """Strategy at ``node`` as (actions, 1326); hands outside the range get zeros."""
        n = self.tree.nodes[node]
        out = np.zeros((len(n.actions), len(COMBOS)))
        out[:, self.combos[n.player]] = self.solver.average_strategy(node)
        return out


def solve_spot(board: tuple[int, ...], ranges: tuple[np.ndarray, np.ndarray], pot: float,
               bets: tuple[float, float], behind: tuple[float, float], to_act: int, sizing: Sizing,
               big_blind: float, acted: tuple[bool, bool] = (False, False), raises: int = 0,
               last_raise: float | None = None, iterations: int = 150, samples: int = 60,
               min_weight: float = 1e-6, locks: dict | None = None, lookahead: bool = False,
               river_cards: int | None = None) -> SpotSolution:
    """Solve a heads-up street from the given state; player 0 is out of position.

    ``ranges`` are 1326-vectors of reach weights; combos touching the board or
    lighter than ``min_weight`` (relative to the heaviest) are dropped.
    ``lookahead`` (turn only): play the river out under every turn leaf
    (``solver.lookahead``) instead of valuing leaves by equity; ``river_cards``
    samples that many river cards instead of all of them.
    """
    live = card_mask(board)
    combos = []
    for r in ranges:
        r = np.asarray(r, float) * live
        top = r.max() if r.size else 0.0
        combos.append(np.flatnonzero(r > top * min_weight) if top > 0 else np.flatnonzero(live))
    tree = build_street(pot, bets, behind, to_act, sizing, big_blind, acted, raises, last_raise)
    payoffs = ComboPayoffs(combos[0], combos[1], board, samples)
    reach = (np.asarray(ranges[0], float)[combos[0]], np.asarray(ranges[1], float)[combos[1]])
    if lookahead and len(board) == 4:
        from pokerlab.solver.lookahead import LookaheadSolver

        stacks = (bets[0] + behind[0], bets[1] + behind[1])
        solver = LookaheadSolver(tree, reach, payoffs, (combos[0], combos[1]), tuple(board), stacks,
                                 river_cards=river_cards)
    else:
        solver = StreetSolver(tree, reach, payoffs)
    if locks:
        solver.locks.update(locks(solver, combos) if callable(locks) else locks)
    solver.iterate(iterations)
    return SpotSolution(solver, (combos[0], combos[1]))
