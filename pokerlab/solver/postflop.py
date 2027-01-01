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

from pokerlab.solver import compiled as ck
from pokerlab.solver.ranges import COMBO_INDEX, COMBOS, _strengths, card_mask, equity_matrices
from pokerlab.solver.street import NO_RAKE, Rake, Sizing, StreetSolver, StreetTree, build_street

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
        else:
            equity, valid = equity_matrices(self.idx[0], self.idx[1], board, samples, seed)
            # float32: these products dominate flop and turn solves
            self.ev = (np.ascontiguousarray(equity, np.float32), np.ascontiguousarray((valid - equity).T, np.float32))

    @staticmethod
    def _match(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        pos = np.full(len(COMBOS), -1, dtype=np.int64)
        pos[b] = np.arange(len(b))
        return pos[a]

    def _card_sums(self, o: int, reach_o: np.ndarray) -> np.ndarray:
        return np.bincount(self.c1[o], reach_o, 52) + np.bincount(self.c2[o], reach_o, 52)

    def _same_weight(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        same = self.same[p]
        return np.where(same >= 0, reach_o[np.maximum(same, 0)], 0.0)

    def mass(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        """Opponent weight each hand can face; ``reach_o`` may be a matrix of reach columns."""
        if reach_o.ndim == 1:
            return self.mass(p, reach_o[:, None])[:, 0]
        o = 1 - p
        reach_o = np.ascontiguousarray(reach_o)
        out = np.empty((len(self.idx[p]), reach_o.shape[1]), reach_o.dtype)
        ck.mass_kernel(self.c1[p], self.c2[p], self.same[p], self.c1[o], self.c2[o], reach_o, out)
        return out

    def equity(self, p: int, reach_o: np.ndarray, all_in: bool = True) -> np.ndarray:
        """Opponent weight each hand beats (ties half); exact on the river."""
        if not self.river:
            return (self.ev[p] @ reach_o.astype(np.float32)).astype(np.float64)
        if reach_o.ndim == 1:
            return self.equity(p, reach_o[:, None], all_in)[:, 0]
        o = 1 - p
        reach_o = np.ascontiguousarray(reach_o)
        out = np.empty((len(self.idx[p]), reach_o.shape[1]), reach_o.dtype)
        # order[q] / sorted_strength[q] describe the opponent of q
        ck.showdown_kernel(self.order[o], self.sorted_strength[o], self.c1[p], self.c2[p], self.order[p],
                           self.sorted_strength[p], self.c1[o], self.c2[o], reach_o, self.mass(p, reach_o), out)
        return out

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
    board: tuple[int, ...] = ()
    stacks: tuple[float, float] = (0.0, 0.0)  # most each player can put in on this street
    others: bool = False  # hands too unlikely to be solved play like the average of the range, instead of never
    given: tuple[np.ndarray, np.ndarray] | None = None  # the ranges the solve was asked for (1326 weights each)
    extra: np.ndarray | None = None  # with a gate: the hands that could come along (1326 weights)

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
        sigma = self.solver.average_strategy(node)
        if self.others:
            weights = self.solver.ranges[n.player]
            out[:] = ((sigma * weights).sum(axis=1) / max(weights.sum(), 1e-12))[:, None]
        out[:, self.combos[n.player]] = sigma
        return out


def solve_spot(board: tuple[int, ...], ranges: tuple[np.ndarray, np.ndarray], pot: float,
               bets: tuple[float, float], behind: tuple[float, float], to_act: int, sizing: Sizing,
               big_blind: float, acted: tuple[bool, bool] = (False, False), raises: int = 0,
               last_raise: float | None = None, iterations: int = 150, samples: int = 60,
               min_weight: float = 1e-6, locks: dict | None = None, lookahead: bool = False,
               river_cards: int | None = None, leaf_model=None, deep: tuple[int, int] | None = None,
               keep: tuple[int, int] | None = None, others: bool = False, drop: float = 0.0,
               gate=None, rake: Rake = NO_RAKE, river_sizing: Sizing | None = None, planned: bool = False) -> SpotSolution:
    """Solve a heads-up street from the given state; player 0 is out of position.

    ``drop`` leaves out each range's least likely hands, as many as hold this share of its weight together. (Never cut
    by how unlikely a single hand is: after a surprising action hundreds of unlikely hands can be most of a range.)

    ``ranges`` are 1326-vectors of reach weights; combos touching the board or
    lighter than ``min_weight`` (relative to the heaviest) are dropped.
    ``lookahead`` (turn only): play the river out under every turn leaf
    (``solver.lookahead``) instead of valuing leaves by equity; ``river_cards``
    samples that many river cards instead of all of them, ``river_sizing`` is the menu there. ``leaf_model`` (flop
    only): a ``solver.leafmodel.LeafModel`` valuing the flop leaves. ``deep`` (flop only)
    plays the hand out instead (``solver.deepflop``) on ``(turn cards, rivers for each)``.

    ``locks`` (node -> weight and strategy) fix part of a player's play; a function of
    the solver and its combos is asked for them half-way through.

    ``keep`` names a player and a combo that stays however unlikely it is: the hand that is really held.
    ``others``: the hands left out play like the average of their range (``SpotSolution.others``).

    ``gate`` (river, or turn with ``lookahead``; a ``solver.gate.Gate``): hands outside a player's range that may turn up all the same.
    ``rake``: what the house takes from the pot at the end of the hand.
    ``planned``: weight the iterations for a solve of exactly this length (``StreetSolver._schedule``).
    """
    live = card_mask(board)
    combos, ranges = [], [np.asarray(r, float) * live for r in ranges]
    given = (ranges[0].copy(), ranges[1].copy())
    if keep and live[keep[1]]:
        r = ranges[keep[0]]
        r[keep[1]] = max(r[keep[1]], 1e-4 * r.max())
    for p, r in enumerate(ranges):
        if gate and gate.player == p:
            r = r + gate.extra * live
        top = r.max() if r.size else 0.0
        used = r > top * min_weight if top > 0 else live.copy()
        if drop and top > 0:
            order = np.argsort(r, kind="stable")
            used[order[np.cumsum(r[order]) <= drop * r.sum()]] = False
        if keep and keep[0] == p:
            used[keep[1]] |= live[keep[1]]
        combos.append(np.flatnonzero(used))
    tree = build_street(pot, bets, behind, to_act, sizing, big_blind, acted, raises, last_raise, rake)
    payoffs = ComboPayoffs(combos[0], combos[1], board, samples)
    reach = (np.asarray(ranges[0], float)[combos[0]], np.asarray(ranges[1], float)[combos[1]])
    if lookahead and len(board) == 4:
        from pokerlab.solver.lookahead import RIVER_SIZING, LookaheadSolver

        stacks = (bets[0] + behind[0], bets[1] + behind[1])
        kind = LookaheadSolver
        if gate:
            from pokerlab.solver.gate import GatedTurn as kind
        solver = kind(tree, reach, payoffs, (combos[0], combos[1]), tuple(board), stacks,
                      river_cards=river_cards, river_sizing=river_sizing or RIVER_SIZING)
        if gate:
            p = gate.player
            solver.let_in(p, gate.extra[combos[p]], gate.worth(combos[1 - p], reach[1 - p], combos[p]))
    elif deep and len(board) == 3:
        from pokerlab.solver.deepflop import DeepFlopSolver

        stacks = (bets[0] + behind[0], bets[1] + behind[1])
        solver = DeepFlopSolver(tree, reach, payoffs, (combos[0], combos[1]), tuple(board), stacks, *deep)
    elif leaf_model is not None and len(board) == 3:
        from pokerlab.solver.leafmodel import LeafModelSolver

        stacks = (bets[0] + behind[0], bets[1] + behind[1])
        solver = LeafModelSolver(tree, reach, payoffs, (combos[0], combos[1]), tuple(board), stacks, leaf_model)
    elif gate:
        from pokerlab.solver.gate import GatedSolver

        p = gate.player
        solver = GatedSolver(tree, reach, payoffs, p, gate.extra[combos[p]], gate.worth(combos[1 - p], reach[1 - p], combos[p]))
    else:
        solver = StreetSolver(tree, reach, payoffs)
    if planned:
        solver.planned = iterations
    if callable(locks):  # they depend on the solution without them
        solver.iterate(iterations // 2)
        iterations -= iterations // 2
        locks = locks(solver, combos)
    if locks:
        solver.locks.update(locks)
    solver.iterate(iterations)
    return SpotSolution(solver, (combos[0], combos[1]), tuple(board), (bets[0] + behind[0], bets[1] + behind[1]),
                        others, given, gate.extra if gate else None)
