"""Heads-up flop solving with the turn and the river played out: a three-street solver.

``LeafModelSolver`` ends a flop at the end of the street and asks a small network
what each hand is worth there. This solver plays the rest of the hand instead:
every end of the flop that is not all-in goes on, on a sample of turn cards, with the
turn's betting and then a round of river betting on a sample of river cards (as in
``solver.lookahead``). Every hand keeps a strategy of its own on every street.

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
from pokerlab.solver import cores
from pokerlab.solver.lookahead import _C1, _C2, DTYPE, RiverCards, check_down, river_sample
from pokerlab.solver.postflop import ComboPayoffs
from pokerlab.solver.street import LEAF, BulkSolver, FlatTree, Sizing, StreetTree, build_street

# What the flop solve expects later. Without the all-in on the turn, betting the flop into somebody who can still shove looked safer than it is.
TURN_SIZING = Sizing(bets=(0.75,), raises=(1.0,), max_raises=2, all_in_most=3.0)
RIVER_SIZING = Sizing(bets=(0.75,), raises=(1.0,), max_raises=2, all_in=False)
TURNS, RIVERS = 16, 2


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


class _Turn:
    """One turn card: the betting after every end of the flop, side by side, and the river under it.

    The arithmetic is that of ``LookaheadSolver``, but in one sweep for all the ends of the flop: with
    dozens of small trees, starting each compiled call used to cost as much as the solving."""

    def __init__(self, card: int, trees: list[StreetTree], stacks: list[tuple[float, float]],
                 combos: tuple[np.ndarray, np.ndarray], board: tuple[int, ...], rivers: int, river_sizing: Sizing,
                 even: bool = False) -> None:
        self.board, self.trees, self.stacks, self.combos, self.river_sizing = board, trees, stacks, combos, river_sizing
        self.alive = tuple(((_C1[c] != card) & (_C2[c] != card)).astype(DTYPE) for c in combos)
        self.payoffs = ComboPayoffs(combos[0], combos[1], board, 48)
        self.flat = f = FlatTree(trees)
        nodes = [(n, behind) for t, behind in zip(trees, stacks) for n in t.nodes]
        folds = np.flatnonzero(f.kind == ck.FOLD_KIND)
        self.all_in = np.array([i for i, (n, _) in enumerate(nodes) if n.kind == LEAF and n.all_in], np.int64)
        self.open = np.array([i for i, (n, _) in enumerate(nodes) if n.kind == LEAF and not n.all_in], np.int64)
        self.ends = np.concatenate([folds, self.all_in, self.open])
        self.won = []  # what a player gets at every end, before showdowns: the pot if the other one folded, less its bets
        for p in (0, 1):
            won = np.zeros(len(self.ends))
            won[:len(folds)] = np.where(f.folder[folds] == p, 0.0, f.won[folds])
            self.won.append((won - f.bets[self.ends, p]).astype(DTYPE))
        self.at = len(folds), len(folds) + len(self.all_in)
        after = [build_street(f.pots[i], (0.0, 0.0), tuple(nodes[i][1][q] - f.bets[i, q] for q in (0, 1)), 0,
                              river_sizing, trees[0].big_blind, rake=trees[0].rake) for i in self.open]
        self.river = RiverCards(combos, board, river_sample(board, rivers))
        self.adjust = check_down(self.river, self.payoffs) if even else None
        self.sub = sub = FlatTree(after) if after else None
        hands = [len(c) for c in combos]
        self.regrets = tuple(np.zeros((f.rows[p], hands[p]), DTYPE) for p in (0, 1))
        self.sums, self.sigma = (tuple(np.zeros_like(r) for r in self.regrets) for _ in range(2))
        self.reach, self.values = (tuple(np.zeros((len(f), n), DTYPE) for n in hands) for _ in range(2))
        if sub:
            shows, folds = np.flatnonzero(sub.kind == ck.LEAF_KIND), np.flatnonzero(sub.kind == ck.FOLD_KIND)
            self.terms, self.shows = np.concatenate([shows, folds]), len(shows)
            self.sub_regrets = tuple(np.zeros((len(self.river.count[0]), sub.rows[p], hands[p]), DTYPE) for p in (0, 1))
            self.sub_sums = tuple(np.zeros_like(r) for r in self.sub_regrets)

    def sweep(self, p: int, mine: np.ndarray, theirs: np.ndarray, mode: int, weight: float, discount: float) -> np.ndarray:
        """Values for ``p`` at the end of each flop line, given both players' reach there (lines x hands)."""
        o, f = 1 - p, self.flat
        for q in (0, 1):
            ck.match_all(f.kind, f.player, f.n_act, f.row, q, (self.regrets if mode == ck.TRAIN else self.sums)[q],
                         self.sigma[q])
        reach_p, reach_o, values = self.reach[p], self.reach[o], self.values[p]
        reach_p[f.roots], reach_o[f.roots] = mine * self.alive[p], theirs * self.alive[o]
        ck.forward(*f.links, p, self.sigma[p], self.sigma[o], reach_p, reach_o, 0, -1)
        reach = np.ascontiguousarray(reach_o[self.ends].T)
        out = self.payoffs.mass(p, reach) * self.won[p]
        first, last = self.at
        if last > first:
            out[:, first:last] += (self.payoffs.ev[p] @ reach[:, first:last]) * f.won[self.all_in].astype(DTYPE)
        if self.sub:
            sub, r = self.sub, self.river
            out[:, last:] += (ck.river_pass(
                *sub.links, sub.folder, sub.won, sub.bets[:, p].copy(), sub.roots, self.terms, self.shows, p, mode,
                weight, discount, r.count[p], r.count[o], r.live[p], r.live[o], r.rank[p], r.rank[o],
                r.c1[p], r.c2[p], r.c1[o], r.c2[o], r.same[p], reach_p[self.open], reach_o[self.open],
                self.sub_regrets[p], self.sub_regrets[o], self.sub_sums[p], self.sub_sums[o]) * r.weight[p]).T
            if self.adjust:
                out[:, last:] += (self.adjust[p] @ reach[:, last:]) * f.won[self.open].astype(DTYPE)
        values[self.ends] = out.T
        ck.backward(*f.links, p, self.sigma[p], values, self.regrets[p], self.sums[p], reach_p, DTYPE(weight),
                    DTYPE(discount), mode)
        return values[f.roots] * self.alive[p]


class DeepFlopSolver(BulkSolver):
    """CFR over a flop tree whose leaves continue into the turn and river on sampled cards."""

    def __init__(self, tree: StreetTree, ranges, payoffs, combos: tuple[np.ndarray, np.ndarray],
                 board: tuple[int, ...], stacks: tuple[float, float], turns: int = TURNS, rivers: int = RIVERS,
                 turn_sizing: Sizing = TURN_SIZING, river_sizing: Sizing = RIVER_SIZING, even: bool = False) -> None:
        super().__init__(tree, ranges, payoffs)
        if len(board) != 3:
            raise ValueError("deep flop solving needs a flop")
        self.leaves = [i for i, n in enumerate(tree.nodes) if n.kind == LEAF and not n.all_in]
        self._leaf_set = frozenset(self.leaves)
        self.turns = turn_sample(tuple(board), turns)
        behind = [tuple(stacks[q] - tree.nodes[i].bets[q] for q in (0, 1)) for i in self.leaves]
        trees = [build_street(tree.pot + sum(tree.nodes[i].bets), (0.0, 0.0), left, 0, turn_sizing, tree.big_blind,
                              rake=tree.rake)
                 for i, left in zip(self.leaves, behind)]
        self.after = [_Turn(c, trees, behind, combos, (*board, c), rivers, river_sizing, even) for c in self.turns
                      ] if trees else []
        self.weight = [47.0 / (45.0 * np.maximum(sum(t.alive[p] for t in self.after), 1.0)) for p in (0, 1)]

    def _terminals(self, p, reach_o, reach_p, values, skip=()):
        super()._terminals(p, reach_o, reach_p, values, skip=self._leaf_set)
        if not self.after:
            return
        mine, theirs = reach_p[self.leaves].astype(DTYPE), reach_o[self.leaves].astype(DTYPE)
        weight, discount = self._schedule() if self._mode == ck.TRAIN else (0.0, 1.0)

        def sweep(turn: _Turn) -> np.ndarray:
            return turn.sweep(p, mine, theirs, self._mode, weight, discount)

        total = sum(cores.each(sweep, self.after))
        mass = self.payoffs.mass(p, np.ascontiguousarray(reach_o[self.leaves].T))
        values[self.leaves] = total * self.weight[p] - (mass * self.flat.bets[self.leaves, p]).T
