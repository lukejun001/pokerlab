"""Turn solving with the river played out: a two-street solver.

``StreetSolver`` ends a turn solve at the end of the street and values the
leaves by equity over river cards, as if both players then checked down.
That ignores river betting entirely: draws are overvalued (they "realize"
all their equity), made hands cannot plan for value on the river and nobody
can bluff later, so turn play is distorted.

``LookaheadSolver`` replaces each turn leaf that is not all-in with a chance
node over every possible river card, followed by a river betting tree
(``river_sizing``, coarser than the turn's). River strategies are separate
per river card (it is public). One compiled pass (``solver.compiled``) sweeps
every subtree for every river card, with hands sorted by strength on that card
so that showdowns are linear scans.

Chance weights: for a valid pair of hands there are always ``cards - 4``
possible rivers (48 unseen cards minus both hands), so each card has weight
``1 / (cards - 4)`` and hands that hold the card get no weight on it.

Payoffs keep the turn's accounting: chips a player put in on the turn are
subtracted from every river outcome, so leaf values plug into the turn tree
exactly where the equity leaf was.
"""

from __future__ import annotations

import random

import numpy as np

from pokerlab.solver import compiled as ck
from pokerlab.solver import cores
from pokerlab.solver.ranges import COMBOS
from pokerlab.solver.street import DECISION, LEAF, BulkSolver, FlatTree, Sizing, StreetTree, build_street

# River subtrees value the turn leaves, they are not played from (the river is re-solved with the full menu when it comes), so
# they can be small. But the turn has to expect a raise: without one a bet on the river looks safer than it is. One bet size and
# one raise halve what our turn play gives a perfect opponent (1.66 to 1.03% of the pot on 24 spots), for 1.3 times the work.
RIVER_SIZING = Sizing(bets=(0.75,), raises=(1.0,), max_raises=2, all_in=False)
DTYPE = np.float32  # river arrays: half the memory traffic; values go back to the turn as float64

_C1 = np.array([c[0] for c in COMBOS])
_C2 = np.array([c[1] for c in COMBOS])


def river_sample(board: tuple[int, ...], size: int | None) -> np.ndarray:
    """All river cards, or a fixed sample of ``size`` per board, so that solving again agrees."""
    unseen = [c for c in range(52) if c not in board]
    if size and size < len(unseen):
        unseen = sorted(random.Random(f"rivers-{tuple(sorted(board))}").sample(unseen, size))
    return np.array(unseen)


class RiverCards:
    """Per river card, both players' live hands sorted by strength (padded to a common length)."""

    def __init__(self, combos: tuple[np.ndarray, np.ndarray], board: tuple[int, ...], cards: np.ndarray) -> None:
        boards = np.array([tuple(board) + (int(c),) for c in cards], dtype=np.int64)
        self.count, self.live, self.rank, self.c1, self.c2, self.same = [], [], [], [], [], []
        for p in (0, 1):
            c1, c2 = _C1[combos[p]], _C2[combos[p]]
            strength = ck.strengths(c1, c2, boards)  # -1 for hands holding the card: they sort first
            order = np.argsort(strength, axis=1, kind="stable")
            dead = (strength < 0).sum(axis=1)
            n = strength.shape[1]
            shifted = np.minimum(np.arange(n)[None, :] + dead[:, None], n - 1)  # live hands to the front
            live = np.take_along_axis(order, shifted, axis=1)
            self.count.append(n - dead)
            self.live.append(live)
            self.rank.append(np.take_along_axis(strength, live, axis=1))
            self.c1.append(c1[live])
            self.c2.append(c2[live])
        # Chance weight per hand: of the 46 cards our hand leaves, 44 are possible rivers against any
        # opponent hand; averaging over the sampled cards our hand does not hold keeps every hand's
        # total weight at one (exact, 1/44, when all cards are used).
        self.weight = []
        for p in (0, 1):
            held = (_C1[combos[p]][:, None] == cards) | (_C2[combos[p]][:, None] == cards)
            self.weight.append(46.0 / (44.0 * np.maximum((~held).sum(axis=1), 1)))
        for p in (0, 1):  # where the identical combo sits in the other player's sorted list
            o = 1 - p
            same = np.full(self.live[p].shape, -1, dtype=np.int64)
            for k in range(len(cards)):
                at = np.full(len(COMBOS), -1, dtype=np.int64)
                m = self.count[o][k]
                at[combos[o][self.live[o][k, :m]]] = np.arange(m)
                same[k] = at[combos[p][self.live[p][k]]]
            self.same.append(same)


def check_down(river: RiverCards, payoffs) -> tuple[np.ndarray, np.ndarray]:
    """What a sample of river cards gets wrong when both players check it down: the exact equity (``payoffs.ev``) less the
    sample's, for every pair of hands, per player. Added to the sampled values it takes most of the luck of the sample out."""
    valid = payoffs.ev[0] + payoffs.ev[1].T
    won = np.zeros_like(valid)
    dense = []
    for p in (0, 1):
        s = np.full(river.live[p].shape, -1, np.int64)
        for k, n in enumerate(river.count[p]):
            s[k, river.live[p][k, :n]] = river.rank[p][k, :n]
        dense.append(s)
    both = np.zeros_like(valid)
    for a, b in zip(*dense):
        live = (a >= 0)[:, None] & (b >= 0)
        both += live
        won += live * ((a[:, None] > b) + 0.5 * (a[:, None] == b)).astype(DTYPE)
    sampled = won * valid * river.weight[0][:, None], ((both - won) * valid).T * river.weight[1][:, None]
    return tuple(np.ascontiguousarray(e - s, DTYPE) for e, s in zip(payoffs.ev, sampled))


class LookaheadSolver(BulkSolver):
    """CFR over a turn tree whose leaves continue into river subtrees for all river cards."""

    def __init__(self, tree: StreetTree, ranges, payoffs, combos: tuple[np.ndarray, np.ndarray],
                 board: tuple[int, ...], stacks: tuple[float, float], river_sizing: Sizing = RIVER_SIZING,
                 river_cards: int | None = None, even: bool = False) -> None:
        super().__init__(tree, ranges, payoffs)
        if len(board) != 4:
            raise ValueError("lookahead solving needs a turn board")
        self.cards, self.river_sizing = river_sample(board, river_cards), river_sizing
        self.river = RiverCards(combos, board, self.cards)
        self.weight = self.river.weight
        self.adjust = check_down(self.river, payoffs) if even and len(self.cards) < 48 else None  # see ``check_down``
        self.leaves = [i for i, node in enumerate(tree.nodes) if node.kind == LEAF and not node.all_in]
        self.subtrees: dict[int, StreetTree] = {}
        for i in self.leaves:
            b = tree.nodes[i].bets
            behind = (stacks[0] - b[0], stacks[1] - b[1])
            self.subtrees[i] = build_street(tree.pot + b[0] + b[1], (0.0, 0.0), behind, 0, river_sizing, tree.big_blind,
                                            rake=tree.rake)
        self.sub = sub = FlatTree(list(self.subtrees.values()))
        showdowns = np.flatnonzero(sub.kind == ck.LEAF_KIND)
        self._sub_terms = np.concatenate([showdowns, np.flatnonzero(sub.kind == ck.FOLD_KIND)])
        self._sub_shows = len(showdowns)
        k = len(self.cards)
        # (cards, action rows, hands in that card's strength order)
        self._sub_regrets = tuple(np.zeros((k, sub.rows[p], len(self.ranges[p])), DTYPE) for p in (0, 1))
        self._sub_sums = tuple(np.zeros_like(r) for r in self._sub_regrets)

    # --- training ---------------------------------------------------------------

    def _terminals(self, p, reach_o, reach_p, values, skip=()):
        super()._terminals(p, reach_o, reach_p, values, skip=self.subtrees)
        if self.leaves:
            values[self.leaves] = self._river_pass(p, reach_o[self.leaves], reach_p[self.leaves], self._mode)

    def _river_pass(self, p: int, reach_o: np.ndarray, reach_p: np.ndarray, mode: int) -> np.ndarray:
        """Values of all turn leaves for ``p`` (rows as in ``self.leaves``): one sweep through every river."""
        o, sub, r = 1 - p, self.sub, self.river
        bets, schedule = sub.bets[:, p].copy(), self._schedule()
        by_card = (r.count[p], r.count[o], r.live[p], r.live[o], r.rank[p], r.rank[o], r.c1[p], r.c2[p], r.c1[o], r.c2[o], r.same[p])
        play = (self._sub_regrets[p], self._sub_regrets[o], self._sub_sums[p], self._sub_sums[o])

        def sweep(cards: slice) -> np.ndarray:
            return ck.river_pass(*sub.links, sub.folder, sub.won, bets, sub.roots, self._sub_terms, self._sub_shows, p, mode, *schedule,
                                 *(x[cards] for x in by_card), reach_p, reach_o, *(x[cards] for x in play))

        k = len(self.cards)
        if cores.busy():
            edges = np.linspace(0, k, min(cores.BLOCKS, k) + 1).astype(int)
            values = sum(cores.each(sweep, [slice(a, b) for a, b in zip(edges[:-1], edges[1:])]))
        else:
            values = sweep(slice(0, k))
        turn_bets = self.flat.bets[self.leaves, p]
        mass = self.payoffs.mass(p, np.ascontiguousarray(reach_o.T))
        values = values * self.weight[p] - (mass * turn_bets).T
        if self.adjust:
            values += (self.adjust[p] @ reach_o.T.astype(DTYPE)).T * self.flat.won[self.leaves][:, None]
        return values

    def river_strategy(self, leaf: int, card: int, p: int) -> dict[int, np.ndarray]:
        """How ``p`` plays the river after ``leaf`` when ``card`` falls: node of ``subtrees[leaf]`` -> (actions, turn hands)."""
        k, root = int(np.flatnonzero(self.cards == card)[0]), self.sub.roots[self.leaves.index(leaf)]
        n, out = self.river.count[p][k], {}
        hands = self.river.live[p][k, :n]
        for i, node in enumerate(self.subtrees[leaf].nodes):
            if node.kind != DECISION or node.player != p:
                continue
            row = self.sub.row[root + i]
            sums = self._sub_sums[p][k, row:row + len(node.actions), :n].astype(np.float64)
            total = sums.sum(axis=0)
            out[i] = np.full((len(node.actions), len(self.ranges[p])), 1.0 / len(node.actions))
            out[i][:, hands] = np.where(total > 0, sums / np.where(total > 0, total, 1.0), 1.0 / len(node.actions))
        return out
