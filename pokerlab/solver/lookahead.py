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
from pokerlab.solver.ranges import COMBOS
from pokerlab.solver.street import DECISION, LEAF, FlatTree, Sizing, StreetSolver, StreetTree, build_street

# One bet size and no raises: river subtrees value the turn leaves, they are not played from
# (the river is re-solved with the full menu when it comes).
RIVER_SIZING = Sizing(bets=(0.75,), raises=(), max_raises=1, all_in=False)
DTYPE = np.float32  # river arrays: half the memory traffic; values go back to the turn as float64

_C1 = np.array([c[0] for c in COMBOS])
_C2 = np.array([c[1] for c in COMBOS])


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
        for p in (0, 1):  # where the identical combo sits in the other player's sorted list
            o = 1 - p
            same = np.full(self.live[p].shape, -1, dtype=np.int64)
            for k in range(len(cards)):
                at = np.full(len(COMBOS), -1, dtype=np.int64)
                m = self.count[o][k]
                at[combos[o][self.live[o][k, :m]]] = np.arange(m)
                same[k] = at[combos[p][self.live[p][k]]]
            self.same.append(same)


class LookaheadSolver(StreetSolver):
    """CFR+ over a turn tree whose leaves continue into river subtrees for all river cards."""

    def __init__(self, tree: StreetTree, ranges, payoffs, combos: tuple[np.ndarray, np.ndarray],
                 board: tuple[int, ...], stacks: tuple[float, float], river_sizing: Sizing = RIVER_SIZING,
                 river_cards: int | None = None) -> None:
        super().__init__(tree, ranges, payoffs)
        if len(board) != 4:
            raise ValueError("lookahead solving needs a turn board")
        unseen = [c for c in range(52) if c not in board]
        if river_cards and river_cards < len(unseen):  # a fixed sample per board, so re-solves agree
            unseen = sorted(random.Random(f"rivers-{tuple(sorted(board))}").sample(unseen, river_cards))
        self.cards = np.array(unseen)
        # Chance weight per hand: of the 46 cards our hand leaves, 44 are possible rivers against any
        # opponent hand; averaging over the sampled cards our hand does not hold keeps every hand's
        # total weight at one (exact, 1/44, when all cards are used).
        self.weight = []
        for p in (0, 1):
            held = (_C1[combos[p]][:, None] == self.cards) | (_C2[combos[p]][:, None] == self.cards)
            self.weight.append(46.0 / (44.0 * np.maximum((~held).sum(axis=1), 1)))
        self.river = RiverCards(combos, board, self.cards)
        self.leaves = [i for i, node in enumerate(tree.nodes) if node.kind == LEAF and not node.all_in]
        self.subtrees: dict[int, StreetTree] = {}
        for i in self.leaves:
            b = tree.nodes[i].bets
            behind = (stacks[0] - b[0], stacks[1] - b[1])
            self.subtrees[i] = build_street(tree.pot + b[0] + b[1], (0.0, 0.0), behind, 0, river_sizing, tree.big_blind)
        self.sub = sub = FlatTree(list(self.subtrees.values()))
        showdowns = np.flatnonzero(sub.kind == ck.LEAF_KIND)
        self._sub_terms = np.concatenate([showdowns, np.flatnonzero(sub.kind == ck.FOLD_KIND)])
        self._sub_shows = len(showdowns)
        k = len(self.cards)
        # (cards, action rows, hands in that card's strength order)
        self._sub_regrets = tuple(np.zeros((k, sub.rows[p], len(self.ranges[p])), DTYPE) for p in (0, 1))
        self._sub_sums = tuple(np.zeros_like(r) for r in self._sub_regrets)

    # --- training ---------------------------------------------------------------

    def _terminals(self, ids, p, reach_o, reach_p=None):
        plain = [k for k, i in enumerate(ids) if i not in self.subtrees]
        deep = [k for k, i in enumerate(ids) if i in self.subtrees]
        out = np.empty((len(ids), len(self.ranges[p])))
        if plain:
            out[plain] = super()._terminals([ids[k] for k in plain], p, reach_o)
        if deep:
            out[deep] = self._river_pass(p, reach_o[self.leaves], reach_p[self.leaves], ck.TRAIN)
        return out

    def _river_pass(self, p: int, reach_o: np.ndarray, reach_p: np.ndarray | None, mode: int) -> np.ndarray:
        """Values of all turn leaves for ``p`` (rows as in ``self.leaves``): one sweep through every river."""
        o, sub, r = 1 - p, self.sub, self.river
        if reach_p is None:
            reach_p = np.zeros((len(reach_o), len(self.ranges[p])))
        values = ck.river_pass(
            *sub.links, sub.folder, sub.pots, sub.bets[:, p].copy(), sub.roots, self._sub_terms, self._sub_shows, p, mode,
            float(self.iterations), r.count[p], r.count[o], r.live[p], r.live[o], r.rank[p], r.rank[o],
            r.c1[p], r.c2[p], r.c1[o], r.c2[o], r.same[p], reach_p, reach_o, self._sub_regrets[p], self._sub_regrets[o],
            self._sub_sums[p], self._sub_sums[o])
        turn_bets = self.flat.bets[self.leaves, p]
        mass = self.payoffs.mass(p, np.ascontiguousarray(reach_o.T))
        return values * self.weight[p] - (mass * turn_bets).T

    # --- evaluation --------------------------------------------------------------

    def _values(self, node_id, p, reach_o, best):
        """Reach forward, all river subtrees in one pass, values back up (whole subtree at once)."""
        f, o = self.flat, 1 - p
        sigma = [np.empty_like(s) for s in self._sigma]
        for i, node in enumerate(self.tree.nodes):
            if node.kind == DECISION:
                sigma[node.player][f.row[i]:f.row[i] + len(node.actions)] = self.average_strategy(i)
        reach = np.zeros((len(f), len(self.ranges[o])))
        own = np.zeros((len(f), len(self.ranges[p])))
        reach[node_id] = reach_o  # everything outside this subtree keeps reach zero
        ck.forward(*f.links, p, sigma[p], sigma[o], own, reach)
        values = np.empty_like(own)
        ids = self._terminal_ids
        plain = [i for i in ids if i not in self.subtrees]
        if plain:
            values[plain] = super()._terminals(plain, p, reach)
        if self.leaves:
            values[self.leaves] = self._river_pass(p, reach[self.leaves], None, ck.BEST if best else ck.AVERAGE)
        ck.backward(*f.links, p, sigma[p], values, self._regrets[p], self._sums[p], own, 0.0,
                    ck.BEST if best else ck.AVERAGE)
        return values[node_id]
