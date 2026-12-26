"""A street with two to six players that looks one betting round ahead.

``MultiwaySolver`` ends a flop or turn as if the hand were then checked down.
That gives draws all of their equity, lets nobody bet a made hand again and
makes calling look too cheap. Here every end of the street that leaves two
players with chips goes on with one round of betting on the next street: a
bet of one size, then only folds and calls (as in ``solver.lookahead``, the exact
version for two players on the turn).

There are too many next cards to keep a strategy for every hand on each of
them. On the next street a player acts by how good the hand has become on the
new board: on the river its place among the hands the players can hold, on the turn
its group in ``solver.abstraction``. Those strategies are learned together with
the street's own. After the next street the hand is checked down.
"""

from __future__ import annotations

import numpy as np
from numba import njit

from pokerlab.solver import compiled as ck
from pokerlab.solver.abstraction import board_buckets
from pokerlab.solver.multiway import MultiSizing, MultiwaySolver, _against, _flat, _reaches, _showdowns, build_tree
from pokerlab.solver.ranges import _CARD1, _CARD2, COMBOS

NEXT = MultiSizing(bets=(0.7,), raises=(), max_raises=1, all_in=0.7, closed=True)
RIVER_GROUPS = 40


@njit(cache=True, fastmath=True)
def _reach_next(parent, sigma, group, reach, first):
    """Reach of the next street's sequences on one runout: a hand plays like its group."""
    hands = reach.shape[1]
    for r in range(sigma.shape[0]):
        up = parent[r]
        for h in range(hands):
            reach[first + r, h] = reach[up, h] * sigma[r, group[h]]


@njit(cache=True, fastmath=True)
def _back_next(nodes, player, first, count, children, row, seq_at, p, sigma, group, weights, reach, values, regrets, sums, train):
    """Values of the next street from its ends up; ``regrets``/``sums`` collect this runout's updates per group."""
    hands = values.shape[1]
    for j in range(len(nodes) - 1, -1, -1):
        i = nodes[j]
        if player[i] < 0:
            continue
        values[i] = 0
        for a in range(count[i]):
            c = children[first[i] + a]
            if player[i] != p:
                for h in range(hands):
                    values[i, h] += values[c, h]
            else:
                for h in range(hands):
                    values[i, h] += sigma[row[i] + a, group[h]] * values[c, h]
        if train and player[i] == p:
            own = reach[seq_at[i, p]]
            for a in range(count[i]):
                c, r = children[first[i] + a], row[i] + a
                for h in range(hands):
                    regrets[r, group[h]] += weights[h] * (values[c, h] - values[i, h])
                    sums[r, group[h]] += weights[h] * own[h] * sigma[r, group[h]]


class AheadSolver(MultiwaySolver):
    """``MultiwaySolver`` for a flop or turn whose ends go on with a round of betting on the next street."""

    def __init__(self, board, *args, next_sizing: MultiSizing = NEXT, groups: int = RIVER_GROUPS, **kwargs) -> None:
        super().__init__(board, *args, **kwargs)
        if len(self.board) not in (3, 4):
            raise ValueError("only a flop or a turn has a next street")
        self._average = False  # play the next street by its average strategy instead of the current one
        self._grow(next_sizing)
        self._group(groups)
        tables = [np.zeros((len(self.next_parent[p]), self.groups), np.float32) for p in range(self.players)]
        self.next_regrets, self.next_sums, self.next_sigma = tables, *([np.zeros_like(t) for t in tables] for _ in range(2))
        self.reach = [np.zeros((self.sizes[p] + len(self.next_parent[p]), len(self.combos[p])), np.float32)
                      for p in range(self.players)]
        self.spare = self._spare()
        rows = [len(r) for r in self.reach]
        self.next_base = [np.array(np.cumsum([0] + [0 if q == p else rows[q] for q in range(self.players)])[:-1], np.int64)
                          for p in range(self.players)]
        self.work = [np.zeros((3, sum(rows) - rows[p], len(self.combos[p])), np.float32) for p in range(self.players)]
        self.next_values = [np.zeros((len(self.next_player), len(self.combos[p])), np.float32) for p in range(self.players)]

    # --- the next street ----------------------------------------------------------------

    def _grow(self, sizing: MultiSizing) -> None:
        """Betting trees under the ends of the street, as one forest."""
        n, dead, big_blind, stacks = self.players, self.dead, self.big_blind, self.stacks
        self.open = [int(i) for i in self.shows
                     if sum(not self.nodes[i].folded[q] and self.nodes[i].paid[q] < stacks[q] - 1e-9 for q in range(n)) > 1]
        player, first, count, children, row, roots, seq = [], [], [], [], [], [], []
        rows, parents = [0] * n, [[] for _ in range(n)]
        nodes = []
        for i in self.open:
            offset = len(nodes)
            tree, _ = build_tree(self.nodes[i].paid, stacks, dead, -1, sizing, big_blind, folded=self.nodes[i].folded)
            roots.append(offset)
            nodes += tree
            seq += [None] * len(tree)
            seq[offset] = list(self.seq_at[i])
            for k, node in enumerate(tree):
                p, at = node.player, seq[offset + k]
                player.append(p)
                first.append(len(children))
                count.append(len(node.children))
                row.append(rows[p] if p >= 0 else -1)
                for a, c in enumerate(node.children):
                    children.append(offset + c)
                    seq[offset + c] = list(at)
                    seq[offset + c][p] = self.sizes[p] + rows[p] + a
                    parents[p].append(at[p])
                if p >= 0:
                    rows[p] += len(node.children)
        ints = lambda v: np.array(v, dtype=np.int64)
        self.next_nodes, self.next_player = nodes, ints(player)
        self.next_links = tuple(ints(v) for v in (player, first, count, children, row))
        self.next_parent, self.next_roots = [ints(v) for v in parents], ints(roots)
        self.next_seq = ints(seq).reshape(-1, n)
        # Who has folded before the next street has nothing left to decide or win there.
        owner = np.repeat(np.arange(len(roots)), np.diff([*roots, len(nodes)]))
        self.next_mine, self.next_ends, self.next_won, self.next_shows, self.next_layers = [], [], [], [], []
        for p in range(n):
            mine = ints([k for k in range(len(nodes)) if not self.nodes[self.open[owner[k]]].folded[p]])
            ends = mine[self.next_player[mine] < 0] if len(mine) else mine
            won, shows, layers = self._settle([nodes[k] for k in ends], ends, dead)
            self.next_mine.append(mine)
            self.next_ends.append(ends)
            before = np.array([self.nodes[self.open[owner[k]]].paid[p] for k in ends], np.float32)
            self.next_won.append(won[p] + before - np.float32(self.start[p]))  # what the street cost is charged there
            self.next_shows.append(shows)
            self.next_layers.append(layers)
        # Ends of the street without a next one (somebody is all-in) are checked down.
        closed = [k for k, i in enumerate(self.shows) if i not in set(self.open)]
        starts, amounts, masks = self.layers
        keep = [np.arange(starts[k], starts[k + 1]) for k in closed]
        at = np.concatenate(keep).astype(int) if keep else np.zeros(0, int)
        self.closed = self.shows[closed]
        self.closed_layers = (ints(np.cumsum([0] + [len(k) for k in keep])), amounts[at], masks[at])

    def _group(self, groups: int) -> None:
        """Every hand's group on the next street, per sampled runout."""
        self.group = []
        if len(self.board) == 3:
            tables = np.array([board_buckets(self.board + r[:1]) for r in self.runouts])
            self.groups = int(tables[tables < 255].max()) + 1
            tables = np.where(tables == 255, 0, tables)
        else:
            self.groups = groups
            weight = np.zeros(len(COMBOS))
            for c, r in zip(self.combos, self.ranges):
                weight[c] += r
            boards = np.array([self.board + tuple(r) for r in self.runouts], np.int64)
            value = ck.strengths(_CARD1.astype(np.int64), _CARD2.astype(np.int64), boards)
            tables = np.zeros(value.shape, np.int64)
            for k, v in enumerate(value):
                _, rank = np.unique(v, return_inverse=True)
                w = np.bincount(rank, np.where(v < 0, 0, weight))
                share = ((np.cumsum(w) - w / 2) / max(w.sum(), 1e-12))[rank]
                tables[k] = np.minimum((share + share ** 2) / 2 * groups, groups - 1)  # finer among strong hands
        for c in self.combos:
            self.group.append(tables[:, c].astype(np.int64))

    # --- values -------------------------------------------------------------------------

    def _match_next(self, q: int) -> None:
        kind = np.where(self.next_player >= 0, ck.DECISION_KIND, ck.LEAF_KIND)
        _, _, count, _, row = self.next_links
        ck.match_all(kind, self.next_player, count, row, q, self.next_sums[q] if self._average else self.next_regrets[q],
                     self.next_sigma[q])

    def _sweep(self, p: int, runs, train: bool = False) -> np.ndarray:
        n, hands, base = self.players, len(self.combos[p]), self.next_base[p]
        values, after = self.values[p], self.next_values[p]
        values[self.ends] = 0
        shows = np.zeros((len(self.nodes), hands), np.float32)
        mass, wins, ties = self.work[p]
        regrets, sums = (np.zeros_like(self.next_regrets[p]) for _ in range(2)) if train else (self.next_regrets[p], self.next_sums[p])
        roots = np.array([k for k, i in enumerate(self.open) if not self.nodes[i].folded[p]], np.int64)
        leaves = np.array(self.open, np.int64)[roots]
        player, first, count, children, row = self.next_links
        for q in range(n):
            self._match_next(q)
        for k in runs:
            mass[:] = wins[:] = ties[:] = 0
            for q in range(n):
                if q == p and not train:
                    continue
                _reach_next(self.next_parent[q], self.next_sigma[q], self.group[q][k], self.reach[q], self.sizes[q])
                if q == p:
                    continue
                at = slice(base[q], base[q] + len(self.reach[q]))
                _against(*self.orders[k][p], self.c1[p], self.c2[p], *self.orders[k][q], self.c1[q], self.c2[q],
                         self.same[p][q], self.reach[q], mass[at], wins[at], ties[at], self.spare)
            _showdowns(self.closed, self.seq_at, n, p, *self.closed_layers, mass, wins, ties, base, shows)
            after[self.next_ends[p]] = 0
            _flat(self.next_ends[p], self.next_seq, n, p, self.next_won[p], mass, base, after)
            _showdowns(self.next_shows[p], self.next_seq, n, p, *self.next_layers[p], mass, wins, ties, base, after)
            _back_next(self.next_mine[p], player, first, count, children, row, self.next_seq, p, self.next_sigma[p],
                       self.group[p][k], self.ranges[p] * self.live[p][k], self.reach[p], after, regrets, sums, train)
            shows[leaves] += after[self.next_roots[roots]]
        for q in range(n):  # chances to face each range regardless of the runout
            if q != p:
                at = slice(base[q], base[q] + self.sizes[q])
                self._mass(p, q, mass[at])
        _flat(self.ends, self.seq_at, n, p, self.won[p], mass, base, values)
        seen = np.maximum(self.live[p][list(runs)].sum(axis=0), 1)
        values[self.shows] += shows[self.shows] / (seen * self.clear).astype(np.float32)
        if train:
            self._update = regrets, sums
        return values

    def _mass(self, p: int, q: int, out: np.ndarray) -> None:
        w = np.ascontiguousarray(self.reach[q][:self.sizes[q]].T)
        x = np.empty((len(self.combos[p]), w.shape[1]), np.float32)
        ck.mass_kernel(self.c1[p], self.c2[p], self.same[p][q], self.c1[q], self.c2[q], w, x)
        out[:] = np.maximum(x.T, 0)

    def _train(self, p: int, runs, weight: float, discount: float) -> None:
        values = self._sweep(p, runs, train=True)
        self._back(p, self.sigma[p], values, weight, discount, ck.TRAIN)
        regrets, sums = self._update
        self.next_regrets[p] = np.maximum(discount * self.next_regrets[p] + regrets, 0, dtype=np.float32)
        self.next_sums[p] += np.float32(weight) * sums

    def gains(self) -> list[float]:
        """As in ``MultiwaySolver``, for deviations on this street only; everyone keeps the average play on the next."""
        self._average = True
        try:
            return super().gains()
        finally:
            self._average = False
