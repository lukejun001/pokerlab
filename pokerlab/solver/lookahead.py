"""Turn solving with the river played out: a two-street solver.

``StreetSolver`` ends a turn solve at the end of the street and values the
leaves by equity over river cards, as if both players then checked down.
That ignores river betting entirely: draws are overvalued (they "realize"
all their equity), made hands cannot plan for value on the river and nobody
can bluff later, so turn play is distorted.

``LookaheadSolver`` replaces each turn leaf that is not all-in with a chance
node over every possible river card, followed by a river betting tree
(``river_sizing``, coarser than the turn's). River strategies are separate
per river card (it is public), but all cards of a subtree are solved at once
as a third array axis: arrays are ``(actions, hands, cards)``, so the Python
work does not grow with the number of cards.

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

from pokerlab.solver.ranges import COMBOS
from pokerlab.solver.street import DECISION, FOLD, LEAF, Sizing, StreetSolver, StreetTree, build_street

# One bet size and no raises: river subtrees value the turn leaves, they are not played from
# (the river is re-solved with the full menu when it comes).
RIVER_SIZING = Sizing(bets=(0.75,), raises=(), max_raises=1, all_in=False)
DTYPE = np.float32  # river arrays: half the memory traffic; values go back to the turn as float64

_C1 = np.array([c[0] for c in COMBOS])
_C2 = np.array([c[1] for c in COMBOS])


class RiverEquity:
    """Showdown equity on every river card at once, for fixed combo lists.

    The same index trick as ``ComboPayoffs`` on the river (opponent combos
    sorted by strength, listed once per card they hold, and differences of
    cumulative sums), with every table stacked over river cards so that one
    call values all cards: reach arrays are ``(combos, cards, columns)``.
    """

    def __init__(self, combos: tuple[np.ndarray, np.ndarray], board: tuple[int, ...], cards: np.ndarray) -> None:
        from pokerlab.solver.ranges import _strengths

        union = np.union1d(combos[0], combos[1])
        where = {c: k for k, c in enumerate(union)}
        idx = [np.array([where[c] for c in combos[p]]) for p in (0, 1)]
        k_cards = len(cards)
        strength = np.stack([_strengths(union, tuple(board) + (int(c),)) for c in cards])  # (cards, union)
        rank = np.empty_like(strength)
        for k in range(k_cards):  # dense ranks, 0 for hands that hold the river card
            rank[k] = np.searchsorted(np.unique(strength[k]), strength[k])
        span = len(union) + 2
        c1 = [_C1[combos[p]] for p in (0, 1)]
        c2 = [_C2[combos[p]] for p in (0, 1)]
        self.tables = []
        for p in (0, 1):
            o = 1 - p
            mine, theirs = rank[:, idx[p]], rank[:, idx[o]]
            n_o = theirs.shape[1]
            order = np.argsort(theirs, axis=1, kind="stable")
            sorted_rank = np.take_along_axis(theirs, order, axis=1)
            row = np.arange(k_cards)[:, None]
            flat = (sorted_rank + row * span).ravel()
            lt = np.searchsorted(flat, (mine + row * span).ravel(), "left").reshape(mine.shape) - row * n_o
            le = np.searchsorted(flat, (mine + row * span).ravel(), "right").reshape(mine.shape) - row * n_o
            # entries: each opponent combo once per card it holds, grouped by card, in strength order
            pos = np.tile(np.arange(n_o), 2)
            ecard = np.concatenate([c1[o][order], c2[o][order]], axis=1)  # (cards, 2 n_o)
            epos = np.broadcast_to(pos, ecard.shape)
            sort = np.argsort(ecard * n_o + epos, axis=1, kind="stable")
            ecard = np.take_along_axis(ecard, sort, axis=1)
            epos = np.take_along_axis(epos, sort, axis=1)
            erank = np.take_along_axis(sorted_rank, epos, axis=1)
            block = 53 * span
            key = (ecard * span + erank + row * block).ravel()
            m = 2 * n_o

            def find(card, r, side):
                q = (card[None, :] * span + r + row * block).ravel()
                return np.searchsorted(key, q, side).reshape(r.shape) - row * m

            zero = np.zeros_like(mine)
            # Flat row indices into 2-D views, so each lookup is one fast row gather:
            # reach is (n_o * cards, columns) with row j * cards + k; cumulative tables are
            # (cards * (len + 1), columns) with a zero row at the start of every card block.
            gather = (order * k_cards + row).ravel()
            entries = (epos + row * n_o).ravel()
            cum_rows = lambda index: (index + row * (n_o + 1)).ravel()
            ccum_rows = lambda index: (index + row * (m + 1)).ravel()
            self.tables.append((gather, entries, cum_rows(lt), cum_rows(le),
                                ccum_rows(find(c1[p], zero, "left")), ccum_rows(find(c2[p], zero, "left")),
                                ccum_rows(find(c1[p], mine, "left")), ccum_rows(find(c1[p], mine, "right")),
                                ccum_rows(find(c2[p], mine, "left")), ccum_rows(find(c2[p], mine, "right")),
                                n_o, mine.shape[1]))
        same = {c: k for k, c in enumerate(combos[1])}
        same0 = np.array([same.get(c, -1) for c in combos[0]])
        same = {c: k for k, c in enumerate(combos[0])}
        same1 = np.array([same.get(c, -1) for c in combos[1]])
        self.same = (same0, same1)

    def equity(self, p: int, reach_o: np.ndarray) -> np.ndarray:
        """Opponent weight each of ``p``'s hands beats (ties half), per card: in and out ``(combos, cards, columns)``."""
        gather, entries, lt, le, s1, s2, l1, e1, l2, e2, n_o, n_p = self.tables[p]
        k_cards, t = reach_o.shape[1], reach_o.shape[2]
        flat = reach_o.reshape(-1, t)
        w = np.take(flat, gather, axis=0).reshape(k_cards, n_o, t)  # each card's opponent combos in strength order
        cum = np.zeros((k_cards, n_o + 1, t), dtype=reach_o.dtype)
        np.cumsum(w, axis=1, out=cum[:, 1:, :])
        ccum = np.zeros((k_cards, 2 * n_o + 1, t), dtype=reach_o.dtype)
        np.cumsum(np.take(w.reshape(-1, t), entries, axis=0).reshape(k_cards, 2 * n_o, t), axis=1, out=ccum[:, 1:, :])
        cum, ccum = cum.reshape(-1, t), ccum.reshape(-1, t)
        take = lambda table, rows: np.take(table, rows, axis=0)
        base1, base2 = take(ccum, s1), take(ccum, s2)
        below = take(cum, lt) - (take(ccum, l1) - base1) - (take(ccum, l2) - base2)
        upto = take(cum, le) - (take(ccum, e1) - base1) - (take(ccum, e2) - base2)
        same = self.same[p]
        same_w = np.where((same >= 0)[:, None, None], reach_o[np.maximum(same, 0)], 0.0)  # (n_p, cards, t)
        ties = (upto - below).reshape(k_cards, n_p, t).transpose(1, 0, 2) + same_w
        return below.reshape(k_cards, n_p, t).transpose(1, 0, 2) + 0.5 * ties

class LookaheadSolver(StreetSolver):
    """CFR+ over a turn tree whose leaves continue into river subtrees for all river cards."""

    def __init__(self, tree: StreetTree, ranges, payoffs, combos: tuple[np.ndarray, np.ndarray],
                 board: tuple[int, ...], stacks: tuple[float, float], river_sizing: Sizing = RIVER_SIZING,
                 river_equity: RiverEquity | None = None, river_cards: int | None = None) -> None:
        super().__init__(tree, ranges, payoffs)
        if len(board) != 4:
            raise ValueError("lookahead solving needs a turn board")
        unseen = [c for c in range(52) if c not in board]
        if river_cards and river_cards < len(unseen):  # a fixed sample per board, so re-solves agree
            unseen = sorted(random.Random(f"rivers-{tuple(sorted(board))}").sample(unseen, river_cards))
        self.cards = np.array(unseen)
        self.live = tuple(((_C1[combos[p]][:, None] != self.cards[None, :])
                           & (_C2[combos[p]][:, None] != self.cards[None, :])).astype(DTYPE) for p in (0, 1))
        # Chance weight per hand: of the 46 cards our hand leaves, 44 are possible rivers against any
        # opponent hand; averaging over the sampled cards our hand does not hold keeps every hand's
        # total weight at one (exact, 1/44, when all cards are used).
        self.weight = tuple(46.0 / (44.0 * np.maximum(self.live[p].sum(axis=1, dtype=np.float64), 1.0))
                            for p in (0, 1))
        self.river = river_equity or RiverEquity(combos, board, self.cards)
        self.subtrees: dict[int, StreetTree] = {}
        self.sub_regrets: dict[int, dict[int, np.ndarray]] = {}
        self.sub_sums: dict[int, dict[int, np.ndarray]] = {}
        n, k = (len(self.ranges[0]), len(self.ranges[1])), len(self.cards)
        for i, node in enumerate(tree.nodes):
            if node.kind != LEAF or node.all_in:
                continue
            b = node.bets
            behind = (stacks[0] - b[0], stacks[1] - b[1])
            sub = build_street(tree.pot + b[0] + b[1], (0.0, 0.0), behind, 0, river_sizing, tree.big_blind)
            self.subtrees[i] = sub
            self.sub_regrets[i] = {j: np.zeros((len(s.actions), n[s.player], k), dtype=DTYPE)
                                   for j, s in enumerate(sub.nodes) if s.kind == DECISION}
            self.sub_sums[i] = {j: np.zeros_like(r) for j, r in self.sub_regrets[i].items()}

    # --- training ---------------------------------------------------------------

    def _terminals(self, ids, p, reach_o, reach_p=None):
        plain = [i for i in ids if i not in self.subtrees]
        out = super()._terminals(plain, p, reach_o) if plain else {}
        deep = [i for i in ids if i in self.subtrees]
        if deep:
            out.update(self._river_pass(deep, p, reach_o, reach_p, train=True))
        return out

    def _sub_strategy(self, leaf: int, node: int, train: bool) -> np.ndarray:
        if train:
            return self._regret_matching(self.sub_regrets[leaf][node])
        sums = self.sub_sums[leaf][node]
        total = sums.sum(axis=0, keepdims=True)
        return np.where(total > 0, sums / np.where(total > 0, total, 1.0), 1.0 / sums.shape[0])

    def _river_pass(self, leaves, p, reach_o, reach_p, train: bool, best: bool = False) -> dict[int, np.ndarray]:
        """Values of turn leaves for player ``p`` (one sweep through all their river subtrees).

        ``train``: CFR+ update with current strategies (needs ``reach_p``);
        otherwise evaluate average strategies, or best responses if ``best``.
        """
        o = 1 - p
        live_p, live_o = self.live[p], self.live[o]
        state = {}
        for leaf in leaves:
            sub = self.subtrees[leaf]
            ro: list = [None] * len(sub.nodes)
            rp: list = [None] * len(sub.nodes)
            ro[0] = reach_o[leaf].astype(DTYPE)[:, None] * live_o
            if train:
                rp[0] = reach_p[leaf].astype(DTYPE)[:, None] * live_p
            strategies = {}
            for j, node in enumerate(sub.nodes):
                if node.kind != DECISION:
                    continue
                sigma = self._sub_strategy(leaf, j, train) if (train or node.player != p or not best) else None
                strategies[j] = sigma
                for a, child in enumerate(node.children):
                    if node.player == p:
                        ro[child] = ro[j]
                        if train:
                            rp[child] = rp[j] * sigma[a]
                    else:
                        ro[child] = ro[j] * sigma[a]
                        if train:
                            rp[child] = rp[j]
            state[leaf] = (ro, rp, strategies)

        # Every terminal of every subtree at once: one mass product and one equity call.
        terminals = [(leaf, j) for leaf in leaves for j, node in enumerate(self.subtrees[leaf].nodes)
                     if node.kind != DECISION]
        stacked = np.stack([state[leaf][0][j] for leaf, j in terminals], axis=2)  # (n_o, cards, T)
        n_o, k_cards, t = stacked.shape
        mass = self.payoffs.mass(p, stacked.reshape(n_o, k_cards * t)).reshape(-1, k_cards, t)
        sd = [c for c, (leaf, j) in enumerate(terminals) if self.subtrees[leaf].nodes[j].kind == LEAF]
        equity = self.river.equity(p, stacked[:, :, sd]) if sd else None
        column = {key: c for c, key in enumerate(terminals)}
        sd_column = {terminals[c]: k for k, c in enumerate(sd)}

        out = {}
        for leaf in leaves:
            sub = self.subtrees[leaf]
            ro, rp, strategies = state[leaf]
            values: list = [None] * len(sub.nodes)
            for j in range(len(sub.nodes) - 1, -1, -1):
                node = sub.nodes[j]
                if node.kind != DECISION:
                    b = node.bets
                    m = mass[:, :, column[(leaf, j)]]
                    if node.kind == FOLD:
                        won = -b[p] if node.player == p else sub.pot + b[0] + b[1] - b[p]
                        values[j] = won * m
                    else:
                        values[j] = (sub.pot + b[0] + b[1]) * equity[:, :, sd_column[(leaf, j)]] - b[p] * m
                    continue
                children = np.stack([values[c] for c in node.children])
                if node.player != p:
                    values[j] = children.sum(axis=0)
                elif best and not train:
                    values[j] = children.max(axis=0)
                else:
                    sigma = strategies[j]
                    value = (sigma * children).sum(axis=0)
                    if train:
                        regrets = self.sub_regrets[leaf][j]
                        regrets += children - value
                        np.maximum(regrets, 0.0, out=regrets)
                        self.sub_sums[leaf][j] += self.iterations * rp[j] * sigma
                    values[j] = value
            turn_bet = self.tree.nodes[leaf].bets[p]
            river_value = self.weight[p] * (values[0] * live_p).sum(axis=1, dtype=np.float64)
            out[leaf] = river_value - turn_bet * self.payoffs.mass(p, reach_o[leaf])
        return out

    # --- evaluation --------------------------------------------------------------

    def _terminal(self, node, p, reach_o):
        leaf = next((i for i, n in enumerate(self.tree.nodes) if n is node), None)
        if leaf in self.subtrees:
            return self._river_pass([leaf], p, {leaf: reach_o}, None, train=False, best=self._best)[leaf]
        return super()._terminal(node, p, reach_o)

    _best = False

    def _values(self, node_id, p, reach_o, best):
        self._best = best
        return super()._values(node_id, p, reach_o, best)
