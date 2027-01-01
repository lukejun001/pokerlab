"""One betting street with two to six players, solved range against ranges.

Three or more players after the flop are too many for the heads-up solver
(``solver.street``): its payoffs are matrices of one hand against another. Here
every opponent is handled apart. For a hand of ours and each opponent we need
only three weights of that opponent's range: all it can hold, what we beat and
what we tie. The product over opponents is the chance of winning, and the ties
split the pot. The one approximation is that two *opponents* may hold the same
card; cards shared with our own hand are excluded exactly.

An opponent's range at a node depends only on its own actions so far, so those
weights are computed once per own-action sequence, not once per node.

The tree uses real chips over the whole hand, so side pots, unequal stacks and
players who are already all-in come out right. ``path`` puts the actions that
really happened into the tree with their real sizes.

Before the river, a street ends in a showdown over sampled runouts (new ones
every iteration), which assumes that no more bets follow.

A river can have gates, as ``solver.gate`` has them heads-up: hands a player should not hold after the turn come along
if that pays them more than the turn solution did (``let_in``).

With more than two players the result has no equilibrium guarantee; ``gains``
measures what each player could still win by deviating alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

from pokerlab.solver import compiled as ck
from pokerlab.solver.ranges import _CARD1, _CARD2, COMBOS, card_mask, runouts
from pokerlab.solver.street import NO_RAKE, Rake

BLOCK = 32  # sequences handled together, see ``_against``


@dataclass(frozen=True)
class MultiSizing:
    """Bets and raises as fractions of the pot (after calling)."""

    bets: tuple[float, ...] = (0.5, 1.0)
    raises: tuple[float, ...] = (1.0,)
    max_raises: int = 2  # bets and raises on the street before only all-in remains
    all_in: float = 2.0  # all-in is an option when it is at most this many pots
    commit: float = 0.7  # sizes that put in more than this share of the stack become all-in
    closed: bool = False  # after ``max_raises`` not even all-in is left: only fold or call


@dataclass
class MultiNode:
    player: int = -1  # -1 at the end of the street
    paid: tuple[float, ...] = ()  # chips of every player over the whole hand
    folded: tuple[bool, ...] = ()
    actions: list[str] = field(default_factory=list)
    amounts: list[float] = field(default_factory=list)  # whole-hand chips after the action
    children: list[int] = field(default_factory=list)


def build_tree(paid, stacks, dead: float, to_act: int, sizing: MultiSizing, big_blind: float,
               path: tuple[tuple[int, str, float], ...] = (), max_nodes: int = 20000,
               folded: tuple[bool, ...] | None = None) -> tuple[list[MultiNode], list[int]]:
    """The street's tree, and the nodes the real actions in ``path`` lead through (ending where it stands now).

    ``paid`` and ``stacks`` are whole-hand chips put in so far and at most; ``dead`` is money of players who
    folded before this street. ``path`` holds ``(player, "fold" | "call" | "raise", whole-hand chips after it)``.
    ``folded`` marks players who are out from the start. ``to_act`` -1 is the first player able to act.
    """
    n = len(paid)
    start = max(paid)
    nodes: list[MultiNode] = []
    trail: list[int] = []

    def following(p: int, paid, folded, acted) -> int:
        level = max(paid)
        for k in range(1, n + 1):
            q = (p + k) % n
            if not folded[q] and paid[q] < stacks[q] - 1e-9 and (not acted[q] or paid[q] < level - 1e-9):
                return q
        return -1

    def expand(p: int, paid, folded, acted, raises: int, last: float, step: int) -> int:
        """``step``: how much of ``path`` led here, or -1 off it."""
        me = len(nodes)
        if me >= max_nodes:
            raise ValueError("tree too large")
        node = MultiNode(p, tuple(paid), tuple(folded))
        nodes.append(node)
        if step >= 0:
            trail.append(me)
        if p < 0 or sum(not f for f in folded) == 1:
            node.player = -1
            return me
        level, stack = max(paid), stacks[p]
        call = min(level, stack)
        pot = dead + sum(paid) + call - paid[p]
        real = path[step] if 0 <= step < len(path) else None
        if real and real[0] != p:
            raise ValueError("path out of step")
        options = []
        if level > paid[p] + 1e-9:
            options.append(("fold", paid[p]))
        options.append(("call", call))
        rivals = [stacks[q] for q in range(n) if q != p and not folded[q]]
        top = min(stack, max(rivals))  # more could not be called
        targets: list[float] = []
        if top > level + 1e-9:
            if raises < sizing.max_raises:
                for f in sizing.raises if level > start + 1e-9 else sizing.bets:
                    t = level + max(f * pot, last, big_blind)
                    if t < paid[p] + sizing.commit * (top - paid[p]):
                        targets.append(t)
            if (raises < sizing.max_raises or not sizing.closed) and (top - level <= sizing.all_in * pot or not targets):
                targets.append(top)
        real_raise = real and real[1] == "raise"
        if real_raise:
            size = min(real[2], top) if real[2] > level else top
            if size > level and not any(abs(t - size) <= 0.05 * (size - level) for t in targets):
                near = min(range(len(targets)), key=lambda k: abs(np.log((targets[k] - level) / (size - level))),
                           default=None)
                if near is not None and (len(targets) > 1 and targets[near] < top - 1e-9):
                    targets[near] = size
                else:
                    targets.append(size)
        options += [("allin" if t >= top - 1e-9 else "raise", t) for t in sorted(set(targets))]
        chosen = -1
        if real:
            if real[1] == "raise":
                sizes = [k for k, (a, _) in enumerate(options) if a in ("raise", "allin")]
                chosen = min(sizes, key=lambda k: abs(options[k][1] - real[2]), default=-1)
            else:
                chosen = next((k for k, (a, _) in enumerate(options) if a == real[1]), -1)
            if chosen < 0:
                raise ValueError(f"no {real[1]} in the tree")
        for k, (action, amount) in enumerate(options):
            node.actions.append(action)
            node.amounts.append(amount)
            new_paid, new_folded, new_acted = list(paid), list(folded), list(acted)
            new_paid[p], new_acted[p] = amount, True
            new_raises, new_last = raises, last
            if action == "fold":
                new_folded[p] = True
            elif action != "call":
                new_raises, new_last = raises + 1, max(last, amount - level)
            node.children.append(expand(following(p, new_paid, new_folded, new_acted), new_paid, new_folded, new_acted,
                                        new_raises, new_last, step + 1 if k == chosen else -1))
        return me

    paid, out = list(map(float, paid)), list(folded or [False] * n)
    expand(following(n - 1, paid, out, [False] * n) if to_act < 0 else to_act, paid, out, [False] * n, 0, 0.0, 0)
    return nodes, trail


@njit(cache=True, fastmath=True, nogil=True)
def _played(reach, on):
    """Mark the sequences that some hand takes; whatever follows the others is worth nothing.

    Rare is not never: the answer to a rare action is what keeps it rare, so it has to be learned."""
    for s in range(reach.shape[0]):
        total = reach.dtype.type(0)
        for h in range(reach.shape[1]):
            total += reach[s, h]
        on[s] = total > 0


@njit(cache=True, fastmath=True, nogil=True)
def _against(order_p, rank_p, live_p, c1p, c2p, order_o, rank_o, live_o, c1o, c2o, same, reach, on, mass, wins, ties, work):
    """For every hand and every opponent sequence (rows of ``reach``) that is ``on``: the weight it can face, beat and tie.

    ``order``/``rank`` list each side's hands from weakest to strongest; the first ``live`` of them count
    (the others collide with the runout). One sweep adds the opponent's hands from the weakest up, for a
    block of sequences at a time that fits the processor's cache. ``work``: a spare buffer of
    ``BLOCK * (opponent hands + 3 * hands)`` or more."""
    n_o, n_p = reach.shape[1], mass.shape[1]
    zero = reach.dtype.type(0)
    dead = np.ones(n_o, np.bool_)
    for j in range(live_o):
        dead[order_o[j]] = False
    rows = np.flatnonzero(on)
    for block in range(0, len(rows), BLOCK):
        ids = rows[block:block + BLOCK]
        seqs = len(ids)
        w = work[:n_o * seqs].reshape((n_o, seqs))
        out = work[n_o * seqs:(n_o + 3 * n_p) * seqs].reshape((3, n_p, seqs))
        for h in range(n_o):
            for s in range(seqs):
                w[h, s] = reach[ids[s], h]
        out[:] = zero
        total, cards = np.zeros(seqs, reach.dtype), np.zeros((52, seqs), reach.dtype)
        i = j = 0
        while i < live_p or j < live_o:
            r, end = rank_p[i] if i < live_p else np.iinfo(np.int64).max, i
            while end < live_p and rank_p[end] == r:
                end += 1
            for equal in (False, True):
                while j < live_o and (rank_o[j] < r or equal and rank_o[j] == r):
                    h = order_o[j]
                    a, b = c1o[h], c2o[h]
                    for s in range(seqs):
                        x = w[h, s]
                        total[s] += x
                        cards[a, s] += x
                        cards[b, s] += x
                    j += 1
                for k in range(i, end):
                    h = order_p[k]
                    a, b, own = c1p[h], c2p[h], same[h]
                    if not equal:
                        for s in range(seqs):
                            out[1, h, s] = max(total[s] - cards[a, s] - cards[b, s], zero)
                        continue
                    for s in range(seqs):
                        out[2, h, s] = total[s] - cards[a, s] - cards[b, s] - out[1, h, s]
                    if own >= 0 and not dead[own]:  # our own two cards: subtracted twice, and a tie
                        for s in range(seqs):
                            out[2, h, s] += w[own, s]
                    for s in range(seqs):
                        out[2, h, s] = max(out[2, h, s], zero)
            i = end
        for k in range(live_p):
            h = order_p[k]
            a, b, own = c1p[h], c2p[h], same[h]
            for s in range(seqs):
                out[0, h, s] = total[s] - cards[a, s] - cards[b, s]
            if own >= 0 and not dead[own]:
                for s in range(seqs):
                    out[0, h, s] += w[own, s]
            for s in range(seqs):
                out[0, h, s] = max(out[0, h, s], zero)
        for h in range(n_p):
            for s in range(seqs):
                mass[ids[s], h], wins[ids[s], h], ties[ids[s], h] = out[0, h, s], out[1, h, s], out[2, h, s]


@njit(cache=True, nogil=True)
def _faced(node, seq_at, players, p, base, on):
    """Whether every opponent of ``p`` really plays to this node."""
    for q in range(players):
        if q != p and not on[base[q] + seq_at[node, q]]:
            return False
    return True


@njit(cache=True, fastmath=True, nogil=True)
def _showdowns(ends, seq_at, players, p, layer_start, layer_amount, layer_mask, mass, wins, ties, base, on, values):
    """Add every showdown's winnings (``base`` + sequence picks an opponent's row of ``mass``/``wins``/``ties``)."""
    hands = values.shape[1]
    c = np.empty((players, hands), values.dtype)
    for e in range(len(ends)):
        node = ends[e]
        if not _faced(node, seq_at, players, p, base, on):
            continue
        for l in range(layer_start[e], layer_start[e + 1]):
            mask, amount = layer_mask[l], layer_amount[l]
            if not (mask >> p) & 1:
                continue
            tied = 1  # number of rows of ``c`` in use: c[k] = chance that nobody beats us and k tie
            c[0] = amount
            for q in range(players):
                if q == p:
                    continue
                s = base[q] + seq_at[node, q]
                if (mask >> q) & 1:
                    c[tied] = 0
                    for k in range(tied, -1, -1):
                        if k:
                            for h in range(hands):
                                c[k, h] = c[k, h] * wins[s, h] + c[k - 1, h] * ties[s, h]
                        else:
                            for h in range(hands):
                                c[0, h] *= wins[s, h]
                    tied += 1
                else:
                    for k in range(tied):
                        for h in range(hands):
                            c[k, h] *= mass[s, h]
            for k in range(tied):
                share = values.dtype.type(1.0 / (k + 1))
                for h in range(hands):
                    values[node, h] += share * c[k, h]


@njit(cache=True, fastmath=True, nogil=True)
def _flat(ends, seq_at, players, p, gain, mass, base, on, values):
    """``values[end] = gain[end] *`` the weight of all opponents together."""
    hands = values.shape[1]
    for e in range(len(ends)):
        node = ends[e]
        if gain[e] == 0 or not _faced(node, seq_at, players, p, base, on):
            values[node] = 0
            continue
        for h in range(hands):
            values[node, h] = gain[e]
        for q in range(players):
            if q != p:
                s = base[q] + seq_at[node, q]
                for h in range(hands):
                    values[node, h] *= mass[s, h]


@njit(cache=True, fastmath=True, nogil=True)
def _reaches(parent, sigma, reach):
    """Reach of one player's hands per own sequence: its parent sequence times the action's probability."""
    for s in range(1, reach.shape[0]):
        for h in range(reach.shape[1]):
            reach[s, h] = reach[parent[s], h] * sigma[s - 1, h]


class _Gate:
    """Hands of one player that may come along: how often each does, by regret matching, as in ``solver.gate``."""

    def __init__(self, extra: np.ndarray, worth: np.ndarray) -> None:
        self.extra, self.worth, self.come = extra, worth, np.ones_like(extra)
        self._gain, self._loss = np.zeros(len(extra)), np.zeros(len(extra))

    def learn(self, value: np.ndarray, faced: np.ndarray, discount: float) -> None:
        stay = self.worth * faced
        now = self.come * value + (1 - self.come) * stay
        self._gain = np.maximum(discount * self._gain + value - now, 0.0)
        self._loss = np.maximum(discount * self._loss + stay - now, 0.0)
        total = self._gain + self._loss
        self.come = np.where(total > 0, self._gain / np.where(total > 0, total, 1.0), 1.0).astype(np.float32)


class MultiwaySolver:
    """Discounted CFR over one street for two to six ranges. Players are in postflop order.

    ``ranges``: 1326 weights per player. ``runs``: sampled runouts per iteration before the river."""

    def __init__(self, board, ranges, paid, stacks, dead: float, to_act: int, sizing: MultiSizing, big_blind: float,
                 path=(), min_weight: float = 1e-3, runs: int = 4, samples: int = 48, seed: int = 0,
                 rake: Rake = NO_RAKE, gates: dict | None = None, planned: int | None = None) -> None:
        """``gates``: player -> (1326 weights of hands that may come along, on the scale of its range; chips each of them gets otherwise,
        per hand and deal, already divided by the weight of the others it can face). ``planned``: as in ``StreetSolver._schedule``."""
        self.board, self.players = tuple(board), len(paid)
        self.planned, gates = planned, gates or {}
        self.dead, self.stacks, self.big_blind, self.rake = dead, tuple(map(float, stacks)), big_blind, rake
        n = self.players
        self.nodes, self.trail = build_tree(paid, stacks, dead, to_act, sizing, big_blind, tuple(path))
        self.start = tuple(map(float, paid))
        live = card_mask(self.board)
        self.combos, self.ranges = [], []
        self.gates = {}
        for p, r in enumerate(ranges):
            r = np.asarray(r, float) * live
            if r.max() <= 0:
                r = live.astype(float)
            every = r + gates[p][0] * live if p in gates else r
            keep = np.flatnonzero(every > min_weight * every.max())
            total = r[keep].sum()
            self.combos.append(keep)
            self.ranges.append((r[keep] / total).astype(np.float32))
            if p in gates:
                extra, worth = gates[p]
                self.gates[p] = _Gate((extra[keep] / total).astype(np.float32), np.asarray(worth, float)[keep])
        self.c1 = [_CARD1[c].astype(np.int64) for c in self.combos]
        self.c2 = [_CARD2[c].astype(np.int64) for c in self.combos]
        self.same = [[self._match(a, b) for b in self.combos] for a in self.combos]
        # tree as arrays; a player's sequence s > 0 is its strategy row s - 1
        kind, player, first, count, children, row = [], [], [], [], [], []
        rows = [0] * n
        self.seq_at = np.zeros((len(self.nodes), n), np.int64)
        parents: list[list[int]] = [[0] for _ in range(n)]
        for i, node in enumerate(self.nodes):
            p = node.player
            kind.append(ck.DECISION_KIND if p >= 0 else ck.LEAF_KIND)
            player.append(p)
            first.append(len(children))
            count.append(len(node.children))
            children.extend(node.children)
            row.append(rows[p] if p >= 0 else -1)
            for a, c in enumerate(node.children):
                self.seq_at[c] = self.seq_at[i]
                self.seq_at[c, p] = rows[p] + a + 1
                parents[p].append(int(self.seq_at[i, p]))
            if p >= 0:
                rows[p] += len(node.children)
        ints = lambda v: np.array(v, dtype=np.int64)
        self.links = tuple(ints(v) for v in (kind, player, first, count, children, row))
        self.parents = [ints(v) for v in parents]
        self.sizes = [len(v) for v in parents]
        self.base = [ints(np.cumsum([0] + [0 if q == p else self.sizes[q] for q in range(n)])[:-1]) for p in range(n)]
        self._ends(dead)
        shape = [(rows[p], len(self.combos[p])) for p in range(n)]
        self.regrets = [np.zeros(s, np.float32) for s in shape]
        self.sums = [np.zeros(s, np.float32) for s in shape]
        self.sigma = [np.zeros(s, np.float32) for s in shape]
        self.reach = [np.zeros((self.sizes[p], len(self.combos[p])), np.float32) for p in range(n)]
        self.values = [np.zeros((len(self.nodes), len(self.combos[p])), np.float32) for p in range(n)]
        self._buffers()
        self.runouts = self._sample(samples, seed)
        self.runs = min(runs, len(self.runouts))
        self.orders = [self._order(r) for r in self.runouts]
        self.live = [np.array([[(c not in r) for c in range(52)] for r in self.runouts])[:, self.c1[p]]
                     & np.array([[(c not in r) for c in range(52)] for r in self.runouts])[:, self.c2[p]] for p in range(n)]
        # Given our hand, a runout misses all opponents' cards with this chance.
        unseen = 52 - len(self.board)
        self.clear = 1.0
        for k in range(5 - len(self.board)):
            self.clear *= (unseen - 2 * n - k) / (unseen - 2 - k)
        self.rng = np.random.default_rng(seed)
        self.decks = [np.zeros(0, np.int64)] * n
        self.iterations = 0

    def _sample(self, samples: int, seed: int) -> list[tuple[int, ...]]:
        """The runouts to use. Their cards come in no meaningful order."""
        return runouts(self.board, samples, seed)

    def _buffers(self) -> None:
        """Reused memory: weights of all opponents' sequences against each player's hands, and room for ``_against``."""
        rows, hands = [len(r) for r in self.reach], [len(c) for c in self.combos]
        self.work = [np.zeros((3, sum(rows) - rows[p], hands[p]), np.float32) for p in range(self.players)]
        self.spare = np.empty(4 * BLOCK * max(hands), np.float32)

    @staticmethod
    def _match(a, b) -> np.ndarray:
        at = np.full(len(COMBOS), -1, np.int64)
        at[b] = np.arange(len(b))
        return at[a]

    def _ends(self, dead: float) -> None:
        self.ends = np.array([i for i, x in enumerate(self.nodes) if x.player < 0], np.int64)
        self.won, self.shows, self.layers = self._settle([self.nodes[i] for i in self.ends], self.ends, dead)

    def _settle(self, ends: list[MultiNode], ids, dead: float) -> tuple:
        """Ends of the betting: what each player has paid, which of them are showdowns, and their pots in layers
        with who can win them."""
        n = self.players
        won, shows, starts, amounts, masks = np.zeros((n, len(ends))), [], [0], [], []
        for e, node in enumerate(ends):
            alive = [q for q in range(n) if not node.folded[q]]
            total, second = dead + sum(node.paid), sorted(node.paid)[-2]
            uncalled = max(node.paid) - second
            pays = float(self.rake.left(total, uncalled)) - uncalled  # what the called money pays
            for q in range(n):
                won[q, e] = self.start[q] - node.paid[q]
            if len(alive) == 1:
                won[alive[0], e] += pays + uncalled
                continue
            shows.append(ids[e])
            below, extra = 0.0, dead
            for level in sorted({node.paid[q] for q in alive}):
                amount = sum(min(x, level) - min(x, below) for x in node.paid)
                if level == max(node.paid[q] for q in alive):  # more than anyone alive put in: a folder's money
                    amount += sum(max(x - level, 0.0) for x in node.paid)
                back = uncalled if level == max(node.paid) else 0.0  # nobody called it, so it is not raked either
                amounts.append((amount + extra - back) * pays / max(total - uncalled, 1e-9) + back)
                masks.append(sum(1 << q for q in alive if node.paid[q] >= level - 1e-9))
                below, extra = level, 0.0
            starts.append(len(amounts))
        layers = (np.array(starts, np.int64), np.array(amounts, np.float32), np.array(masks, np.int64))
        return won.astype(np.float32), np.array(shows, np.int64), layers

    def _order(self, runout) -> list[tuple[np.ndarray, np.ndarray, int]]:
        board = np.array([self.board + tuple(runout)], np.int64)
        out = []
        for a, b in zip(self.c1, self.c2):
            value = ck.strengths(a, b, board)[0]
            order = np.argsort(np.where(value < 0, np.iinfo(np.int64).max, value), kind="stable")
            out.append((order, value[order], int((value >= 0).sum())))
        return out

    # --- values -----------------------------------------------------------------------

    def _sweep(self, p: int, runs) -> np.ndarray:
        """Values of every end of the street for player ``p`` against the current ``reach`` of the others."""
        n, hands, base = self.players, len(self.combos[p]), self.base[p]
        values, river = self.values[p], len(self.board) == 5
        values[self.ends] = 0
        shows = values if river else np.zeros((len(self.nodes), hands), np.float32)
        mass, wins, ties = self.work[p]
        on = self._on(p, base)
        for k in runs:
            for q in range(n):
                if q == p:
                    continue
                at = slice(base[q], base[q] + self.sizes[q])
                _against(*self.orders[k][p], self.c1[p], self.c2[p], *self.orders[k][q], self.c1[q], self.c2[q],
                         self.same[p][q], self.reach[q], on[at], mass[at], wins[at], ties[at], self.spare)
            if not river:
                _showdowns(self.shows, self.seq_at, n, p, *self.layers, mass, wins, ties, base, on, shows)
        self._pay(p, runs, shows, on, base, mass, wins, ties)
        return values

    def _on(self, p: int, base, reach=None) -> np.ndarray:
        """Which of the opponents' sequences are played at all."""
        on, reach = np.zeros(len(self.work[p][0]), np.bool_), reach or self.reach
        for q in range(self.players):
            if q != p:
                _played(reach[q], on[base[q]:base[q] + len(reach[q])])
        return on

    def _pay(self, p: int, runs, shows, on, base, mass, wins, ties) -> None:
        """Chips won and lost at the street's ends, from the showdowns of each runout (``shows``) and the money put in."""
        n, values, river = self.players, self.values[p], len(self.board) == 5
        if not river:  # chances to face each range regardless of the runout
            for q in range(n):
                if q != p:
                    self._mass(p, q, mass[base[q]:base[q] + self.sizes[q]])
        _flat(self.ends, self.seq_at, n, p, self.won[p], mass, base, on, values)
        if river:
            _showdowns(self.shows, self.seq_at, n, p, *self.layers, mass, wins, ties, base, on, values)
        else:
            seen = np.maximum(self.live[p][list(runs)].sum(axis=0), 1)
            values[self.shows] += shows[self.shows] / (seen * self.clear).astype(np.float32)

    def _mass(self, p: int, q: int, out: np.ndarray) -> None:
        w = np.ascontiguousarray(self.reach[q][:self.sizes[q]].T)
        x = np.empty((len(self.combos[p]), w.shape[1]), np.float32)
        ck.mass_kernel(self.c1[p], self.c2[p], self.same[p][q], self.c1[q], self.c2[q], w, x)
        out[:] = np.maximum(x.T, 0)

    def _back(self, p: int, sigma, values, weight: float, discount: float, mode: int) -> np.ndarray:
        kind, player, first, count, children, row = self.links
        own = self.reach[p][self.seq_at[:, p]] if mode == ck.TRAIN else values
        ck.backward(kind, player, first, count, children, row, p, sigma, values, self.regrets[p], self.sums[p], own,
                    np.float32(weight), np.float32(discount), mode)
        return values

    def iterate(self, n: int = 1) -> None:
        kind, player, _, count, _, row = self.links
        for q in range(self.players):
            self.reach[q][0] = self.ranges[q]
        for _ in range(n):
            self.iterations += 1
            t, power, weight = self.iterations, 1.5, (self.iterations / 10) ** 3
            if self.planned:  # see ``StreetSolver._schedule``
                power, weight = 1 + 3 * min(t / self.planned, 1.0), 1000 * (t / self.planned) ** 5
            past = (t - 1) ** power
            for p in range(self.players):
                for q in range(self.players):
                    ck.match_all(kind, player, count, row, q, self.regrets[q], self.sigma[q])
                    if q in self.gates:
                        self.reach[q][0] = self.ranges[q] + self.gates[q].extra * self.gates[q].come
                    _reaches(self.parents[q], self.sigma[q], self.reach[q][:self.sizes[q]])
                self._train(p, self._deal(p), weight, past / (past + 1))
                if p in self.gates:
                    self.gates[p].learn(self.values[p][0], self._faced(p), past / (past + 1))

    def _faced(self, p: int) -> np.ndarray:
        """Weight of all opponents' hands together that each hand of ``p`` can face at the start, as they are now."""
        out = np.ones(len(self.combos[p]))
        for q in range(self.players):
            if q != p:
                x = np.empty((len(out), 1), np.float32)
                ck.mass_kernel(self.c1[p], self.c2[p], self.same[p][q], self.c1[q], self.c2[q], self.reach[q][:1].T.copy(), x)
                out *= np.maximum(x[:, 0], 0)
        return out

    def _deal(self, p: int) -> np.ndarray:
        """The next few runouts of player ``p``'s shuffled deck of them, so that all come up equally often."""
        if len(self.decks[p]) < self.runs:
            self.decks[p] = np.concatenate([self.decks[p], self.rng.permutation(len(self.runouts))])
        out, self.decks[p] = self.decks[p][:self.runs], self.decks[p][self.runs:]
        return np.unique(out)  # the same one can come up twice where two decks meet

    def _train(self, p: int, runs, weight: float, discount: float) -> None:
        self._back(p, self.sigma[p], self._sweep(p, runs), weight, discount, ck.TRAIN)

    # --- results ----------------------------------------------------------------------

    def average(self, p: int) -> np.ndarray:
        """Average strategy of player ``p``: one row per action (``rows`` of a node), one column per hand."""
        kind, player, _, count, _, row = self.links
        out = np.zeros_like(self.sums[p])
        ck.match_all(kind, player, count, row, p, self.sums[p], out)
        return out

    def strategy(self, node: int) -> np.ndarray:
        """``(actions, 1326)`` average strategy at a node; hands outside the range play like the range does."""
        x = self.nodes[node]
        row = self.links[5][node]
        sigma = self.average(x.player)[row:row + len(x.actions)]
        weights = self.ranges[x.player] * self.reach_to(node, x.player)
        mean = (sigma * weights).sum(axis=1) / max(weights.sum(), 1e-12)
        if weights.sum() <= 0:
            mean = np.full(len(x.actions), 1 / len(x.actions))
        out = np.repeat(mean[:, None], len(COMBOS), axis=1)
        out[:, self.combos[x.player]] = sigma
        return out / np.maximum(out.sum(axis=0), 1e-12)

    def reach_to(self, node: int, p: int) -> np.ndarray:
        """How often player ``p`` takes its own actions on the way to ``node``, per hand of its range."""
        sigma, out = self.average(p), np.ones(len(self.combos[p]))
        s = int(self.seq_at[node, p])
        while s:
            out *= sigma[s - 1]
            s = int(self.parents[p][s])
        return out

    def range_at(self, node: int, p: int) -> np.ndarray:
        """1326 weights of player ``p``'s range at ``node``."""
        out = np.zeros(len(COMBOS))
        out[self.combos[p]] = self.ranges[p] * self.reach_to(node, p)
        return out

    def gains(self) -> list[float]:
        """Chips each player could win by a best response while the others keep their average strategies."""
        out, everything = [], range(len(self.runouts))
        average = [self.average(q) for q in range(self.players)]
        for q in range(self.players):
            self.reach[q][0] = self.ranges[q]
            _reaches(self.parents[q], average[q], self.reach[q][:self.sizes[q]])
        for p in range(self.players):
            ends = self._sweep(p, everything).copy()
            total = 1.0
            for q in range(self.players):
                if q != p:
                    x = np.empty((self.sizes[q], len(self.combos[p])), np.float32)
                    self._mass(p, q, x)
                    total = total * x[0]
            best = self._back(p, average[p], ends.copy(), 0.0, 1.0, ck.BEST)[0]
            mine = self._back(p, average[p], ends, 0.0, 1.0, ck.AVERAGE)[0]
            out.append(float(self.ranges[p] @ (best - mine)) / max(float(self.ranges[p] @ total), 1e-12))
        return out
