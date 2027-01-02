"""Six-handed blueprint: a coarse strategy for the whole hand, learned by self-play.

This is the first half of the recipe behind Pluribus (Brown & Sandholm,
"Superhuman AI for multiplayer poker", 2019): Monte Carlo CFR on a simplified
game, all streets and all six players together, so preflop play accounts for
how hands really do later. Two simplifications make it fit on a desktop:

* few bet sizes, equal stacks, and a cap on how many players see a flop;
* similar hands share a strategy (``solver.abstraction``), and only the current
  street's group is remembered.

Training is external-sampling MCCFR: each iteration deals one hand, one player
tries every action, everyone else plays one sampled action. Iterations are
weighted linearly by discounting after every batch. With more than two players
this has no equilibrium guarantee.

Threads share the regret tables without locks; the rare lost update is noise.

With ``--rake 0.05 --rake-cap 3`` the house takes 5% of every pot that saw a flop, 3 big blinds at most, so the
strategy learns which small edges a raked table no longer pays for.

Train with ``python -m pokerlab.solver.blueprint --minutes 60 --out FILE``. ``--seats 9`` learns tables of up to nine: the same
game with three more seats that act first, and about four times as many situations.

``--attack BLUEPRINT`` trains an attacker instead: every seat learns, on its own,
the best response to five players who keep playing that finished blueprint. What
it wins shows how far the blueprint is from an equilibrium of the simplified
game (at least that far: the attacker sees the same groups of hands and bet
sizes, and is not trained to the end). ``blueprint?path=FILE`` plays it.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numba import njit

from pokerlab.solver import abstraction as ab
from pokerlab.solver.compiled import _score7
from pokerlab.solver.ranges import _CARD1, _CARD2
from pokerlab.solver.street import Rake

# Seats go round the table: 0 to 3 are UTG, HJ, CO and BTN of a table of six, 4 and 5 the blinds, and 6, 7 and 8 the seats a
# table of nine has before those. So a smaller table is the bigger one after its first seats have folded.
SB, BB = 4, 5
FOLD, CALL, RAISE = 0, 1, 2  # CALL includes checking
FOLDED_OUT, SHOWDOWN = -1, -2  # ``player`` of terminal nodes
ALL_IN = 1000.0  # a bet size meaning the whole stack


@dataclass(frozen=True)
class Sizes:
    """Bets and raises as fractions of the pot, and the most bets and raises on one street."""

    bets: tuple[float, ...]
    raises: tuple[float, ...]
    limit: int


@dataclass(frozen=True)
class GameSpec:
    stack: float = 100.0
    max_players: int = 3  # who may put money in preflop
    limps: bool = True  # one open limp, plus the small blind completing
    seats: tuple[int, ...] = (0, 1, 2, 3, 4, 5)  # the others have folded
    preflop_jam_only: bool = False  # push/fold game, for testing
    heads_up: tuple[Sizes, ...] = (Sizes((0.33, 0.75), (1.0,), 2), Sizes((0.75,), (ALL_IN,), 2),
                                   Sizes((0.75, ALL_IN), (ALL_IN,), 2))
    multiway: tuple[Sizes, ...] = (Sizes((0.5,), (1.0,), 2), Sizes((0.75,), (ALL_IN,), 2),
                                   Sizes((0.75,), (ALL_IN,), 2))
    commit: float = 0.67  # postflop, a bet above this share of the stack behind is all-in
    preflop_raises: int = 4  # the last of them is always all-in
    rake: float = 0.0  # the house's share of a pot that saw a flop, and the most it takes, in big blinds
    rake_cap: float | None = None

    @classmethod
    def load(cls, text: str) -> GameSpec:
        spec = json.loads(text)
        for name in ("heads_up", "multiway"):
            spec[name] = tuple(Sizes(tuple(s["bets"]), tuple(s["raises"]), s["limit"]) for s in spec[name])
        return cls(**{**spec, "seats": tuple(spec["seats"])})

    @property
    def places(self) -> int:
        """Seats in the arrays: six, or as many as the highest seat needs."""
        return max(6, max(self.seats) + 1)


class Tree:
    """Flat betting tree. ``paid[i, p]`` is what seat ``p`` has put in at node ``i``, in big blinds."""

    FIELDS = ("player", "street", "live", "paid", "start", "count", "child", "action", "to")

    def __init__(self, **arrays) -> None:
        for name in self.FIELDS:
            setattr(self, name, arrays[name])

    @classmethod
    def build(cls, spec: GameSpec) -> Tree:
        player, street, live_, paid, count = [], [], [], [], []
        edges: list[list[tuple[int, float, int]]] = []
        stack, N = spec.stack, spec.places
        postflop_order = tuple((SB + k) % N for k in range(N))

        def new(p, st, live, bets) -> int:
            player.append(p)
            street.append(st)
            live_.append(sum(1 << q for q in live))
            paid.append(bets)
            edges.append([])
            return len(player) - 1

        def preflop(start, live, bets, raises, acted, involved) -> int:
            p = next((q for q in ((start + k) % N for k in range(N)) if q in live and q not in acted), None)
            level = max(bets)
            if len(live) == 1:
                return new(FOLDED_OUT, 0, live, bets)
            if p is None:
                if level >= stack:
                    return new(SHOWDOWN, 0, live, bets)
                return postflop(1, 0, tuple(q for q in postflop_order if q in live), bets, level, 0, frozenset())
            me = new(p, 0, live, bets)
            put = lambda v: bets[:p] + (v,) + bets[p + 1:]
            nxt, joined = (p + 1) % N, involved | {p}
            if level > bets[p]:
                edges[me].append((FOLD, bets[p], preflop(nxt, live - {p}, bets, raises, acted, involved)))
            room = len(joined) <= spec.max_players
            if raises == 0:
                can_call = p == BB or (spec.limps and room and (not involved or p == SB))
            else:
                can_call = room and (raises == 1 or p in involved)
            if spec.preflop_jam_only and raises == 0 and p != BB:
                can_call = False
            if can_call:
                edges[me].append((CALL, level, preflop(nxt, live, put(level), raises, acted | {p}, joined)))
            if level < stack and raises < spec.preflop_raises:
                callers = sum(bets[q] == level for q in involved)
                if raises == 0:
                    to = (3.0 if p in (SB, BB) else 2.5) + len(involved)
                elif raises == 1:
                    to = level * (4 if p in (SB, BB) else 3) + max(0, callers - 1) * level
                else:
                    to = level * 2.3
                if raises >= spec.preflop_raises - 1 or to > 0.45 * stack or spec.preflop_jam_only:
                    to = stack
                edges[me].append((RAISE, to, preflop(nxt, live, put(to), raises + 1, frozenset({p}), joined)))
            return me

        def postflop(st, start, order, bets, base, raises, acted) -> int:
            """``base``: what each live player had put in before this street."""
            level = max(bets[q] for q in order)
            if len(order) == 1:
                return new(FOLDED_OUT, st, order, bets)
            n = len(order)
            k = next((j for j in ((start + i) % n for i in range(n)) if order[j] not in acted), None)
            if k is None:
                if st == 3 or level >= stack:
                    return new(SHOWDOWN, st, order, bets)
                return postflop(st + 1, 0, order, bets, level, 0, frozenset())
            p = order[k]
            me = new(p, st, order, bets)
            put = lambda v: bets[:p] + (v,) + bets[p + 1:]
            if level > bets[p]:
                rest = order[:k] + order[k + 1:]
                edges[me].append((FOLD, bets[p], postflop(st, k % len(rest), rest, bets, base, raises, acted)))
            edges[me].append((CALL, level, postflop(st, (k + 1) % n, order, put(level), base, raises, acted | {p})))
            sizes = (spec.heads_up if n == 2 else spec.multiway)[st - 1]
            if level < stack and raises < sizes.limit:
                seen = set()
                pot = sum(bets) + level - bets[p]
                for f in sizes.bets if level == base else sizes.raises:
                    to = round(level + f * pot, 2)
                    if to - base > spec.commit * (stack - base):
                        to = stack
                    if to not in seen:
                        seen.add(to)
                        child = postflop(st, (k + 1) % n, order, put(to), base, raises + 1, frozenset({p}))
                        edges[me].append((RAISE, to, child))
            return me

        blinds = tuple({SB: 0.5, BB: 1.0}.get(q, 0.0) for q in range(N))
        preflop((BB + 1) % N, frozenset(spec.seats), blinds, 0, frozenset(), frozenset())
        count = np.array([len(e) for e in edges], np.int32)
        flat = [x for e in edges for x in e]
        return cls(
            player=np.array(player, np.int8), street=np.array(street, np.int8), live=np.array(live_, np.uint8 if N <= 8 else np.uint16),
            paid=np.array(paid, np.float32), start=np.concatenate([[0], np.cumsum(count)[:-1]]).astype(np.int64),
            count=count, child=np.array([x[2] for x in flat], np.int32),
            action=np.array([x[0] for x in flat], np.int8), to=np.array([x[1] for x in flat], np.float32))

    def won(self, spec: GameSpec) -> np.ndarray:
        """What the pot of every node pays if the hand ends there: all of it, less the rake once there was a flop."""
        paid = np.sort(self.paid.astype(float), axis=1)
        pot, uncalled = paid.sum(axis=1), paid[:, -1] - paid[:, -2]
        flop = (self.street > 0) | (self.player == SHOWDOWN)  # all-in before the flop still deals one
        return np.where(flop, Rake(spec.rake, spec.rake_cap).left(pot, uncalled), pot).astype(np.float32)

    def offsets(self, buckets: tuple[int, int, int, int]) -> tuple[np.ndarray, int]:
        """First table entry of every node; entries run over buckets, then actions."""
        size = np.array(buckets)[self.street] * self.count
        ends = np.cumsum(size, dtype=np.int64)
        return ends - size, int(ends[-1])


# --- dealing ------------------------------------------------------------------------


@dataclass
class Boards:
    """A pool of full boards with every combo's bucket on each street."""

    cards: np.ndarray  # (boards, 5)
    flop: np.ndarray  # flop of each board, an index into ``flop_buckets``
    flop_buckets: np.ndarray
    turn_buckets: np.ndarray
    river_buckets: np.ndarray

    @classmethod
    def sample(cls, flops: int, runouts: int, seed: int = 0, buckets: int = ab.RIVER_BUCKETS) -> Boards:
        rng = np.random.default_rng(seed)
        centres = ab.load_centres(buckets)
        cards = np.empty((flops, runouts, 5), np.int64)
        for f in range(flops):
            deck = rng.permutation(52)
            cards[f, :, :3] = np.sort(deck[:3])
            for r in range(runouts):
                cards[f, r, 3:] = rng.choice(deck[3:], 2, replace=False)
        cards = cards.reshape(-1, 5)
        return cls(cards, np.repeat(np.arange(flops), runouts),
                   ab.assign_boards(_CARD1, _CARD2, cards[::runouts, :3].copy(), ab.EDGES, centres[3]),
                   ab.assign_boards(_CARD1, _CARD2, cards[:, :4].copy(), ab.EDGES, centres[4]),
                   ab.river_boards(_CARD1, _CARD2, cards, buckets))


@njit(cache=True, nogil=True)
def _deal(cards, flop, pre_b, flop_b, turn_b, river_b, bucket, strength):
    """One random deal: every player's bucket on every street and strength at showdown."""
    k = np.random.randint(len(cards))
    used = np.zeros(52, np.bool_)
    for c in cards[k]:
        used[c] = True
    counts, suits, suit_counts = np.zeros(13, np.int64), np.zeros(4, np.int64), np.zeros(4, np.int64)
    for p in range(len(strength)):
        while True:
            a = np.random.randint(52)
            if not used[a]:
                used[a] = True
                break
        while True:
            b = np.random.randint(52)
            if not used[b]:
                used[b] = True
                break
        if a > b:
            a, b = b, a
        h = a * (103 - a) // 2 + b - a - 1  # index in itertools.combinations(range(52), 2)
        bucket[0, p], bucket[1, p] = pre_b[h], flop_b[flop[k], h]
        bucket[2, p], bucket[3, p] = turn_b[k, h], river_b[k, h]
        counts[:] = 0
        suits[:] = 0
        suit_counts[:] = 0
        for i in range(7):
            c = cards[k, i] if i < 5 else (a if i == 5 else b)
            counts[c >> 2] += 1
            suits[c & 3] |= 1 << (c >> 2)
            suit_counts[c & 3] += 1
        strength[p] = _score7(counts, suits, suit_counts)


# --- training -----------------------------------------------------------------------


@njit(cache=True, nogil=True)
def _payoff(player, live, pot, paid, strength, p):
    """``pot``: what the winners share (``Tree.won``)."""
    if player == FOLDED_OUT:
        return pot - paid[p]
    best, winners = np.int64(-1), 0
    for q in range(len(strength)):
        if (live >> q) & 1:
            if strength[q] > best:
                best, winners = strength[q], 1
            elif strength[q] == best:
                winners += 1
    return np.float32((pot / winners if strength[p] == best else 0.0) - paid[p])


@njit(cache=True, nogil=True)
def _match(table, at, n, probs):
    """Probabilities in proportion to the positive entries (uniform if there are none)."""
    total = np.float32(0)
    for a in range(n):
        x = table[at + a]
        probs[a] = x if x > 0 else np.float32(0)
        total += probs[a]
    for a in range(n):
        probs[a] = probs[a] / total if total > 0 else np.float32(1.0) / np.float32(n)


@njit(nogil=True)
def _walk(i, p, player, street, live, paid, won, start, count, child, offset, regrets, sums, rivals, bucket, strength,
          work, depth):
    """Value of node ``i`` for ``p``, who tries every action; the others sample from their strategy.

    ``rivals`` is the table the others play: the regrets themselves in self-play, a fixed strategy when training
    an attacker, whose ``sums`` are empty (against fixed opponents the regrets alone find the best response).
    ``work[depth]`` holds this node's probabilities and values (allocating them here would dominate the cost)."""
    if not (live[i] >> p) & 1:
        return -paid[i, p]
    q = player[i]
    while q >= 0 and q != p:  # opponents, one sampled action each
        n = count[i]
        at = offset[i] + np.int64(bucket[street[i], q]) * n
        probs = work[depth, 0]
        _match(rivals, at, n, probs)
        x, chosen = np.random.random(), n - 1
        if len(sums):
            for a in range(n):
                sums[at + a] += probs[a]
        for a in range(n):
            x -= probs[a]
            if x < 0:
                chosen = a
                break
        i = child[start[i] + chosen]
        q = player[i]
    if q < 0:
        return _payoff(q, live[i], won[i], paid[i], strength, p)
    n = count[i]
    at = offset[i] + np.int64(bucket[street[i], q]) * n
    probs, values = work[depth, 0], work[depth, 1]
    _match(regrets, at, n, probs)
    mean = np.float32(0)
    for a in range(n):
        values[a] = _walk(child[start[i] + a], p, player, street, live, paid, won, start, count, child, offset,
                          regrets, sums, rivals, bucket, strength, work, depth + 1)
        mean += probs[a] * values[a]
    for a in range(n):
        regrets[at + a] += values[a] - mean
    return mean


@njit(nogil=True)
def _train(seed, deals, seats, player, street, live, paid, won, start, count, child, offset, regrets, sums, rivals,
           cards, flop, pre_b, flop_b, turn_b, river_b):
    np.random.seed(seed)
    N = paid.shape[1]
    bucket, strength = np.empty((4, N), np.uint8), np.empty(N, np.int64)
    work = np.empty((64, 2, 4), np.float32)
    for _ in range(deals):
        _deal(cards, flop, pre_b, flop_b, turn_b, river_b, bucket, strength)
        for p in seats:
            _walk(0, p, player, street, live, paid, won, start, count, child, offset, regrets, sums, rivals,
                  bucket, strength, work, 0)


@njit(cache=True, nogil=True)
def _play(seed, deals, player, street, live, paid, won, start, count, child, offsets, tables, cards, flop,
          pre_b, flop_b, turn_b, river_b):
    """Average result per deal of each seat when seat ``p`` plays ``tables[p]`` (sampled actions), and its spread."""
    np.random.seed(seed)
    N = paid.shape[1]
    bucket, strength = np.empty((4, N), np.uint8), np.empty(N, np.int64)
    total, square = np.zeros(N), np.zeros(N)
    probs = np.empty(4, np.float32)
    for _ in range(deals):
        _deal(cards, flop, pre_b, flop_b, turn_b, river_b, bucket, strength)
        i = 0
        while player[i] >= 0:
            q, n = player[i], count[i]
            _match(tables[q], offsets[i] + np.int64(bucket[street[i], q]) * n, n, probs)
            x, chosen = np.random.random(), n - 1
            for a in range(n):
                x -= probs[a]
                if x < 0:
                    chosen = a
                    break
            i = child[start[i] + chosen]
        for p in range(N):
            v = _payoff(player[i], live[i], won[i], paid[i], strength, p) if (live[i] >> p) & 1 else -paid[i, p]
            total[p] += v
            square[p] += v * v
    return total, square


class Trainer:
    def __init__(self, spec: GameSpec, boards: Boards | None, seed: int = 0, buckets: int = ab.RIVER_BUCKETS) -> None:
        self.spec, self.boards, self.seed = spec, boards, seed
        self.tree = Tree.build(spec)
        self.won = self.tree.won(spec)
        self.buckets = ab.bucket_sizes(buckets)
        self.offset, self.entries = self.tree.offsets(self.buckets)
        self.regrets = np.zeros(self.entries, np.float32)
        self.sums = np.zeros(self.entries, np.float32)
        self.batches = self.deals = 0

    def _tree(self) -> tuple:
        t = self.tree
        return t.player, t.street, t.live, t.paid, self.won, t.start, t.count, t.child

    def _cards(self) -> tuple:
        b = self.boards
        return b.cards, b.flop, ab.preflop_buckets(), b.flop_buckets, b.turn_buckets, b.river_buckets

    def _rivals(self) -> np.ndarray:
        return self.regrets

    def batch(self, deals: int, threads: int) -> None:
        """``deals`` deals, then the discount that makes later batches count linearly more."""
        self.batches += 1
        seats = np.array(self.spec.seats, np.int64)
        share = deals // threads

        def work(k):
            _train(self.seed * 1_000_003 + self.batches * 1009 + k, share, seats, *self._tree(), self.offset,
                   self.regrets, self.sums, self._rivals(), *self._cards())

        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(work, range(threads)))
        self.deals += share * threads
        keep = np.float32(self.batches / (self.batches + 1))
        self.regrets *= keep
        self.sums *= keep

    def play(self, tables: list[np.ndarray], deals: int, threads: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """Mean result of each seat in big blinds a deal and its 95% error, seat ``p`` playing ``tables[p]``."""
        share = deals // threads
        stacked = tuple(tables)

        def work(k):
            return _play(seed * 7919 + k, share, *self._tree(), self.offset, stacked, *self._cards())

        with ThreadPoolExecutor(threads) as pool:
            parts = list(pool.map(work, range(threads)))
        n = share * threads
        mean = sum(x[0] for x in parts) / n
        return mean, 1.96 * np.sqrt(np.maximum(sum(x[1] for x in parts) / n - mean ** 2, 0) / n)

    def _result(self) -> np.ndarray:
        """The table that holds the finished strategy."""
        return self.sums

    def strategy(self, node: int) -> np.ndarray:
        """Finished strategy at a node, ``(buckets, actions)``."""
        return average(self._result(), self.offset[node], self.buckets[self.tree.street[node]], self.tree.count[node])

    def save(self, path: Path) -> None:
        """The average strategy, one byte per probability."""
        out = np.empty(self.entries, np.uint8)
        _pack(self._result(), self.offset, np.array(self.buckets)[self.tree.street], self.tree.count, out)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, probs=out, spec=json.dumps(asdict(self.spec)), buckets=np.array(self.buckets),
                            deals=self.deals, **{k: getattr(self.tree, k) for k in Tree.FIELDS})


    def checkpoint(self, path: Path) -> None:
        """Everything needed to go on training later. Written beside the old file first, so a crash keeps that one."""
        temporary = path.with_suffix(".tmp.npz")
        np.savez(temporary, regrets=self.regrets, sums=self.sums, batches=self.batches, deals=self.deals,
                 spec=json.dumps(asdict(self.spec)))
        temporary.replace(path)

    def resume(self, path: Path) -> None:
        with np.load(path) as f:
            if GameSpec.load(str(f["spec"])) != self.spec or len(f["regrets"]) != self.entries:
                raise ValueError(f"{path} was trained on a different game")
            self.regrets, self.sums = f["regrets"], f["sums"]
            self.batches, self.deals = int(f["batches"]), int(f["deals"])


class Attacker(Trainer):
    """Best response to a finished blueprint, learned for all seats at once.

    Each seat trains against players who never deviate from the blueprint, so the seats
    do not affect each other. It starts out playing the blueprint itself (``prior`` big blinds of
    regret), but a few noisy deals outweigh that in rare spots, so a short run loses to the blueprint.
    ``start_from`` the blueprint's own checkpoint avoids most of it. ``floor`` is the player's
    ``min_probability``: the blueprint is attacked as it is played.
    """

    def __init__(self, path: str | Path, boards: Boards | None, seed: int = 0, floor: float = 0.04,
                 prior: float = 1.0) -> None:
        with np.load(path) as f:
            spec, target, buckets = GameSpec.load(str(f["spec"])), f["probs"], int(f["buckets"][3])
        super().__init__(spec, boards, seed, buckets)
        if len(target) != self.entries:
            raise ValueError(f"{path}: the strategy does not fit its tree")
        _drop_rare(target, self.offset, np.array(self.buckets)[self.tree.street], self.tree.count, floor)
        self.target, self.sums = target, np.empty(0, np.float32)
        np.multiply(target, np.float32(prior / 255), out=self.regrets)

    def start_from(self, checkpoint: Path, batches: int = 100) -> None:
        """Begin with the regrets of the blueprint's training, counted as this many batches: they already say
        what each action is worth against nearly the same opponents."""
        with np.load(checkpoint) as f:
            if len(f["regrets"]) != self.entries:
                raise ValueError(f"{checkpoint} was trained on a different game")
            self.batches = min(batches, int(f["batches"]))
            np.multiply(f["regrets"], np.float32(self.batches / int(f["batches"])), out=self.regrets)

    def _rivals(self) -> np.ndarray:
        return self.target

    def _result(self) -> np.ndarray:
        return self.regrets

    def winnings(self, deals: int, threads: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
        """What the attacker wins from each seat in big blinds a deal, and the 95% errors."""
        N = self.spec.places
        mean, error = np.zeros(N), np.zeros(N)
        target, mine = self.target.astype(np.float32), self.regrets
        for p in self.spec.seats:
            m, e = self.play([mine if q == p else target for q in range(N)], deals, threads, seed + p)
            mean[p], error[p] = m[p], e[p]
        return mean, error


@njit(cache=True)
def _drop_rare(table, offset, buckets, count, floor):
    for i in range(len(offset)):
        n = count[i]
        for b in range(buckets[i] if n else 0):
            at, total = offset[i] + b * n, 0
            for a in range(n):
                total += table[at + a]
            for a in range(n):
                if table[at + a] < floor * total:
                    table[at + a] = 0


@njit(cache=True)
def _pack(sums, offset, buckets, count, out):
    probs = np.empty(4, np.float32)
    for i in range(len(offset)):
        n = count[i]
        for b in range(buckets[i] if n else 0):
            at = offset[i] + b * n
            _match(sums, at, n, probs)
            for a in range(n):
                out[at + a] = int(probs[a] * 255 + 0.5)


def average(table: np.ndarray, at: int, buckets: int, actions: int) -> np.ndarray:
    x = np.maximum(table[at:at + buckets * actions].reshape(buckets, actions).astype(float), 0)
    total = x.sum(axis=1, keepdims=True)
    return np.where(total > 0, x / np.maximum(total, 1e-12), 1.0 / actions)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a six-handed blueprint by self-play.")
    parser.add_argument("--minutes", type=float, default=60)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--max-players", type=int, default=3)
    parser.add_argument("--seats", type=int, default=6, choices=range(6, 10), help="the biggest table it is for")
    parser.add_argument("--stack", type=float, default=100, help="depth in big blinds")
    parser.add_argument("--preflop-raises", type=int, default=4, help="the last one is all-in; deep stacks need more")
    parser.add_argument("--batch", type=int, default=2_000_000)
    parser.add_argument("--flops", type=int, default=1500)
    parser.add_argument("--runouts", type=int, default=20)
    parser.add_argument("--buckets", type=int, default=ab.RIVER_BUCKETS, help="groups of hands on every street after the flop")
    parser.add_argument("--rake", type=float, default=0.0, help="the house's share of a pot that saw a flop")
    parser.add_argument("--rake-cap", type=float, help="the most it takes from one pot, in big blinds")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attack", type=Path, help="train a best response to this blueprint instead")
    parser.add_argument("--start", type=Path, help="with --attack: the checkpoint of the blueprint's training")
    parser.add_argument("--checkpoint", type=Path, help="keep the training state here and continue from it if it exists")
    args = parser.parse_args()
    t = time.time()
    trainer = Attacker(args.attack, None) if args.attack else Trainer(
        GameSpec(stack=args.stack, max_players=args.max_players, seats=tuple(range(args.seats)), preflop_raises=args.preflop_raises,
                 rake=args.rake, rake_cap=args.rake_cap), None, buckets=args.buckets)
    if args.checkpoint and args.checkpoint.exists():
        trainer.resume(args.checkpoint)
    elif args.attack and args.start:
        trainer.start_from(args.start)
    trainer.boards = Boards.sample(args.flops, args.runouts, seed=5 + trainer.batches, buckets=trainer.buckets[3])  # new every session
    print(f"{len(trainer.tree.player):,} nodes, {trainer.entries:,} entries, set up in {time.time() - t:.0f}s", flush=True)

    def store() -> None:
        trainer.save(args.out)
        if args.checkpoint:
            trainer.checkpoint(args.checkpoint)

    begin, saved = time.time(), time.time()
    while time.time() - begin < 60 * args.minutes:
        trainer.batch(args.batch, args.threads)
        if trainer.batches % 10 == 1:
            opens = trainer.strategy(0) @ np.eye(trainer.tree.count[0])
            combos = np.bincount(ab.preflop_buckets())
            print(f"{(time.time() - begin) / 60:.0f} min, {trainer.deals / 1e6:.0f}M deals, first to act fold/limp/raise "
                  f"{np.round(100 * combos @ opens / combos.sum(), 1)}", flush=True)
        if time.time() - saved > 1200:
            store()
            saved = time.time()
    store()
    print(f"saved {args.out} after {trainer.deals / 1e6:.0f}M deals", flush=True)


if __name__ == "__main__":
    main()
