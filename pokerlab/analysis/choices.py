"""Luck correction for everybody's choices as well as the board (full AIVAT).

Burch et al., "AIVAT: A New Variance Reduction Technique for Agent Evaluation in
Imperfect Information Games", 2018. Bots choose at random between actions, so part
of a result is which ones they happened to pick. When a player's odds are known
(``Action.odds``), that part can be taken out: the value of what it did, minus the
average value of what it could have done, weighted by its own odds. That difference
is zero on average whatever the values are, so the result stays unbiased. Better
values only make it less noisy. Wrong odds would make it wrong.

The values are all-seeing: what each player would win on average with everyone's
cards face up, if the hand went on as the stored six-handed strategy
(``solver.blueprint``) plays it.

* From the flop on they are exact for that strategy, up to a sample of turns and
  rivers on the flop: every later choice in its tree is followed with everybody's
  actual cards.
* Before the flop its preflop choices are followed, and a flop is worth each
  player's equity.
* Where its tree does not fit the hand (more players than it allows, one raise too
  many), an equity estimate with a guess at who folds takes over.

Real pots differ a little from the tree's, so its values are kept as shares of the pot.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace

import numpy as np
from numba import njit

from pokerlab.engine.actions import ActionType, Odds
from pokerlab.engine.game import HandResult
from pokerlab.engine.observations import ActionRecord
from pokerlab.solver import abstraction as ab
from pokerlab.solver.compiled import strengths
from pokerlab.solver.ranges import _CARD1, _CARD2, combo_index
from pokerlab.strategies.blueprint import Blueprint, Line, library, load_blueprint

RAISES = (ActionType.BET, ActionType.RAISE)
BOARDS = 1500  # sampled boards for equity before the flop
FLOP_WEIGHT = 2.3  # a flop that helps also wins later bets; fitted on 1,600 hands (any fixed number is unbiased)
RIVERS = 6  # sampled rivers for each turn, for values on the flop
RARE = 0.04  # ``BlueprintStrategy`` leaves out actions the stored strategy plays less often than this
FOLD_SLOPE, FOLD_SHIFT = 3.0, 0.5  # the guess at who folds, used only outside the stored tree


@njit(cache=True)
def _hand_buckets(hands, flop, edges, flop_centres, turn_centres, c1, c2):
    """Every hand's bucket on this flop, on each turn and on each river (255 where a card is taken)."""
    n, e = len(hands), len(edges)
    on_flop, flop_count = np.zeros((n, e), np.float32), np.zeros(n, np.float32)
    on_turn, turn_count = np.zeros((52, n, e), np.float32), np.zeros((52, n), np.float32)
    turn, river = np.full((52, n), 255, np.uint8), np.full((52, 52, n), 255, np.uint8)
    share, board = np.empty(len(c1), np.float32), np.empty(5, np.int64)
    board[:3] = flop
    for a in range(52):
        for b in range(a + 1, 52):
            if a in flop or b in flop:
                continue
            board[3], board[4] = a, b
            ab._shares(c1, c2, board, share)
            for h in range(n):
                s = share[hands[h]]
                if s < 0:
                    continue
                river[a, b, h] = river[b, a, h] = ab.river_bucket(s, ab.RIVER_BUCKETS)
                flop_count[h] += 1
                turn_count[a, h] += 1
                turn_count[b, h] += 1
                for k in range(e):
                    if s < edges[k]:
                        break
                    on_flop[h, k] += 1
                    on_turn[a, h, k] += 1
                    on_turn[b, h, k] += 1
    first = np.empty(n, np.uint8)
    for h in range(n):
        first[h] = ab._nearest(on_flop[h] / flop_count[h], flop_centres)
        for a in range(52):
            if turn_count[a, h]:
                turn[a, h] = ab._nearest(on_turn[a, h] / turn_count[a, h], turn_centres)
    return first, turn, river


@njit(cache=True)
def _last(start, count, child):
    """One past the last node below each node (nodes are numbered depth first)."""
    out = np.arange(1, len(start) + 1)
    for i in range(len(start) - 1, -1, -1):
        for k in range(start[i], start[i] + count[i]):
            out[i] = max(out[i], out[child[k]])
    return out


@njit(cache=True)
def _follow(root, end, player, street, live, paid, start, count, child, offset, probs, bucket, strength, shares):
    """What each place gets of the pot, on average, at every node from ``root`` to ``end`` (chips still to be put
    in included, as shares of the pot now).

    ``bucket`` is ``(boards, streets, places)`` and ``strength`` ``(boards, places)``. With ``shares`` (one row for
    each set of live places) a hand ends when the flop comes, and is worth those."""
    size, ahead = end - root, len(shares) > 0
    total, value = np.zeros((size, 6)), np.empty((size, 6))
    for b in range(len(bucket)):
        for i in range(end - 1, root - 1, -1):
            x, q = i - root, player[i]
            if q >= 0 and not (ahead and street[i] > 0):
                n = count[i]
                at = offset[i] + np.int64(bucket[b, street[i], q]) * n
                mass = played = 0.0
                for a in range(n):
                    mass += probs[at + a]
                for a in range(n):
                    if probs[at + a] >= RARE * mass:
                        played += probs[at + a]
                value[x] = 0
                for a in range(n):
                    w = probs[at + a]
                    if w > 0 and w >= RARE * mass:
                        value[x] += w / played * value[child[start[i] + a] - root]
                continue
            pot = 0.0
            for p in range(6):
                pot += paid[i, p]
            best, winners = np.int64(-1), 0
            for p in range(6):
                if live[i] >> p & 1:
                    if q != -1 and strength[b, p] > best:
                        best, winners = strength[b, p], 1
                    elif q == -1 or strength[b, p] == best:  # -1: everybody else has folded
                        winners += 1
            for p in range(6):
                mine = live[i] >> p & 1
                if ahead and q != -1:
                    won = shares[live[i], p]
                else:
                    won = 1.0 / winners if mine and (q == -1 or strength[b, p] == best) else 0.0
                value[x, p] = won * pot - paid[i, p]
        total += value
    for x in range(size):
        pot = 0.0
        for p in range(6):
            pot += paid[root + x, p]
        for p in range(6):
            total[x, p] = (total[x, p] / len(bucket) + paid[root + x, p]) / pot
    return total


@lru_cache(maxsize=6)
def _stored(depth: float) -> tuple[Blueprint, np.ndarray]:
    blueprint = load_blueprint(library()[depth])
    tree = blueprint.tree
    return blueprint, _last(tree.start, tree.count, tree.child)


class _Hand:
    """One finished hand with everybody's cards face up. Players are numbered in the order of ``result.seats``."""

    def __init__(self, result: HandResult, small_blind: int, big_blind: int) -> None:
        self.result, self.seats = result, list(result.seats)
        n = len(self.seats)
        self.stacks = [float(result.starting_stacks[s]) for s in self.seats]
        self.blinds = [0.0] * n
        small, big = (1, 0) if n == 2 else (0, 1)
        self.blinds[small], self.blinds[big] = float(small_blind), float(big_blind)
        self.holes = np.array([result.hole_cards[s] for s in self.seats], np.int64)
        self.dead = set(self.holes.ravel().tolist())
        self._ranks: dict[int, np.ndarray] = {}
        self._shares: dict[tuple, tuple[float, ...]] = {}
        self._values: dict[tuple[int, int], np.ndarray] = {}
        self._buckets = None
        self.blueprint = None
        if 3 <= n <= 6:
            depth = sorted(self.stacks)[-2] / big_blind  # the most the deepest player can lose
            self.blueprint, self.last = _stored(min(library(), key=lambda d: abs(math.log(d / depth))))
            size = max(self.seats) + 1
            self.seen = lambda history: SimpleNamespace(
                stacks=(0,) * size, seat_positions=result.positions, button_seat=result.button_seat, history=history,
                game=SimpleNamespace(small_blind=small_blind), big_blind=big_blind)

    # --- equity ------------------------------------------------------------------------

    def _boards(self, known: int) -> np.ndarray:
        board = list(self.result.board[:known])
        live = [c for c in range(52) if c not in self.dead and c not in board]
        if known >= 3:
            more = combinations(live, 5 - known)
        else:
            rng = random.Random(f"luck-{self.result.hand_id}")
            more = (rng.sample(live, 5 - known) for _ in range(BOARDS))
        return np.array([[*board, *m] for m in more], np.int64)

    def shares(self, known: int, players: tuple[int, ...]) -> tuple[float, ...]:
        """Each player's average part of a pot between ``players``, with ``known`` board cards."""
        key = (known, players)
        if key not in self._shares:
            if known not in self._ranks:
                self._ranks[known] = strengths(self.holes[:, 0], self.holes[:, 1], self._boards(known)).T
            ranks = self._ranks[known][list(players)]
            best = ranks == ranks.max(axis=0)
            self._shares[key] = tuple((best / best.sum(axis=0)).mean(axis=1).tolist())
        return self._shares[key]

    def checked_down(self, known: int, paid: list[float], live: list[int]) -> np.ndarray:
        """Average result per player if nobody bets again, side pots included."""
        out, low = -np.array(paid), 0.0
        for top in sorted({paid[i] for i in live}):
            pot = sum(min(p, top) - min(p, low) for p in paid)
            players = tuple(i for i in live if paid[i] >= top)
            for i, share in zip(players, self.shares(known, players)):
                out[i] += share * pot
            low = top
        return out

    def guessed(self, known: int, paid: list[float], live: list[int]) -> np.ndarray:
        """The same, with those who face a bet folding more often the less it suits them."""
        level = max(paid[i] for i in live)
        facing = [i for i in live if paid[i] < min(level, self.stacks[i])]
        if not facing:
            return self.checked_down(known, paid, live)
        called = [min(level, self.stacks[i]) if i in facing else p for i, p in enumerate(paid)]
        equity, folds = dict(zip(live, self.shares(known, tuple(live)))), []
        for i in facing:
            edge = equity[i] - (called[i] - paid[i]) / sum(called)
            folds.append(1 / (1 + math.exp(FOLD_SLOPE * edge - FOLD_SHIFT)))
        total = np.zeros(len(paid))
        for who in range(1 << len(facing)):
            chance, now, left = 1.0, list(paid), list(live)
            for k, i in enumerate(facing):
                if who >> k & 1:
                    chance *= folds[k]
                    left.remove(i)
                else:
                    chance *= 1 - folds[k]
                    now[i] = called[i]
            total += chance * self.checked_down(known, now, left)
        return total

    # --- the stored strategy -----------------------------------------------------------

    def _runouts(self, street: int) -> list[tuple[int, int]]:
        board = self.result.board
        if street == 3:
            return [(board[3], board[4])]
        live = [c for c in range(52) if c not in self.dead and c not in board[: 2 + street]]
        if street == 2:
            return [(board[3], c) for c in live]
        rng = random.Random(f"runouts-{self.result.hand_id}")
        return [(turn, c) for turn in live for c in rng.sample([c for c in live if c != turn], RIVERS)]

    def _tree_values(self, street: int, root: int, places: list[int]) -> np.ndarray:
        """Everybody's part of the pot at each node below ``root``, where ``street`` starts."""
        key = (street, root)
        if key not in self._values:
            tree, hands = self.blueprint.tree, np.array([combo_index(h) for h in self.holes.tolist()])
            shares = np.zeros((0, 6))
            if street == 0:
                bucket, strength = np.zeros((1, 4, 6), np.uint8), np.zeros((1, 6), np.int64)
                bucket[0, 0, places] = ab.preflop_buckets()[hands]
                shares = np.zeros((64, 6))
                for size in range(2, len(places) + 1):
                    for players in combinations(range(len(places)), size):
                        if size <= self.blueprint.spec["max_players"]:
                            where = [places[i] for i in players]
                            shares[sum(1 << p for p in where), where] = self.shares(0, players)
            else:
                if self._buckets is None:
                    centres = ab.load_centres()
                    self._buckets = _hand_buckets(hands, np.array(self.result.board[:3], np.int64), ab.EDGES,
                                                  centres[3], centres[4], _CARD1, _CARD2)
                runouts = self._runouts(street)
                turn, river = np.array(runouts).T
                bucket = np.zeros((len(runouts), 4, 6), np.uint8)
                bucket[:, 1, places] = self._buckets[0]
                bucket[:, 2, places] = self._buckets[1][turn]
                bucket[:, 3, places] = self._buckets[2][turn, river]
                strength = np.full((len(runouts), 6), -1, np.int64)
                boards = np.array([[*self.result.board[:3], *r] for r in runouts], np.int64)
                strength[:, places] = strengths(self.holes[:, 0], self.holes[:, 1], boards)
            self._values[key] = _follow(root, self.last[root], tree.player, tree.street, tree.live, tree.paid,
                                        tree.start, tree.count, tree.child, self.blueprint.offset,
                                        self.blueprint.probs, bucket, strength, shares)
        return self._values[key]

    def followed(self, street: int, history: tuple[ActionRecord, ...], paid: list[float]) -> np.ndarray | None:
        """Average result per player after ``history`` with the cards of ``street`` out, if the stored strategy
        plays on; None if its tree has nothing like this hand."""
        if self.blueprint is None:
            return None
        line = Line(self.blueprint, self.seen(history))
        tree = self.blueprint.tree
        if line.broken or line.extra or line.odd or (street > 0 and tree.street[line.node] == 0):
            return None
        root = 0 if street == 0 else next((n for n, _ in line.path if tree.street[n] == street), line.node)
        places = [line.place[s] for s in self.seats]
        share = self._tree_values(street, root, places)[line.node - root][places]
        return share * sum(paid) - np.array(paid)


def choice_luck(result: HandResult, odds: list[Odds | None], small_blind: int, big_blind: int) -> dict[int, float]:
    """Chips of luck per seat, of the board and of everybody's known choices; subtract them from ``result.net``."""
    return dict(zip(result.seats, luck_terms(result, odds, small_blind, big_blind).sum(axis=(0, 1)).tolist()))


def luck_terms(result: HandResult, odds: list[Odds | None], small_blind: int, big_blind: int) -> np.ndarray:
    """Luck in chips, ``(2, streets, players)``: of the cards that opened each street, and of the choices on it."""
    hand = _Hand(result, small_blind, big_blind)
    history, seats = result.actions, hand.seats
    luck = np.zeros((2, 4, len(seats)))
    paid, before, live, street = list(hand.blinds), [0.0] * len(seats), list(range(len(seats))), 0

    def known(street: int) -> int:
        return 0 if street == 0 else 2 + street

    def deal(k: int, until: int) -> None:
        nonlocal street, before
        while street < until:
            if len(live) > 1:
                then = now = None
                if street > 0:  # both from the same source, or the difference would not be zero on average
                    then = hand.followed(street, history[:k], paid)
                    now = None if then is None else hand.followed(street + 1, history[:k], paid)
                if now is None:
                    then = hand.checked_down(known(street), paid, live)
                    now = hand.checked_down(known(street + 1), paid, live)
                betting = sum(paid[i] < hand.stacks[i] for i in live) > 1
                luck[0, street + 1] += (now - then) * (FLOP_WEIGHT if street == 0 and betting else 1.0)
            street, before = street + 1, list(paid)

    def after(i: int, kind: ActionType, amount: int | None) -> tuple[list[float], list[int]]:
        now, left = list(paid), live
        if kind is ActionType.FOLD:
            left = [j for j in live if j != i]
        elif kind is ActionType.CALL:
            now[i] = min(max(paid), hand.stacks[i])
        elif kind in RAISES:
            now[i] = before[i] + amount
        return now, left

    for k, (a, drawn) in enumerate(zip(history, odds)):
        deal(k, int(a.street))
        i, options = seats.index(a.seat), {}
        for option, p in drawn or ():
            key = option.type, option.amount if option.type in RAISES else None
            options[key] = options.get(key, 0.0) + p
        did = a.type, a.amount if a.type in RAISES else None
        if options and set(options) != {did}:
            values = {}
            for kind, amount in {**options, did: 0}:
                now, _ = after(i, kind, amount)
                record = ActionRecord(a.seat, a.street, kind, amount if kind in RAISES else int(now[i] - paid[i]),
                                      now[i] >= hand.stacks[i])
                values[kind, amount] = hand.followed(street, (*history[:k], record), now)
                if values[kind, amount] is None:
                    break
            if any(v is None for v in values.values()):
                values = {key: hand.guessed(known(street), *after(i, *key)) for key in {**options, did: 0}}
            luck[1, street] += values[did] - sum(p * values[key] for key, p in options.items())
        paid, live = after(i, a.type, a.amount)
    if len(live) > 1:
        deal(len(history), 3)
    return luck
