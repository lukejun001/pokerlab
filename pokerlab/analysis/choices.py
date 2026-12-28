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
  many), the hand is checked down after a guess at who folds: whoever holds one of
  the weakest hands, as many of them as the size of the bet asks for.

Two players are taken for the button and the big blind at a table where everybody
else has folded. ``deal_luck`` also takes out the luck of their hole cards, for matches
that do not play every deal from both sides.

Real pots differ a little from the tree's, so its values are kept as shares of the pot.
"""

from __future__ import annotations

import math
import random
from dataclasses import replace
from functools import lru_cache
from itertools import combinations
from types import SimpleNamespace

import numpy as np
from numba import njit

from pokerlab.agents.preflop import preflop_percentile
from pokerlab.engine.actions import ActionType, Odds
from pokerlab.engine.game import HandResult
from pokerlab.engine.observations import ActionRecord, Street
from pokerlab.solver import abstraction as ab
from pokerlab.solver.blueprint import FOLD, FOLDED_OUT
from pokerlab.solver.compiled import strengths
from pokerlab.solver.preflop import class_equity, pair_counts
from pokerlab.solver.ranges import _CARD1, _CARD2, combo_index
from pokerlab.strategies.blueprint import Blueprint, Line, library, load_blueprint

RAISES = (ActionType.BET, ActionType.RAISE)
BOARDS = 1500  # sampled boards for equity before the flop
FLOP_WEIGHT = 2.3  # a flop that helps also wins later bets; fitted on 1,600 hands (any fixed number is unbiased)
RIVERS = 6  # sampled rivers for each turn, for values on the flop
SAME_POT = 1.6  # the stored tree's pot may be this many times bigger or smaller than the real one
RARE = 0.04  # ``BlueprintStrategy`` leaves out actions the stored strategy plays less often than this
FOLD_WIDTH = 0.15  # how blurred the guess at who folds is; used only outside the stored tree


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
def _follow(root, nodes, slot, player, street, live, paid, start, count, child, offset, probs, bucket, strength, shares):
    """What each place gets of the pot, on average, at every one of ``nodes`` (chips still to be put in included, as
    shares of the pot now). ``slot[i - root]`` is where node ``i`` is among them.

    ``bucket`` is ``(boards, streets, places)`` and ``strength`` ``(boards, places)``. With ``shares`` (one row for
    each set of live places) a hand ends when the flop comes, and is worth those."""
    size, ahead = len(nodes), len(shares) > 0
    total, value = np.zeros((size, 6)), np.empty((size, 6))
    for b in range(len(bucket)):
        for x in range(size - 1, -1, -1):
            i = nodes[x]
            q = player[i]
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
                        value[x] += w / played * value[slot[child[start[i] + a] - root]]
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
            pot += paid[nodes[x], p]
        for p in range(6):
            total[x, p] = (total[x, p] / len(bucket) + paid[nodes[x], p]) / pot
    return total


@lru_cache(maxsize=6)
def _stored(depth: float) -> tuple[Blueprint, np.ndarray, np.ndarray, np.ndarray]:
    """A stored strategy, where each part of its tree ends, and the nodes up to the flop with their slots."""
    blueprint = load_blueprint(library()[depth])
    tree = blueprint.tree
    first = np.zeros(len(tree.player), bool)
    first[0] = True
    parent = np.repeat(np.arange(len(tree.count)), tree.count)
    first[tree.child] = tree.street[parent] == 0
    slot = np.cumsum(first) - 1
    return blueprint, _last(tree.start, tree.count, tree.child), np.flatnonzero(first), slot


def _nearest_depth(stack_bb: float) -> float:
    return min(library(), key=lambda d: abs(math.log(d / stack_bb)))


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
        if 2 <= n <= 6:
            self.depth = sorted(self.stacks)[-2]  # the most the deepest player can lose
            self.blueprint, self.last, self.first, self.slot = _stored(_nearest_depth(self.depth / big_blind))
            table = SimpleNamespace(stacks=(0,) * (max(self.seats) + 1), seat_positions=result.positions,
                                    button_seat=result.button_seat, big_blind=big_blind,
                                    game=SimpleNamespace(small_blind=small_blind))
            if n == 2:  # button, a small blind who folds, big blind
                table.stacks, table.seat_positions, table.button_seat = (0,) * 3, {0: "BTN", 1: "SB", 2: "BB"}, 0
            self.seen = lambda history: SimpleNamespace(**vars(table), history=history)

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
        """The same, but those who face a bet may fold: the more likely, the weaker the hand and the bigger the bet.

        A bet of ``b`` into a pot of ``p`` needs folds from ``b / (p + b)`` of the hands to pay for a bluff, and
        balanced players fold that many."""
        level = max(paid[i] for i in live)
        facing = [i for i in live if paid[i] < min(level, self.stacks[i])]
        if not facing:
            return self.checked_down(known, paid, live)
        called = [min(level, self.stacks[i]) if i in facing else p for i, p in enumerate(paid)]
        folds = []
        for i in facing:
            bet = called[i] - paid[i]
            weak = bet / sum(paid) - self._strength(known, i)
            folds.append(1 / (1 + math.exp(-weak / FOLD_WIDTH)))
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

    def _strength(self, known: int, i: int) -> float:
        """Roughly the share of hands that player ``i``'s beats, from 0 to 1."""
        if known == 0:
            return 1 - preflop_percentile(tuple(self.holes[i].tolist()))
        flop, turn, river = self._bucket_tables()
        board = self.result.board
        bucket = (flop, turn[board[3]] if known > 3 else None, river[board[3], board[4]] if known > 4 else None)[known - 3]
        return float(bucket[i]) / (ab.RIVER_BUCKETS - 1)

    # --- the stored strategy -----------------------------------------------------------

    def _bucket_tables(self):
        if self._buckets is None:
            hands, centres = np.array([combo_index(h) for h in self.holes.tolist()]), ab.load_centres()
            self._buckets = _hand_buckets(hands, np.array(self.result.board[:3], np.int64), ab.EDGES, centres[3],
                                          centres[4], _CARD1, _CARD2)
        return self._buckets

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
                on_flop, on_turn, on_river = self._bucket_tables()
                runouts = self._runouts(street)
                turn, river = np.array(runouts).T
                bucket = np.zeros((len(runouts), 4, 6), np.uint8)
                bucket[:, 1, places] = on_flop
                bucket[:, 2, places] = on_turn[turn]
                bucket[:, 3, places] = on_river[turn, river]
                strength = np.full((len(runouts), 6), -1, np.int64)
                boards = np.array([[*self.result.board[:3], *r] for r in runouts], np.int64)
                strength[:, places] = strengths(self.holes[:, 0], self.holes[:, 1], boards)
            nodes = np.arange(root, self.last[root]) if street else self.first
            slot = np.arange(len(nodes)) if street else self.slot
            self._values[key] = _follow(root, nodes, slot, tree.player, tree.street, tree.live, tree.paid,
                                        tree.start, tree.count, tree.child, self.blueprint.offset,
                                        self.blueprint.probs, bucket, strength, shares)
        return self._values[key]

    def followed(self, street: int, history: tuple[ActionRecord, ...], paid: list[float]) -> np.ndarray | None:
        """Average result per player after ``history`` with the cards of ``street`` out, if the stored strategy
        plays on; None if its tree has nothing like this hand."""
        if self.blueprint is None:
            return None
        if len(self.seats) == 2 and history:
            as_seat = {self.seats[0]: 2, self.seats[1]: 0}
            history = tuple(replace(a, seat=as_seat[a.seat]) for a in history)
            history = (history[0], ActionRecord(1, Street.PREFLOP, ActionType.FOLD, 0), *history[1:])
        line = Line(self.blueprint, self.seen(history))
        tree = self.blueprint.tree
        if line.broken or line.extra or (street > 0 and tree.street[line.node] == 0):
            return None
        # An unusual size counts as the nearest one, as long as that leaves about the same pot and stacks.
        there, whole = tree.paid[line.node], self.blueprint.spec["stack"]
        if (there.max() >= whole) != (max(paid) >= sorted(self.stacks)[-2]):
            return None
        if not 1 / SAME_POT < (sum(paid) / self.depth) / (float(there.sum()) / whole) < SAME_POT:
            return None
        root = 0 if street == 0 else next((n for n, _ in line.path if tree.street[n] == street), line.node)
        places = [line.place[s] for s in self.seats] if len(self.seats) > 2 else [line.place[2], line.place[0]]
        at = self.slot[line.node] if street == 0 else line.node - root
        share = self._tree_values(street, root, places)[at][places]
        return share * sum(paid) - np.array(paid)


@lru_cache(maxsize=6)
def _deal_values(depth: float) -> np.ndarray:
    """Big blinds the button wins from the big blind, on average, for each pair of hands (169 classes each)."""
    blueprint = _stored(depth)[0]
    tree, equity = blueprint.tree, class_equity()

    def value(node: int) -> np.ndarray | float:
        button, blind = float(tree.paid[node, 3]), float(tree.paid[node, 5])
        player = tree.player[node]
        if player == FOLDED_OUT:
            return blind if tree.live[node] == 1 << 3 else -max(button, 0.5)  # with two players it posts the small blind
        if player < 0 or tree.street[node] > 0:
            return equity * (button + blind) - button
        if player == 4 or player < 3:  # the small blind and the seats before the button are not there
            return value(int(tree.child[blueprint.edge(node, FOLD)]))
        chances = blueprint.strategy(node)
        chances = np.where(chances < RARE, 0, chances)
        chances /= chances.sum(axis=1, keepdims=True)
        parts = [value(int(tree.child[k])) for k in blueprint.edges(node)]
        return sum((p[:, None] if player == 3 else p[None, :]) * v for p, v in zip(chances.T, parts))

    return value(0)


def deal_luck(result: HandResult, big_blind: int) -> dict[int, float]:
    """Two players: chips each owes to the hole cards they were dealt, compared with every deal they could get."""
    blind, button = result.seats
    values = _deal_values(_nearest_depth(min(result.starting_stacks.values()) / big_blind))
    counts, classes = pair_counts(), ab.preflop_buckets()
    mine, theirs = (classes[combo_index(result.hole_cards[s])] for s in (button, blind))
    luck = float(values[mine, theirs] - (counts * values).sum() / counts.sum()) * big_blind
    return {button: luck, blind: -luck}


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
                now, left = after(i, kind, amount)
                record = ActionRecord(a.seat, a.street, kind, amount if kind in RAISES else int(now[i] - paid[i]),
                                      now[i] >= hand.stacks[i])
                value = hand.followed(street, (*history[:k], record), now)
                values[kind, amount] = hand.guessed(known(street), now, left) if value is None else value
            luck[1, street] += values[did] - sum(p * values[key] for key, p in options.items())
        paid, live = after(i, a.type, a.amount)
    if len(live) > 1:
        deal(len(history), 3)
    return luck
