"""Preflop, solved at the table with the real bet sizes and stacks.

The blueprint knows one or two raise sizes and equal stacks. Reading a 100bb
shove as its 2.5bb open would be a disaster, so when someone raises to a size
the blueprint has nothing close to, the hand is solved again from just before
that raise: everyone keeps the range they had there, the raiser either folds or
makes the raise it made, and the rest of the betting uses the real amounts and
each player's own stack. This is how Pluribus treats bets it did not plan for.

To keep it to about a second, decisions already made only branch into short
side lines, and the players behind us get one raise size and do not call after
another caller. Values at the end of
the betting are as in ``solver.ring``: all-in equity, or for heads-up flops
equity times the realization factors measured heads-up, chosen by the ratio of
stack to pot. Side pots are ignored when three or more players are all-in for
different amounts. A table's rake (``Hand.rake``) comes off every pot that sees a flop.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from pokerlab.solver.preflop import class_equity, measured_realization, pair_counts
from pokerlab.solver.ring import K, N, POSTFLOP_ORDER, RingNode, RingSolver
from pokerlab.solver.street import NO_RAKE, Rake

FOLD, CALL, RAISE = "fold", "call", "raise"  # "call" includes checking


@dataclass(frozen=True)
class Hand:
    """What has happened preflop, in big blinds. Places are 0..5 for UTG HJ CO BTN SB BB."""

    stacks: tuple[float, ...]  # at the start of the hand; 0 for a place nobody sits in
    history: tuple[tuple[int, str, float], ...]  # (place, fold/call/raise, total bet after it)
    root: int  # index in ``history`` of the raise the solve starts from
    blinds: tuple[float, float] = (0.5, 1.0)
    rake: Rake = NO_RAKE  # its cap in big blinds too


@dataclass
class _State:
    bets: tuple[float, ...]
    live: frozenset[int]
    acted: frozenset[int]
    raises: int = 0
    callers: int = 0
    involved: frozenset[int] = field(default_factory=frozenset)

    def after(self, p: int, kind: str, to: float) -> "_State":
        bets = self.bets[:p] + (to,) + self.bets[p + 1:]
        if kind == FOLD:
            return _State(self.bets, self.live - {p}, self.acted, self.raises, self.callers, self.involved)
        if kind == CALL:
            return _State(bets, self.live, self.acted | {p}, self.raises, self.callers + 1, self.involved | {p})
        return _State(bets, self.live, frozenset({p}), self.raises + 1, 0, self.involved | {p})


def build_line(hand: Hand, commit: float = 0.45) -> tuple[list[RingNode], list[int], list[int]]:
    """The tree from ``hand.root`` on, the nodes the real hand went through, and the actions it took there."""
    nodes: list[RingNode] = []
    path, taken = [0], []
    stacks = hand.stacks

    def start() -> _State:
        bets = tuple(min(s, b) for s, b in zip(stacks, (0, 0, 0, 0) + tuple(hand.blinds)))
        s = _State(bets, frozenset(p for p in range(N) if stacks[p] > 0), frozenset())
        for p, kind, to in hand.history[:hand.root]:
            s = s.after(p, kind, to)
        return s

    def next_player(s: _State, last: int) -> int | None:
        if len(s.live) == 1:
            return None
        level = max(s.bets)
        able = [p for p in s.live if s.bets[p] < stacks[p] - 1e-9]
        for k in range(1, N + 1):
            p = (last + k) % N
            if p in able and p not in s.acted:
                if len(able) == 1 and s.bets[p] >= level - 1e-9:
                    return None  # nobody left to bet against
                return p
        return None

    def raise_size(s: _State, p: int) -> float:
        level = max(s.bets)
        if s.raises == 0:
            to = level * 2.5 + s.callers
        elif s.raises == 1:
            to = level * (4.0 if p >= 4 else 3.0) + s.callers * level
        else:
            to = level * 2.3
        deepest = max(stacks[q] for q in s.live if q != p)  # more than this cannot be called
        cap = min(stacks[p], max(deepest, level))
        return cap if to > commit * cap else to

    def add(me: int, name: str, to: float, child: int) -> None:
        nodes[me].actions.append(name)
        nodes[me].amounts.append(to)
        nodes[me].children.append(child)

    def terminal(s: _State) -> int:
        top = sorted((s.bets[p] for p in s.live), reverse=True)
        limit = top[1] if len(top) > 1 else top[0]
        bets = tuple(min(b, limit) if p in s.live and len(top) > 1 else b for p, b in enumerate(s.bets))
        behind = sorted((stacks[p] - bets[p] for p in s.live), reverse=True)
        nodes.append(RingNode(-1, bets, tuple(p in s.live for p in range(N)), s.raises,
                              all_in=len(behind) > 1 and behind[1] <= 1e-6))
        return len(nodes) - 1

    def expand(s: _State, last: int, k: int | None, depth: int) -> int:
        """``k``: position in the history while still on it. ``depth``: raises still allowed off it (-1: only one call)."""
        p = next_player(s, last)
        on = k is not None and k < len(hand.history)
        if p is None:
            if on:
                raise ValueError("the hand goes on after the betting is over")
            return terminal(s)
        if on and hand.history[k][0] != p:
            raise ValueError("out of turn")
        level = max(s.bets)
        to_call = level > s.bets[p] + 1e-9
        ours = k is not None and not on
        closed = depth < 0 and not on
        if closed and s.callers and p not in s.involved:  # one caller is enough in a side line
            return expand(s.after(p, FOLD, 0.0), p, None, depth)
        me = len(nodes)
        nodes.append(RingNode(p, s.bets, tuple(q in s.live for q in range(N)), s.raises))
        real = hand.history[k] if on else None

        def go(name: str, to: float) -> None:
            kind = RAISE if name == "allin" else name
            same = on and real[1] == kind and (kind != RAISE or abs(real[2] - to) < 1e-9)
            if same:
                taken.append(len(nodes[me].actions))
                path.append(len(nodes))
                child = expand(s.after(p, kind, to), p, k + 1, depth)
            else:
                child = expand(s.after(p, kind, to), p, None, 0 if ours else depth - (kind == RAISE and not on) if not on else -1)
            add(me, name, to, child)

        if to_call:
            go(FOLD, s.bets[p])
        call_to = min(level, stacks[p])
        can_call = s.callers < 1 or p in s.involved or ours or not to_call or (on and real[1] == CALL)
        if on and k == hand.root:
            can_call = not to_call  # the raiser raises or gives up
        if can_call:
            go(CALL, call_to)
        rivals = [q for q in s.live if q != p and stacks[q] > level + 1e-9]
        if on and real[1] == RAISE:
            go(RAISE, real[2])
        elif not closed and stacks[p] > level + 1e-9 and rivals:
            size = raise_size(s, p)
            cap = min(stacks[p], max(stacks[q] for q in s.live if q != p))
            if size > level + 1e-9:
                go("allin" if size >= cap - 1e-9 else RAISE, size)
            if ours and size < cap - 1e-9:
                go("allin", cap)
        return me

    root_state = start()
    first = hand.history[hand.root][0]
    expand(root_state, (first - 1) % N, hand.root, 0)
    return nodes, path, taken


@lru_cache(maxsize=1)
def _measured() -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Realization factors ``(log stack-to-pot ratio, first to act, last to act)`` measured heads-up."""
    out = []
    for stack in (100, 200):
        for line, factors in (measured_realization(stack) or {}).items():
            raises = [float(x.split(":")[1]) / 100 for x in line.split(",") if x.startswith("raise:")]
            if raises and isinstance(factors, dict) and line.startswith("raise"):  # the button raised first
                out.append((float(np.log((stack - raises[-1]) / (2 * raises[-1]))), np.asarray(factors["bb"], float),
                            np.asarray(factors["sb"], float)))
    return sorted(out, key=lambda x: x[0])


def realization(ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """Factors for a flop with this ratio of stack to pot; they fade to 1 (plain equity) as it goes to 0."""
    data = _measured()
    if not data or ratio <= 0:
        return np.ones(K), np.ones(K)
    x = np.log(ratio)
    if x <= data[0][0]:
        w = ratio / np.exp(data[0][0])
        return tuple(1 + w * (f - 1) for f in data[0][1:])
    for (a, oop_a, ip_a), (b, oop_b, ip_b) in zip(data, data[1:]):
        if x <= b:
            t = (x - a) / max(b - a, 1e-9)
            return (1 - t) * oop_a + t * oop_b, (1 - t) * ip_a + t * ip_b
    return data[-1][1:]


class LineSolver(RingSolver):
    """``RingSolver`` on one hand's tree, with the ranges players already have."""

    def __init__(self, hand: Hand, ranges: np.ndarray) -> None:
        nodes, self.path, self.taken = build_line(hand)
        self.stack, self.ranges = max(hand.stacks), np.asarray(ranges, np.float32)
        group, shares = [], {}
        for n in nodes:
            key = -1
            if n.player < 0 and not n.all_in and sum(n.live) == 2:
                two = [p for p in POSTFLOP_ORDER if n.live[p]]
                ratio = min(hand.stacks[p] - n.bets[p] for p in two) / sum(n.bets)
                key = round(4 * float(np.log(max(ratio, 0.05))))
                shares.setdefault(key, len(shares))
            group.append(shares.get(key, -1))
        self._setup(nodes, group, self.ranges)
        flop = self.live.sum(axis=1) > 1  # no flop, no drop; ``build_line`` has given uncalled chips back
        self.won = np.where(flop, hand.rake.left(self.won.astype(float)), self.won).astype(np.float32)
        e, counts = class_equity(), pair_counts()
        self.share = np.empty((max(len(shares), 1), 2, K, K), np.float32)
        for key, g in shares.items():
            oop, ip = realization(float(np.exp(key / 4)))
            win = e * oop[:, None]
            s = win / np.maximum(win + (1 - e) * ip[None, :], 1e-12)
            self.share[g, 0], self.share[g, 1] = counts * s, (counts * (1 - s)).T


@dataclass
class Plan:
    """A solved hand: what to do now, and everyone's range."""

    actions: list[str]  # ours; empty if the preflop betting is over
    amounts: list[float]
    strategy: np.ndarray  # (actions, classes)
    ranges: np.ndarray  # (places, classes), given all actions so far


def resolve(hand: Hand, ranges: np.ndarray, iterations: int | None = None) -> Plan:
    """``ranges``: (places, classes), the chance that each player arrives at ``hand.root`` with each hand."""
    ranges = np.maximum(ranges, 1e-3)  # a hand we did not expect ourselves to hold still needs a strategy
    solver = LineSolver(hand, ranges)
    solver.iterate(iterations or (200 if len(solver.nodes) < 150 else 100))
    sigma = solver.strategy()
    now = np.array(ranges, float)
    for node, action in zip(solver.path, solver.taken):
        now[solver.nodes[node].player] *= sigma[solver.row[node] + action]
    last = solver.nodes[solver.path[-1]]
    rows = slice(solver.row[solver.path[-1]], solver.row[solver.path[-1]] + len(last.actions))
    return Plan(list(last.actions), list(last.amounts), sigma[rows].copy(), now)
