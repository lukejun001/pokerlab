"""Plays the six-handed blueprint (``solver.blueprint``) at tables of three to six players.

The real hand is followed through the blueprint's betting tree. Bets are
compared as fractions of the pot; a size the tree does not have becomes the
nearest one it has (by the pseudo-harmonic rule). Where the tree has nothing
similar (more players than it allows, or one raise too many) the hand is
played by ``EquityStrategy``, and ``stats`` counts why. Hands with stacks far
from the solved 100 big blinds are left to it altogether.

With ``search=true`` pots that are heads-up from the flop on are solved while
playing, by ``GTOStrategy``, from the ranges with which the blueprint brings
both players to the flop. ``solver`` passes options to that solver. With
``exploit=true`` that solver is ``ExploitStrategy``: it also leans toward each
opponent's observed tendencies, more so the longer it has watched them.

    blueprint?exploit=true
    blueprint?path=results/my_blueprint.npz
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerlab.agents.heuristics import all_in, bet_pot_fraction, check_or_call, check_or_fold
from pokerlab.engine.actions import Action, ActionType
from pokerlab.engine.observations import ActionRecord, Observation, Street
from pokerlab.solver.abstraction import board_buckets
from pokerlab.solver.blueprint import CALL, FOLD, RAISE, Tree
from pokerlab.solver.ranges import combo_index
from pokerlab.strategies.base import Strategy
from pokerlab.strategies.exploit import ExploitStrategy
from pokerlab.strategies.gto import GTOStrategy, pseudo_harmonic
from pokerlab.strategies.heuristic import EquityStrategy


class Blueprint:
    """A stored average strategy and its tree."""

    def __init__(self, path: str | Path) -> None:
        if not Path(path).exists():
            raise FileNotFoundError(f"no blueprint at {path}; train one with python -m pokerlab.solver.blueprint --out {path}")
        with np.load(path) as f:
            self.spec = json.loads(str(f["spec"]))
            self.buckets = tuple(int(x) for x in f["buckets"])
            self.deals = int(f["deals"])
            self.probs = f["probs"]
            self.tree = Tree(**{k: f[k] for k in Tree.FIELDS})
        self.offset, entries = self.tree.offsets(self.buckets)
        if entries != len(self.probs):
            raise ValueError(f"{path}: the strategy does not fit its tree")

    def edges(self, node: int) -> range:
        return range(self.tree.start[node], self.tree.start[node] + self.tree.count[node])

    def edge(self, node: int, action: int) -> int | None:
        return next((k for k in self.edges(node) if self.tree.action[k] == action), None)

    def strategy(self, node: int) -> np.ndarray:
        """``(buckets, actions)`` probabilities."""
        n = self.tree.count[node]
        rows = self.buckets[self.tree.street[node]]
        x = self.probs[self.offset[node]:self.offset[node] + rows * n].reshape(rows, n).astype(float)
        return x / x.sum(axis=1, keepdims=True)

    def fraction(self, node: int, edge: int) -> float:
        """Size of a raise as a fraction of the pot after calling."""
        paid = self.tree.paid[node]
        level = paid.max()
        return float((self.tree.to[edge] - level) / (paid.sum() + level - paid[self.tree.player[node]]))


DEFAULT = Path(__file__).parent.parent / "solver" / "data" / "blueprint_100.npz"


@lru_cache(maxsize=4)
def load_blueprint(path: str) -> Blueprint:
    return Blueprint(path)


class Line:
    """The blueprint node a real hand has reached. ``broken`` says why there is none."""

    def __init__(self, blueprint: Blueprint, obs: Observation, preflop: bool = False) -> None:
        self.blueprint, self.node, self.broken = blueprint, 0, ""
        self.extra: set[int] = set()  # callers the tree has no room for, treated as folded
        size = len(obs.stacks)
        seats = sorted(obs.seat_positions, key=lambda s: (s - obs.button_seat - 1) % size)
        n = len(seats)
        if not 3 <= n <= 6:
            self.broken = "table size"
            return
        self.place = {s: 4 + k if k < 2 else 3 - (n - 1 - k) for k, s in enumerate(seats)}
        self.absent = set(range(6)) - set(self.place.values())
        self.path: list[tuple[int, int]] = []  # (node, edge) of every action followed
        self._follow(obs, seats, [a for a in obs.history if not preflop or a.street == Street.PREFLOP])

    def _take(self, edge: int) -> None:
        self.path.append((self.node, edge))
        self.node = int(self.blueprint.tree.child[edge])

    def _skip_absent(self) -> None:
        while self.blueprint.tree.player[self.node] in self.absent:
            self._take(self.blueprint.edge(self.node, FOLD))

    def _follow(self, obs: Observation, seats: list[int], history: list[ActionRecord]) -> None:
        tree = self.blueprint.tree
        bets = {s: 0.0 for s in seats}
        bets[seats[0]], bets[seats[1]] = obs.game.small_blind, obs.big_blind
        settled, street = 0.0, Street.PREFLOP
        for a in history:
            if a.street != street:
                settled += sum(bets.values())
                bets, street = dict.fromkeys(seats, 0.0), a.street
            level = max(bets.values())
            pot = settled + sum(bets.values()) + level - bets[a.seat]
            if a.type is ActionType.CALL:
                bets[a.seat] += a.amount
            elif a.type in (ActionType.BET, ActionType.RAISE):
                bets[a.seat] = a.amount
            if a.seat in self.extra:
                if a.type in (ActionType.BET, ActionType.RAISE):
                    self.broken = "extra player raises"
                    return
                continue
            self._skip_absent()
            if tree.player[self.node] < 0:
                self.broken = "all-in in the tree"
                return
            if tree.player[self.node] != self.place[a.seat] or tree.street[self.node] != int(a.street):
                self.broken = "out of step"
                return
            if a.type in (ActionType.BET, ActionType.RAISE):
                edge = self._raise((a.amount - level) / pot)
                if edge is None:
                    self.broken = "raise not in tree"
                    return
            elif a.type is ActionType.FOLD:
                edge = self.blueprint.edge(self.node, FOLD)
                if edge is None:
                    self.broken = "fold not in tree"
                    return
            else:
                edge = self.blueprint.edge(self.node, CALL)
                if edge is None:
                    self.extra.add(a.seat)
                    edge = self.blueprint.edge(self.node, FOLD)
            self._take(edge)
        self._skip_absent()

    def preflop_range(self, seat: int) -> np.ndarray | None:
        """How often a player gets here with each of the 169 classes, given its preflop actions."""
        if self.broken or seat in self.extra:
            return None
        tree = self.blueprint.tree
        reach = np.ones(self.blueprint.buckets[0])
        for node, edge in self.path:
            if tree.street[node] == 0 and tree.player[node] == self.place[seat]:
                reach *= self.blueprint.strategy(node)[:, edge - tree.start[node]]
        return reach

    def _raise(self, fraction: float) -> int | None:
        """The solved raise nearest to a raise of ``fraction`` of the pot."""
        b = self.blueprint
        options = sorted((b.fraction(self.node, k), k) for k in b.edges(self.node) if b.tree.action[k] == RAISE)
        if not options:
            return None
        for (small, edge), (big, _) in zip(options, options[1:]):
            if fraction <= small or (fraction < big and pseudo_harmonic(fraction, small, big) >= 0.5):
                return edge
        return options[-1][1]


class BlueprintStrategy(Strategy):
    name = "blueprint"

    def __init__(self, seed: int | str = 0, path: str | Path = DEFAULT, min_probability: float = 0.04,
                 postflop: bool = True, search: bool = False, exploit: bool = False,
                 solver: dict | None = None) -> None:
        super().__init__(seed)
        self.blueprint = load_blueprint(str(path))
        self.min_probability = min_probability  # rarer actions are mostly training noise
        self.postflop = postflop
        self.fallback = EquityStrategy(seed=seed)
        self.fallback.rng = self.rng
        self.stats: Counter = Counter()
        self._hand: tuple[int, bool] = (-1, False)  # (hand, whether its stacks are near the solved depth)
        self.search = None
        if search or exploit:
            kind = ExploitStrategy if exploit else GTOStrategy
            options = {"blueprint": False} if exploit else {}  # it only solves here; this class plays the table
            self.search = kind(seed=f"{seed}-search", multiway_pots=True, **options, **(solver or {}))
            self.search.preflop_range = lambda obs, seat: Line(self.blueprint, obs, preflop=True).preflop_range(seat)
            self.search.stats = self.stats

    def observe_hand(self, record) -> None:
        self.fallback.observe_hand(record)
        if self.search:
            self.search.observe_hand(record)

    def take_correction(self) -> float:
        return self.search.take_correction() if self.search else 0.0

    def _near_solved_depth(self, obs: Observation) -> bool:
        if obs.hand_id != self._hand[0]:  # our first decision, always before the flop
            rivals = [obs.stacks[s] + obs.bets[s] for s in obs.seat_positions if s != obs.seat and obs.in_hand[s]]
            depth = min(obs.stacks[obs.seat] + obs.bets[obs.seat], max(rivals)) / obs.big_blind
            self._hand = (obs.hand_id, 0.6 < depth / self.blueprint.spec["stack"] < 1.7)
        return self._hand[1]

    def decide(self, obs: Observation) -> Action:
        if not self._near_solved_depth(obs):
            self.stats["decisions"] += 1
            self.stats["fallback: stack depth"] += 1
            return self.fallback.decide(obs)
        if self.search and self.search._heads_up_pot(obs):
            return self.search.decide(obs)
        self.stats["decisions"] += 1
        action = self._blueprint_action(obs) if self.postflop or obs.street == Street.PREFLOP else None
        return action if action is not None else self.fallback.decide(obs)

    def _blueprint_action(self, obs: Observation) -> Action | None:
        line = Line(self.blueprint, obs)
        tree = self.blueprint.tree
        reason = line.broken
        if not reason and line.extra and obs.street > Street.PREFLOP:
            reason = "too many players"
        if not reason and tree.player[line.node] < 0:
            reason = "all-in in the tree"
        if not reason and tree.player[line.node] != line.place[obs.seat]:
            reason = "out of step"
        if not reason and tree.street[line.node] != int(obs.street):
            reason = "out of step"
        street = obs.street.name.lower()
        if reason:
            self.stats[f"fallback {street}: {reason}"] += 1
            return None
        self.stats[f"blueprint {street}"] += 1
        bucket = board_buckets(obs.board)[combo_index(obs.hole_cards)]
        probs = self.blueprint.strategy(line.node)[bucket]
        probs = np.where(probs < self.min_probability, 0, probs)
        edge = self.rng.choices(list(self.blueprint.edges(line.node)), weights=probs.tolist())[0]
        kind = tree.action[edge]
        if kind == FOLD:
            return check_or_fold(obs)
        if kind == CALL or not (obs.can(ActionType.RAISE) or obs.can(ActionType.BET)):
            return check_or_call(obs)
        if tree.to[edge] >= self.blueprint.spec["stack"]:
            return all_in(obs)
        return bet_pot_fraction(obs, self.blueprint.fraction(line.node, edge))
