"""Plays the six-handed blueprint (``solver.blueprint``) at tables of three to nine players (see ``Line._left_out`` for more than six).

The real hand is followed through the blueprint's betting tree. Bets are
compared as fractions of the pot; a size the tree does not have becomes the
nearest one it has (by the pseudo-harmonic rule). Where the tree has nothing
similar (more players than it allows, or one raise too many) the hand is
played by ``EquityStrategy``, and ``stats`` counts why.

There is a blueprint for each of several stack depths (``data/blueprint_*``).
Every decision uses the one nearest to the effective stack: the smaller of ours
and the deepest one against us in the pot. Above every solved depth the deepest one plays, but where it goes
all-in we raise by a normal amount (``DEEPER``); from then on the hand is solved with the real stacks. With ``path`` only that
file is used, and hands far from its depth are left to ``EquityStrategy``. Files named ``blueprint_DEPTH_rake`` were trained with rake and are preferred at tables that take a similar one.

A preflop raise far from every solved size (``SIMILAR``) is not translated: the
hand is solved again from that raise on with the real sizes and stacks
(``solver.resolve``; ``resolve=false`` turns that off). An unusual bet after the
flop leaves a pot with three or more players to ``EquityStrategy``.

With ``search=true`` pots that are heads-up from the flop on are solved while
playing, by ``GTOStrategy``, from the ranges with which the blueprint brings
both players to the flop. ``solver`` passes options to that solver. With
``exploit=true`` that solver is ``ExploitStrategy``: it also leans toward each
opponent's observed tendencies, more so the longer it has watched them. ``exploit=adaptive`` is
``AdaptiveStrategy``, the same within fixed limits, and ``style`` gives it a person's habits.

With ``multiway=S`` pots with three or four players are solved live too
(``strategies.multiway``), from street ``S`` on (1 flop, 2 turn, 3 river) and wherever
the tree has no answer. That is off here (0) and on from the flop in ``exploit``.
``multiway_ahead=false`` makes those solves expect no betting on later streets, ``multiway_thorough=true``
takes more time for them and solves flops with five and six players too.

    blueprint?exploit=true
    blueprint?path=results/my_blueprint.npz
"""

from __future__ import annotations

import json
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerlab.agents.heuristics import all_in, bet_pot_fraction, check_or_call, check_or_fold, raise_to
from pokerlab.agents.preflop import hand_class
from pokerlab.engine.actions import Action, ActionType, with_odds
from pokerlab.engine.observations import ActionRecord, Observation, Street
from pokerlab.solver.abstraction import board_buckets
from pokerlab.solver.blueprint import CALL, FOLD, RAISE, Tree
from pokerlab.solver.preflop import CLASSES
from pokerlab.solver.ranges import combo_index
from pokerlab.solver.reads import Answer, answer
from pokerlab.solver.resolve import Hand, Plan, resolve
from pokerlab.strategies.adaptive import AdaptiveStrategy, human_style
from pokerlab.strategies.base import Strategy
from pokerlab.strategies.exploit import ExploitStrategy
from pokerlab.strategies.gto import GTOStrategy, pseudo_harmonic, table_rake
from pokerlab.strategies.heuristic import EquityStrategy
from pokerlab.strategies.multiway import MultiwayPlay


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
        self.plans: dict[Hand, Plan | None] = {}  # hands solved with their real preflop sizes, for all its players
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


DEEPER = 2.3  # a raise before the flop in place of an all-in of much less than we have: so many times the last one, as between solved raises
SIMILAR = 1.6  # a raise this many times bigger or smaller than the solved one is not answered like it
DATA = Path(__file__).parent.parent / "solver" / "data"
DEFAULT = DATA / "blueprint_100.npz"


@lru_cache(maxsize=6)  # room for every packaged depth
def load_blueprint(path: str) -> Blueprint:
    return Blueprint(path)


@lru_cache(maxsize=2)
def library(raked: bool = False) -> dict[float, str]:
    """The packaged blueprints by stack depth in big blinds; ``raked``: those trained with rake where there are any."""
    plain = {float(p.stem.split("_")[1]): str(p) for p in DATA.glob("blueprint_*.npz") if not p.stem.endswith("_rake")}
    return plain | {float(p.stem.split("_")[1]): str(p) for p in DATA.glob("blueprint_*_rake.npz")} if raked else plain


def takes_rake(obs: Observation) -> bool:
    """Does the table take enough for the raked blueprints: half a big blind or more from a pot of 20? (They were trained with one.)"""
    pot = 20.0 * obs.big_blind
    return pot - table_rake(obs).left(pot) >= 0.5 * obs.big_blind


def committed(obs: Observation) -> dict[int, float]:
    """Chips each seat has put in over the whole hand."""
    seats = sorted(obs.seat_positions, key=lambda s: (s - obs.button_seat - 1) % len(obs.stacks))
    bets, before, street = dict.fromkeys(seats, 0.0), dict.fromkeys(seats, 0.0), Street.PREFLOP
    bets[seats[0]], bets[seats[1]] = obs.game.small_blind, obs.big_blind
    for a in obs.history:
        if a.street != street:
            before = {s: before[s] + bets[s] for s in seats}
            bets, street = dict.fromkeys(seats, 0.0), a.street
        if a.type is ActionType.CALL:
            bets[a.seat] += a.amount
        elif a.type in (ActionType.BET, ActionType.RAISE):
            bets[a.seat] = a.amount
    return {s: before[s] + bets[s] for s in seats}


class Line:
    """The blueprint node a real hand has reached. ``broken`` says why there is none."""

    def __init__(self, blueprint: Blueprint, obs: Observation, preflop: bool = False, last: int = 3) -> None:
        self.blueprint, self.node, self.broken = blueprint, 0, ""
        self.extra: set[int] = set()  # callers the tree has no room for, treated as folded
        size = len(obs.stacks)
        seats = sorted(obs.seat_positions, key=lambda s: (s - obs.button_seat - 1) % size)
        history = [a for a in obs.history if a.street <= (Street.PREFLOP if preflop else last)]
        places = blueprint.tree.paid.shape[1]
        if len(seats) > places:
            left_out = self._left_out(obs, seats[2:], len(seats) - places)
            seats, history = [s for s in seats if s not in left_out], [a for a in history if a.seat not in left_out]
        self.history = tuple(history)  # what the seats with a place have done
        n = len(seats)
        if not 3 <= n <= places:
            self.broken = "table size"
            return
        self.place = {s: 4 + k if k < 2 else (3 - (n - 1 - k)) % places for k, s in enumerate(seats)}
        self.absent = set(range(places)) - set(self.place.values())
        self.path: list[tuple[int, int]] = []  # (node, edge) of every action followed
        # The first raise the tree has nothing similar to: (its index in the history, length of ``path`` before it).
        self.odd: tuple[int, int] | None = None
        self.first: tuple[int, int] | None = None  # the same for the first raise of all
        self._follow(obs, seats, history)

    @staticmethod
    def _left_out(obs: Observation, early: list[int], surplus: int) -> set[int]:
        """At a bigger table than was solved: ``surplus`` seats to treat as if they were not there. Folding without having paid
        anything leaves the others the smaller table they have then. If too few have folded yet, we take some of those still
        to act for folded as well, which plays our early seats a little too loosely. ``early``: all but the blinds, first to act first."""
        before = [a for a in obs.history if a.street == Street.PREFLOP]
        acted, paid = {a.seat for a in before}, {a.seat for a in before if a.type is not ActionType.FOLD}
        gone = [s for s in early if s in acted - paid]
        waiting = [s for s in early if s not in acted and s != obs.seat]
        out = (gone + waiting)[:surplus]
        return set(out) if len(out) == surplus else set()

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
        for k, a in enumerate(history):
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
                    self.odd = self.odd or (k, len(self.path))
                    return
                continue
            self._skip_absent()
            raises = a.type in (ActionType.BET, ActionType.RAISE)
            before = (k, len(self.path))
            if raises:
                self.first = self.first or before
            if raises and tree.player[self.node] < 0:
                self.odd = self.odd or before
            if tree.player[self.node] < 0:
                self.broken = "all-in in the tree"
                return
            if tree.player[self.node] != self.place[a.seat] or tree.street[self.node] != int(a.street):
                self.broken = "out of step"
                return
            if raises:
                fraction = (a.amount - level) / pot
                edge = self._raise(fraction)
                if edge is None:
                    self.broken = "raise not in tree"
                    self.odd = self.odd or before
                    return
                if not self._similar(edge, fraction, a.all_in):
                    self.odd = self.odd or before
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

    def _similar(self, edge: int, fraction: float, all_in: bool) -> bool:
        """Whether a raise is close enough to a solved one to be answered the same way."""
        if all_in or self.blueprint.tree.to[edge] >= self.blueprint.spec["stack"]:
            return all_in and self.blueprint.tree.to[edge] >= self.blueprint.spec["stack"]
        return 1 / SIMILAR < fraction / self.blueprint.fraction(self.node, edge) < SIMILAR

    def reach(self, steps: int) -> np.ndarray:
        """``(places, classes)``: how each player's own first actions, up to ``steps`` in the path, thin its range."""
        tree = self.blueprint.tree
        out = np.ones((tree.paid.shape[1], self.blueprint.buckets[0]))
        for node, edge in self.path[:steps]:
            p = tree.player[node]
            if p not in self.absent and p not in {self.place[s] for s in self.extra}:
                out[p] *= self.blueprint.strategy(node)[:, edge - tree.start[node]]
        return out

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

    def __init__(self, seed: int | str = 0, path: str | Path | None = None, min_probability: float = 0.04,
                 postflop: bool = True, search: bool = False, exploit: bool | str = False,
                 solver: dict | None = None, resolve: bool = True, multiway: int = 0,
                 multiway_ahead: bool = True, count_rake: bool = True, style: str | None = None, reads: bool = False,
                 multiway_gate: float = 0.0, multiway_thorough: bool = False) -> None:
        super().__init__(seed)
        self.fixed = path is not None
        self.blueprint = load_blueprint(str(path or DEFAULT))  # the one for the current decision
        self.deeper = False  # are the stacks much deeper than anything that was solved?
        self.min_probability = min_probability  # rarer actions are mostly training noise
        self.postflop = postflop
        self.fallback = EquityStrategy(seed=seed)
        self.fallback.rng = self.rng
        self.stats: Counter = Counter()
        self.resolve = resolve  # solve preflop raises of unusual sizes at the table (``solver.resolve``)
        self.multiway = multiway
        self.count_rake = count_rake  # as in ``GTOStrategy``, for the pots ``live`` solves; also: use a blueprint trained with rake if the table takes one
        self.live = MultiwayPlay(self, ahead=multiway_ahead, gate=multiway_gate, thorough=multiway_thorough) if multiway else None
        self.style = human_style(style, seed) if style else None  # a person's habits (``strategies.adaptive``)
        self.reads = reads and exploit == "adaptive"  # answer raises before the flop with what we know of the others (``solver.reads``)
        self.read_plans: dict[tuple, Answer] = {}
        self.own: np.ndarray | None = None  # our range so far this hand, once a read has changed how we play it
        self.search = None
        if search or exploit:
            kind = AdaptiveStrategy if exploit == "adaptive" else ExploitStrategy if exploit else GTOStrategy
            options = {"blueprint": False} if exploit else {}  # it only solves here; this class plays the table
            self.search = kind(seed=f"{seed}-search", multiway_pots=True, **options, **(solver or {}))
            self.search.preflop_range = self._preflop_range
            self.search.stats = self.stats

    def new_hand(self, hand_id: int) -> None:
        super().new_hand(hand_id)  # ``fallback`` draws from the same stream
        self.own = None
        if self.search:
            self.search.new_hand(hand_id)

    def observe_hand(self, record) -> None:
        self.fallback.observe_hand(record)
        if self.search:
            self.search.observe_hand(record)

    def take_correction(self) -> float:
        return self.search.take_correction() if self.search else 0.0

    def _depth(self, obs: Observation) -> float:
        """Effective stack at the start of the hand, in big blinds, against those still in who chose to play
        (everyone still in, if nobody has raised)."""
        spent = committed(obs)
        rivals = [s for s in obs.seat_positions if s != obs.seat and obs.in_hand[s]]
        preflop = [a for a in obs.history if a.street == Street.PREFLOP]
        chose = {a.seat for a in preflop if a.type in (ActionType.CALL, ActionType.RAISE)}
        if any(a.type is ActionType.RAISE and a.seat != obs.seat for a in preflop):
            rivals = [s for s in rivals if s in chose] or rivals
        whole = {s: obs.stacks[s] + spent[s] for s in obs.seat_positions}
        return min(whole[obs.seat], max((whole[s] for s in rivals), default=whole[obs.seat])) / obs.big_blind

    def _near_solved_depth(self, obs: Observation) -> bool:
        """Turn to the blueprint for this depth; False if there is none."""
        depth = max(self._depth(obs), 0.1)
        if not self.fixed:
            packaged = library(self.count_rake and takes_rake(obs))
            self.blueprint = load_blueprint(packaged[min(packaged, key=lambda d: abs(np.log(d / depth)))])
        solved = self.blueprint.spec["stack"]
        self.deeper = not self.fixed and depth / solved >= 1.7
        # Below about ten big blinds the game is all-in or fold, and the shallowest blueprint still plays it.
        return 0.6 < depth / solved < 1.7 or self.deeper or not self.fixed and depth < solved <= 12

    def _plan(self, obs: Observation, line: Line) -> Plan | None:
        """The hand solved with its real preflop sizes, if a raise in it calls for that."""
        if not self.resolve or line.odd is None or line.history[line.odd[0]].street != Street.PREFLOP:
            return None
        root, steps = line.odd
        hand, plans = self._hand(obs, line, root), self.blueprint.plans
        if hand not in plans:
            if len(plans) > 5000:
                plans.clear()
            try:
                plans[hand] = resolve(hand, line.reach(steps))
                self.stats["resolved"] += 1
            except ValueError as exc:
                plans[hand] = None
                self.stats[f"not resolved: {exc}"] += 1
        return plans[hand]

    def _hand(self, obs: Observation, line: Line, root: int) -> Hand:
        """The betting before the flop with its real sizes and stacks, to be solved from action ``root`` on."""
        bb = obs.big_blind
        names = {ActionType.FOLD: "fold", ActionType.CALL: "call", ActionType.CHECK: "call",
                 ActionType.BET: "raise", ActionType.RAISE: "raise"}
        bets, history = {s: 0.0 for s in line.place}, []
        for s, p in line.place.items():
            bets[s] = {4: obs.game.small_blind, 5: bb}.get(p, 0)
        for a in line.history:
            if a.street != Street.PREFLOP:
                break
            if a.type is ActionType.CALL:
                bets[a.seat] += a.amount
            elif a.type in (ActionType.BET, ActionType.RAISE):
                bets[a.seat] = a.amount
            history.append((line.place[a.seat], names[a.type], round(bets[a.seat] / bb, 3)))
        spent = committed(obs)
        stacks = [0.0] * self.blueprint.tree.paid.shape[1]
        for s, p in line.place.items():
            stacks[p] = round((obs.stacks[s] + spent[s]) / bb, 3)
        return Hand(tuple(stacks), tuple(history), root, (obs.game.small_blind / bb, 1.0),
                    table_rake(obs, self.count_rake).scaled(1 / bb))

    def _read_action(self, obs: Observation, line: Line) -> Action | None:
        """Our answer to a raise if we have a read on somebody still in; None: as without one."""
        if line.first is None or self.blueprint.buckets[0] != len(CLASSES):
            return None
        found = {p: self.search.preflop_read(s, obs.num_players) for s, p in line.place.items() if s != obs.seat and obs.in_hand[s]}
        found = {p: r for p, r in found.items() if r and (r.loose or r.wild)}
        if not found:
            return None
        root, steps = line.first
        hand, played = self._hand(obs, line, root), self.own if self.own is not None else line.preflop_range(obs.seat)
        key = (self.blueprint.spec["stack"], hand, tuple(sorted(found.items())), None if self.own is None else self.own.tobytes())
        if key not in self.read_plans:
            if len(self.read_plans) > 2000:
                self.read_plans.clear()
            spent = dict.fromkeys(line.place.values(), 0.0) | {p: to for p, _, to in hand.history}
            for p, blind in zip((4, 5), hand.blinds):
                spent[p] = max(spent.get(p, 0.0), blind)
            try:
                self.read_plans[key] = answer(hand, line.reach(steps), found, self.search.risk * sum(spent.values()), played,
                                              usual=self._usual(obs, line))
            except ValueError as exc:
                self.stats[f"read not solved: {exc}"] += 1
                self.read_plans[key] = None
        got = self.read_plans[key]
        if got is None or not got.trust or not got.plan.actions:
            return None
        self.stats["preflop reads"] += 1
        self.stats["preflop reads, gain expected (bb)"] += got.gain
        self.stats["preflop reads, risk (bb)"] += got.risk
        if self.own is None:
            self.own = played if played is not None else got.plan.ranges[line.place[obs.seat]]
        return self._planned_action(obs, got.plan, rarest=0.0)  # as it is: the limit was checked for exactly this play

    def _remember(self, column: np.ndarray) -> None:
        """What we did with each class of hands now, once this hand is not played as stored any more."""
        if self.own is not None:
            self.own = self.own * column

    def _preflop_range(self, obs: Observation, seat: int) -> np.ndarray | None:
        if seat == obs.seat and self.own is not None and self.own.max() > 0:
            return self.own
        self._near_solved_depth(obs)
        line = Line(self.blueprint, obs, preflop=True)
        plan = self._plan(obs, line)
        return plan.ranges[line.place[seat]] if plan else line.preflop_range(seat)

    def preflop_policy(self, obs: Observation) -> np.ndarray | None:
        """``(3, classes)``: how often the player to act folds, calls (or checks) and raises; None if rules decide."""
        self._near_solved_depth(obs)
        play = self._usual(obs, Line(self.blueprint, obs))
        return play and np.array([play["fold"], play["call"], play["raise"] + play["allin"]])

    def _usual(self, obs: Observation, line: Line) -> dict[str, np.ndarray] | None:
        """How often the player to act takes each action with each class of hands, reads aside; None if rules decide."""
        plan, tree = self._plan(obs, line), self.blueprint.tree
        if plan and plan.actions:
            rows = zip(plan.actions, plan.strategy)
        elif line.broken or line.odd and self.resolve or tree.player[line.node] != line.place[obs.seat]:
            return None
        else:
            edges, stack = self.blueprint.edges(line.node), self.blueprint.spec["stack"]
            names = [{FOLD: "fold", CALL: "call"}.get(int(tree.action[k]), "allin" if tree.to[k] >= stack else "raise") for k in edges]
            rows = zip(names, self.blueprint.strategy(line.node).T)
        out = {a: np.zeros(self.blueprint.buckets[0]) for a in ("fold", "call", "raise", "allin")}
        for a, p in rows:
            out[a] += np.where(p < self.min_probability, 0, p)
        total = sum(out.values())
        return {a: p / total for a, p in out.items()}

    def _planned_action(self, obs: Observation, plan: Plan, rarest: float | None = None) -> Action | None:
        if not plan.actions:
            return None
        self.stats["resolved preflop"] += 1
        probs = plan.strategy[:, board_buckets(())[combo_index(obs.hole_cards)]]
        probs = np.where(probs < (self.min_probability if rarest is None else rarest), 0, probs)
        k = self.rng.choices(range(len(probs)), weights=probs.tolist())[0]
        self._remember(plan.strategy[k])

        def action(k: int) -> Action:
            if plan.actions[k] == "fold":
                return check_or_fold(obs)
            if plan.actions[k] == "call" or not obs.can(ActionType.RAISE):
                return check_or_call(obs)
            return all_in(obs) if plan.actions[k] == "allin" else raise_to(obs, plan.amounts[k] * obs.big_blind)

        return with_odds(action(k), [(action(j), float(p)) for j, p in enumerate(probs) if p > 0])

    def decide(self, obs: Observation) -> Action:
        if not self._near_solved_depth(obs):
            self.stats["decisions"] += 1
            self.stats["fallback: stack depth"] += 1
            return self.fallback.decide(obs)
        if self.search and (self.search._heads_up_pot(obs) or self.search.plays(obs)):
            return self.search.decide(obs)
        self.stats["decisions"] += 1
        live = self.live is not None and obs.street > Street.PREFLOP
        action = self._live_action(obs) if live and obs.street >= self.multiway else None
        if action is None and (self.postflop or obs.street == Street.PREFLOP):
            action = self._blueprint_action(obs)
        if action is None and live and obs.street < self.multiway:
            action = self._live_action(obs)
        return action if action is not None else self.fallback.decide(obs)

    def _live_action(self, obs: Observation) -> Action | None:
        try:
            return self.live.decide(obs)
        except Exception as exc:  # never crash a run: the stored strategy or the rules decide
            self.stats[f"multiway failed: {type(exc).__name__}: {exc}"] += 1
            return None

    def street_play(self, obs: Observation, street: int) -> dict[int, np.ndarray] | None:
        """How often each player takes its actions on a finished ``street`` with every hand, by the stored
        strategy; None if the tree does not fit what happened."""
        line = Line(self.blueprint, obs, last=street)
        if line.broken or line.odd or line.extra:
            return None
        tree, seat_at = self.blueprint.tree, {p: s for s, p in line.place.items()}
        bucket = np.minimum(board_buckets(obs.board[: 2 + street], self.blueprint.buckets[3]), self.blueprint.buckets[street] - 1)  # 255: not dealt
        out = {s: np.ones(len(bucket)) for s in line.place}
        for node, edge in line.path:
            if tree.street[node] == street and tree.player[node] in seat_at:
                out[seat_at[tree.player[node]]] *= self.blueprint.strategy(node)[bucket, edge - tree.start[node]]
        return out

    def _blueprint_action(self, obs: Observation) -> Action | None:
        line = Line(self.blueprint, obs)
        tree = self.blueprint.tree
        if obs.street == Street.PREFLOP:
            action = self._read_action(obs, line) if self.reads else None
            if action:
                return action
            plan = self._plan(obs, line)
            action = self._planned_action(obs, plan) if plan else None
            if action:
                return action
        reason = line.broken or ("unusual sizes" if line.odd and self.resolve else "")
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
        bucket = board_buckets(obs.board, self.blueprint.buckets[3])[combo_index(obs.hole_cards)]
        probs = self.blueprint.strategy(line.node)[bucket]
        probs = np.where(probs < self.min_probability, 0, probs)
        edges = list(self.blueprint.edges(line.node))
        if self.style:
            kind = (line.node, hand_class(obs.hole_cards) if obs.street == Street.PREFLOP else int(bucket))
            odds = self.style.settled(self.style.sharper(dict(zip(edges, probs.tolist()))), kind)
            probs = np.array([odds.get(e, 0.0) for e in edges])
        edge = self.rng.choices(edges, weights=probs.tolist())[0]
        if obs.street == Street.PREFLOP:
            self._remember(self.blueprint.strategy(line.node)[:, edge - tree.start[line.node]])

        def action(edge: int) -> Action:
            kind = tree.action[edge]
            if kind == FOLD:
                return check_or_fold(obs)
            if kind == CALL or not (obs.can(ActionType.RAISE) or obs.can(ActionType.BET)):
                return check_or_call(obs)
            if tree.to[edge] >= self.blueprint.spec["stack"]:
                if self.deeper:  # its whole stack is only a part of ours
                    return raise_to(obs, DEEPER * max(obs.bets)) if obs.street == Street.PREFLOP else bet_pot_fraction(obs, 1.0)
                return all_in(obs)
            return bet_pot_fraction(obs, self.blueprint.fraction(line.node, edge))

        return with_odds(action(edge), [(action(e), float(p)) for e, p in zip(edges, probs) if p > 0])
