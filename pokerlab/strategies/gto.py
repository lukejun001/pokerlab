"""Heads-up game-theory strategy: solved preflop, re-solved postflop.

Preflop it plays the heads-up preflop solution (``solver.preflop``) for the
effective stack. Opponent sizes that are not in the solved tree are mapped to
the neighbouring solved sizes with the pseudo-harmonic mapping (Ganzfried &
Sandholm 2013). Postflop it keeps both players' ranges (1326 combo weights),
updates them with the solved strategy after every action (optionally with a
probability floor for the opponent, ``villain_floor``), and solves the current
street at the table (``solver.postflop.solve_spot``): exact on the river, together with the river on
the turn (``turn_lookahead``), and on the flop with the turn and river played out
on a sample of cards (``deep_flop``; with ``None`` a flop ends at the end of the
street, valued by a learned model, ``flop_model``: several times faster).

A bet is answered from the solution in which the bettor still had the choice to bet
or not, with this size in it (``_known``). Solving again after the bet, for the hands
that bet, is not safe: they no longer change with our answer, so folding too much
looks free, and a bettor who bluffs more takes a quarter of the pot
(``respond=False`` still plays that way).

The river is a new solve too, with ranges that take it for granted that the opponent played the turn
like the solution. ``gate`` lets the hands back in that should have played it differently
(``solver.gate``), so that nobody gains by playing the turn wrong on purpose.

At a raked table those solves pay out what the house leaves of a pot (``count_rake``), so thin calls and
small pots are worth less. So does the preflop solution, for the pots that see a flop.

At a table with more players ``EquityStrategy`` plays unless two options are
turned on; both are off because neither has beaten it. ``multiway_pots`` solves
pots that are heads-up when the flop comes. ``ring`` follows the six-handed
solution preflop (``solver.ring``), which also gives the ranges for the flop;
where the hand leaves that tree (limps, oversized raises) ranges are estimated
from action and VPIP (``estimated_range``). Preflop spots outside the tree, pots
with three or more players, and any hand where something goes wrong are left to
``EquityStrategy`` and counted in ``stats``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import replace
from typing import Any

import numpy as np

from pokerlab.agents.heuristics import all_in, check_or_call, opponent_vpip
from pokerlab.agents.preflop import hand_class, preflop_percentile
from pokerlab.engine.actions import Action, ActionType, with_odds
from pokerlab.engine.observations import ActionRecord, Observation, Street
from pokerlab.solver.gate import Gate, river_gate, turn_gate
from pokerlab.solver.leafmodel import default_model
from pokerlab.solver.postflop import SpotSolution, solve_spot
from pokerlab.solver.preflop import (CLASSES, DEFAULT_REALIZATION, PreflopSolution, measured_realization,
                                     resolve_size, solve_preflop, with_size)
from pokerlab.solver.ranges import COMBOS, card_mask, combo_index, expand_classes
from pokerlab.solver.ring import RingLine, follow, ring_solution
from pokerlab.solver.street import DECISION, NO_RAKE, Rake, Sizing, StreetTree, build_street
from pokerlab.strategies.base import Strategy
from pokerlab.strategies.heuristic import EquityStrategy

BETS = ("bet", "raise")
UNLIKELY = 0.03  # solves over several streets leave out the least likely hands, up to this share of a range
SIMILAR = 1.1  # a bet less than this many times bigger or smaller than a solved size is read as that size
TREE_BB = 100  # chips per big blind inside preflop trees
_PREFLOP_CACHE: dict[tuple, PreflopSolution] = {}
_SIZE_CACHE: dict[tuple, PreflopSolution] = {}  # the same for raises of other sizes
SIZES_KEPT = 16  # of about 5 MB each


def preflop_solution(stack_bb: float, iterations: int, realization: float, measured: bool = False,
                     rake: Rake = NO_RAKE) -> PreflopSolution:
    """Cached preflop solution; ``measured`` uses per-line realization factors from
    ``solver.realization`` when they exist for this stack depth. ``rake``: its cap in big blinds."""
    lines = measured_realization(stack_bb) if measured else None
    key = (round(stack_bb), iterations, realization, bool(lines), rake)
    if key not in _PREFLOP_CACHE:
        _PREFLOP_CACHE[key] = solve_preflop(round(stack_bb), iterations=iterations, oop_realization=realization,
                                            lines=lines, rake=rake)
    return _PREFLOP_CACHE[key]


def pseudo_harmonic(x: float, a: float, b: float) -> float:
    """Probability of mapping bet fraction ``x`` (between ``a`` and ``b``) to ``a``."""
    if b <= a:
        return 1.0
    return ((b - x) * (1 + a)) / ((b - a) * (1 + x))


def estimated_range(obs: Observation, seat: int) -> np.ndarray:
    """Preflop range over the 1326 combos for a player at a multiway table.

    A soft-edged top-X% of hands: X from the player's VPIP, narrower for raisers and
    in re-raised pots, any two cards for a big blind that only checked. Callers hold the very
    strongest hands less often (those would usually have raised). Every hand keeps a small weight."""
    actions = [a for a in obs.history if a.street == Street.PREFLOP]
    mine = [a for a in actions if a.seat == seat and a.type is not ActionType.CHECK]
    raises = sum(a.type is ActionType.RAISE for a in actions)
    raised = any(a.type is ActionType.RAISE for a in mine)
    if not mine:
        return np.ones(1326)
    width = max(0.12, min(1.0, opponent_vpip(obs.player_stats.get(seat)) * 1.2))
    width *= (0.6 if raised else 1.0) * (0.4 if raises >= 2 else 1.0)
    q = np.array([preflop_percentile(c) for c in COMBOS])
    weight = 1.0 / (1.0 + np.exp(np.clip((q - width) / (0.15 * width), -30, 30)))
    if not raised:
        weight = np.where(q < 0.25 * width, 0.35 * weight, weight)
    return np.maximum(weight, 0.02)


def table_rake(obs: Observation, count: bool = True) -> Rake:
    """The rake of the table for the solver; none with ``count=False``."""
    return Rake(obs.game.rake_percentage, obs.game.rake_cap) if count and obs.game.rake_percentage else NO_RAKE


def _point(state: dict[str, Any] | None = None) -> tuple:
    """Where on a street a solve begins; without ``state``, its start."""
    return (state["acted"], state["bets"], state["raises"]) if state else ((False, False), (0.0, 0.0), 0)


class GTOStrategy(Strategy):
    name = "gto"

    def __init__(
        self,
        seed: int | str = 0,
        postflop_iterations: int = 100,
        flop_samples: int = 30,
        preflop_iterations: int = 1500,
        oop_realization: float = DEFAULT_REALIZATION,
        min_weight: float = 1e-3,
        bets: tuple[float, ...] = (0.33, 0.75),
        raises: tuple[float, ...] = (1.0,),
        max_raises: int = 3,
        villain_floor: float = 0.0,
        turn_lookahead: bool = True,
        river_cards: int | None = None,
        measured_preflop: bool = True,
        lookahead_iterations: int = 100,
        river_iterations: int = 300,
        flop_model: bool = True,
        multiway_pots: bool = False,
        ring: bool = False,
        exact_sizes: bool = True,
        respond: bool = True,
        gate: float = 1.0,
        count_rake: bool = True,
        deep_flop: tuple[int, int, int] | None = (16, 2, 60),
        thorough: bool = False,
        turn_gate: bool = True,
    ) -> None:
        super().__init__(seed)
        self.postflop_iterations = postflop_iterations
        self.flop_samples = flop_samples
        self.preflop_iterations = preflop_iterations
        self.realization = oop_realization
        self.min_weight = min_weight
        self.sizing = Sizing(bets=tuple(bets), raises=tuple(raises), max_raises=max_raises)
        # Opponent range updates use max(floor, P(action | hand)), so hands our model thinks the
        # opponent would rarely play this way stay in the range (robustness to model error).
        self.villain_floor = villain_floor
        # Turn solves play the river out (solver.lookahead) instead of assuming a check-down.
        self.turn_lookahead = turn_lookahead
        self.river_cards = river_cards
        self.lookahead_iterations = lookahead_iterations  # far costlier per iteration than one street
        self.river_iterations = river_iterations  # cheap: 0.2 s, and under 0.1% of the pot from settled
        # ``thorough``: take the time a real game leaves. Turns expect our whole river menu, turns and rivers are solved for longer, for about
        # eight times the work on the turn and three on the river. Best with a few cores (``solver.cores``).
        self.river_menu = self.sizing if thorough else None  # None: the small one of ``solver.lookahead``
        if thorough:
            self.lookahead_iterations, self.river_iterations = max(lookahead_iterations, 300), max(river_iterations, 1000)
        # Without ``deep_flop``: flop leaves valued by the learned model (solver.leafmodel) instead of equity.
        self.leaf_model = default_model() if flop_model else None
        if flop_model and self.leaf_model is None:
            raise ValueError("no flop leaf model; train one with pokerlab.solver.leafmodel")
        # Flops solved with the turn and river played out (solver.deepflop): (turn cards, rivers for
        # each, iterations). Two to eight seconds of one core for a decision instead of one or two.
        self.deep_flop = tuple(deep_flop) if deep_flop else None
        # With ``thorough``, unless ``turn_gate`` is off: flops see every turn card and are solved longer (7.5 times the work), and turns also meet
        # the hands the flop should have sorted out. Only together: cleaner flop ranges taken for granted on the turn win nothing over a whole hand.
        self.long_flop = self.turn_gate = bool(thorough and deep_flop and turn_gate and gate)
        if self.long_flop:
            self.deep_flop = tuple(max(a, b) for a, b in zip(deep_flop, (49, 2, 150)))
        # Preflop leaves use realization factors measured per line (solver.realization) if available.
        self.measured_preflop = measured_preflop
        self.multiway_pots = multiway_pots
        self.ring = ring
        # After a bet unlike every size in the tree, solve its street with that size in it, so the bettor's range
        # is the one that bets this much. Without it the bet is taken for a smaller or a bigger one at random.
        self.exact_sizes = exact_sizes
        self.respond = respond  # answer bets from the solution that still had the bettor's choice in it
        # River solves also meet the opponent's hands that should not be there after the turn (solver.gate), with this
        # weight next to the expected range. 0 trusts the turn completely.
        self.gate = gate
        self.count_rake = count_rake  # every solve pays out what the table's rake leaves
        self._gate: tuple[tuple, Gate | None] | None = None  # for the street being played: (from where on, gate)
        self.fallback = EquityStrategy(seed=seed)
        # Where another strategy played preflop: (observation, seat) -> weights of the 169 classes, or None.
        self.preflop_range = None
        self.stats: Counter = Counter()
        self.last_error: str | None = None
        self._hand_id: int | None = None
        self._correction = 0.0
        self._taken_over: int | None = None  # a hand handed to us after the flop (see ``take_over``)
        self._handed: Gate | None = None  # the gate that came with it
        self._own: int | None = None  # our hand (combo index) while we decide
        self._shadow = False  # True when following another player's hand (see ``track``)

    # --- entry points ----------------------------------------------------------

    def decide(self, obs: Observation) -> Action:
        self.stats["decisions"] += 1
        multiway = obs.num_players != 2
        if multiway and self.ring and obs.street == Street.PREFLOP:
            action = self._ring_decision(obs)
            if action is not None:
                self.stats["ring_decisions"] += 1
                return action
        if multiway and not (self.multiway_pots and (self._heads_up_pot(obs) or self.plays(obs))):
            self.stats["multiway_fallback"] += 1
            return self.fallback.decide(obs)
        try:
            if obs.hand_id != self._hand_id:
                if multiway:
                    self._new_multiway_hand(obs)
                else:
                    self._new_hand(obs)
            if self._broken:
                return self.fallback.decide(obs)
            return self._decide(obs)
        except Exception as exc:  # never crash a run: finish this hand heuristically
            self._broken = True
            self.stats["fallback_hands"] += 1
            self.last_error = f"{type(exc).__name__}: {exc}"
            return self.fallback.decide(obs)

    def plays(self, obs: Observation) -> bool:
        """Whether this hand was given to us by ``take_over``."""
        return self._taken_over == obs.hand_id

    def take_over(self, obs: Observation, ranges: dict[int, np.ndarray], gate: Gate | None = None) -> None:
        """Play the rest of a hand that is heads-up since this street; ``ranges`` (by seat) are those at its start.
        ``gate``: for a river, the hands that should not be there after a turn with more players."""
        self._new_multiway_hand(obs)
        self.ranges = [np.asarray(ranges[s], float) for s in self.order]
        self.processed = sum(a.street < obs.street for a in obs.history)
        self.range_street = Street(obs.street - 1)
        self._taken_over = obs.hand_id
        self._handed = gate

    def new_hand(self, hand_id: int) -> None:
        super().new_hand(hand_id)
        self.fallback.new_hand(hand_id)

    def observe_hand(self, record) -> None:
        self.fallback.observe_hand(record)

    def track(self, obs: Observation, seat: int) -> None:
        """Shadow mode: follow the hand as the player in ``seat`` would, without deciding.

        Used by best-response opponents (``agents.lbr``): a shadow copy of this
        strategy, fed the same public history, rebuilds the ranges and solves the
        real player computes, so the opponent knows its strategy (but not its cards).
        That player's own actions are replayed with a fresh solve, as ``decide`` does.
        """
        self._shadow = True
        if obs.hand_id != self._hand_id:
            (self._new_hand if obs.num_players == 2 else self._new_multiway_hand)(obs, seat)
        self._process(obs)

    def take_correction(self) -> float:
        value, self._correction = self._correction, 0.0
        return value

    def _note_luck(self, values: dict[str, float], probs: dict[str, float], chosen: str) -> None:
        """AIVAT action term: value of the sampled action minus the policy's average value."""
        total = sum(max(0.0, p) for p in probs.values()) or 1.0
        expected = sum(max(0.0, probs[a]) / total * v for a, v in values.items())
        self._correction += values[chosen] - expected

    # --- per-hand state ----------------------------------------------------------

    def _new_hand(self, obs: Observation, seat: int | None = None) -> None:
        self._hand_id = obs.hand_id
        self._broken = False
        seats = sorted(obs.seat_positions)
        self.me = obs.seat if seat is None else seat
        self.villain = next(s for s in seats if s != self.me)
        self.button = obs.button_seat
        self.bb_seat = next(s for s in seats if s != self.button)
        self.pre_player = {self.button: 0, self.bb_seat: 1}  # preflop tree: small blind (button) first
        self.post_player = {self.bb_seat: 0, self.button: 1}  # postflop: big blind out of position
        self.big_blind = obs.big_blind
        self.blinds = {self.button: self.big_blind / 2, self.bb_seat: self.big_blind}
        self.order = (self.bb_seat, self.button)  # postflop: first to act, last to act
        self.start_stack = {s: obs.stacks[s] + obs.bets[s] for s in seats}
        effective = min(self.start_stack.values()) / self.big_blind
        self.pf_rake = table_rake(obs, self.count_rake).scaled(1 / self.big_blind)
        self.preflop = self._preflop(effective)
        self.scale = self.big_blind / TREE_BB  # engine chips per preflop-tree chip
        self.pf_node = 0
        self.pf_path: list[tuple[int, int]] = []
        self.processed = 0
        self.ranges: list[np.ndarray] | None = None
        self.range_street = Street.PREFLOP
        self.spot: SpotSolution | None = None
        self.spot_node = 0
        self.spot_street: Street | None = None
        self.pending: tuple | None = None
        self._gate = None

    @staticmethod
    def _heads_up_pot(obs: Observation) -> bool:
        """Postflop, with exactly two players since the flop came."""
        return (obs.street > Street.PREFLOP and obs.opponents_in_hand == 1
                and not any(a.type is ActionType.FOLD and a.street > Street.PREFLOP for a in obs.history))

    def _new_multiway_hand(self, obs: Observation, seat: int | None = None) -> None:
        """Set up postflop solving at a multiway table (called at our first postflop decision)."""
        self._hand_id = obs.hand_id
        self._broken = False
        self.stats["multiway_solved_hands"] += 1
        self.me = obs.seat if seat is None else seat
        self.villain = next(s for s, alive in enumerate(obs.in_hand) if alive and s != self.me)
        self.big_blind = obs.big_blind
        size = len(obs.stacks)
        self.order = tuple(sorted((self.me, self.villain), key=lambda s: (s - obs.button_seat - 1) % size))
        self.post_player = {s: k for k, s in enumerate(self.order)}
        label = {name: s for s, name in obs.seat_positions.items()}
        self.blinds = {label["SB"]: self.big_blind / 2, label["BB"]: self.big_blind}
        self.start_stack = dict.fromkeys(obs.seat_positions, 0.0)
        paid = self._committed(obs.history)
        self.start_stack.update({s: obs.stacks[s] + paid[s] for s in self.order})
        self.processed = sum(a.street == Street.PREFLOP for a in obs.history)
        line = self._ring_line(obs) if self.ring else None
        self.ranges = []
        for s in self.order:
            solved = self.preflop_range(obs, s) if self.preflop_range else line.range(s) if line else None
            if solved is None:
                self.ranges.append(estimated_range(obs, s))
            else:
                self.stats["ring_ranges"] += 1
                top = max(float(solved.max()), 1e-9)
                self.ranges.append(np.maximum(expand_classes(dict(zip(CLASSES, solved / top))), 0.005))
        self.range_street = Street.PREFLOP
        self.spot, self.spot_node, self.spot_street, self.pending, self._gate, self._handed = None, 0, None, None, None, None

    def _ring_line(self, obs: Observation) -> RingLine | None:
        """This hand's preflop actions in the six-handed solution, if there is one near this stack depth."""
        size = len(obs.stacks)
        seats = sorted(obs.seat_positions, key=lambda s: (s - obs.button_seat - 1) % size)
        raised = [a.seat for a in obs.history if a.street == Street.PREFLOP and a.type is ActionType.RAISE]
        paid = dict.fromkeys(seats, 0.0)
        paid.update({s: obs.stacks[s] + obs.bets[s] for s in seats})
        rivals = [paid[s] for s in (raised or seats) if s != obs.seat] or [paid[s] for s in seats if s != obs.seat]
        depth = min(paid[obs.seat], max(rivals)) / obs.big_blind
        solution = ring_solution(depth)
        if solution is None or not 0.6 < depth / solution.stack < 1.7:
            return None
        return follow(solution, obs.history, seats, obs.big_blind)

    def _ring_decision(self, obs: Observation) -> Action | None:
        line = self._ring_line(obs)
        if line is None or line.broken:
            return None
        node = line.solution.nodes[line.node]
        if node.player < 0 or node.player != line.position[obs.seat]:
            return None
        k = CLASSES.index(hand_class(obs.hole_cards))
        probs = dict(zip(node.actions, line.solution.strategy(line.node)[:, k].tolist()))
        return self._drawn(probs, self._sample(probs), lambda a: self._ring_action(obs, line, node, a))

    def _ring_action(self, obs: Observation, line: RingLine, node, label: str) -> Action:
        if label == "raise":
            amount = node.amounts[node.actions.index(label)]
            if node.raises:  # keep the solved multiple of the bet we face
                target = amount / max(node.bets) * obs.current_bet
            else:
                target = (amount + len(line.limpers)) * obs.big_blind
            if not obs.can(ActionType.RAISE):
                return check_or_call(obs)
            return Action(ActionType.RAISE, int(round(max(obs.min_raise_to, min(obs.max_raise_to, target)))))
        return self._to_action(obs, label, 0.0, preflop=True)

    def _committed(self, history: tuple[ActionRecord, ...]) -> dict[int, float]:
        """Chips each player has put in over the whole hand."""
        total = dict.fromkeys(self.start_stack, 0.0)
        bets = {**total, **self.blinds}
        current = Street.PREFLOP
        for a in history:
            if a.street != current:
                total = {s: total[s] + bets[s] for s in total}
                bets, current = dict.fromkeys(total, 0.0), a.street
            if a.type in (ActionType.BET, ActionType.RAISE):
                bets[a.seat] = a.amount
            elif a.type is ActionType.CALL:
                bets[a.seat] += a.amount
        return {s: total[s] + bets[s] for s in total}

    def _preflop(self, stack_bb: float) -> PreflopSolution:
        return preflop_solution(stack_bb, self.preflop_iterations, self.realization, self.measured_preflop, self.pf_rake)

    # --- decisions ---------------------------------------------------------------

    def _decide(self, obs: Observation) -> Action:
        self._own = combo_index(obs.hole_cards)  # every solve from here on keeps our hand, however unlikely it is
        try:
            return self._choose(obs)
        finally:
            self._own = None

    def _choose(self, obs: Observation) -> Action:
        self._process(obs)
        if obs.street == Street.PREFLOP:
            node = self.preflop.tree.nodes[self.pf_node]
            if node.kind != DECISION or node.player != self.pre_player[self.me]:
                raise RuntimeError("preflop tree out of sync")
            values = self._preflop_values(hand_class(obs.hole_cards))
            probs = self._refine(obs, self.preflop, self.pf_node, self.preflop.strategy(self.pf_node, hand_class(obs.hole_cards)), values)
            label = self._sample(probs)
            self._note_luck(values, probs, label)
            self.pending = ("pre", self.pf_node, node.actions.index(label))
            return self._drawn(probs, label, lambda a: self._to_action(
                obs, a, node.amounts[node.actions.index(a)], preflop=True, tree_call_level=max(node.bets)))
        self._enter_street(obs.street, obs.board)
        if self._known(obs.street):
            self.stats["answered"] += 1
        else:
            state = self._street_state(obs.history, len(obs.history), obs)
            self.spot, self.spot_node, self.spot_street = self._solve(
                obs.board, state, to_act=self.post_player[self.me]), 0, obs.street
            self.stats["solves"] += 1
        spot, at = self.spot, self.spot_node
        values = self._spot_values(spot, self._own, at)
        probs = self._refine(obs, spot, at, spot.strategy(at, self._own), values)
        label = self._sample(probs)
        if values:
            self._note_luck(values, probs, label)
        self.pending = ("post", spot, at, label)
        node = spot.tree.nodes[at]
        return self._drawn(probs, label, lambda a: self._to_action(
            obs, a, node.amounts[node.actions.index(a)], preflop=False))

    def _refine(self, obs: Observation, spot, at: int, probs: dict[str, float], values: dict[str, float]) -> dict[str, float]:
        """Hook for subclasses: other odds for our actions at node ``at`` of ``spot`` than the solution's."""
        return probs

    def _known(self, street: Street) -> bool:
        """Whether the solution we hold answers the opponent's last action on this street: it is our turn in it, and our
        hand is in it. (Answers to bets the solution hardly ever makes are as good as the others.)"""
        spot, at = self.spot, self.spot_node
        if not self.respond or spot is None or self.spot_street != street:
            return False
        node, me = spot.tree.nodes[at], self.post_player[self.me]
        return (at > 0 and node.kind == DECISION and node.player == me
                and (self._own is None or self._own in spot.combos[me]))

    @staticmethod
    def _drawn(probs: dict[str, float], label: str, action) -> Action:
        """The action of the drawn ``label``, with its odds."""
        return with_odds(action(label), [(action(a), max(0.0, p)) for a, p in probs.items() if p > 0])

    def _preflop_values(self, label: str) -> dict[str, float]:
        """Expected chips of each action at the current preflop node for one hand class."""
        solver = self.preflop.solver
        node = self.preflop.tree.nodes[self.pf_node]
        me = node.player
        reach_o = self.preflop.range_after(self.pf_path, 1 - me)
        k = CLASSES.index(label)
        mass = solver.payoffs.mass(me, reach_o)[k]
        if mass <= 0:
            return {a: 0.0 for a in node.actions}
        return {a: solver._values(child, me, reach_o, False)[k] / mass * self.scale
                for a, child in zip(node.actions, node.children)}

    def _spot_values(self, spot: SpotSolution, combo: int, at: int = 0) -> dict[str, float]:
        """Expected chips of each action at node ``at`` for our combo in a solved spot (empty if not in range)."""
        solver = spot.solver
        node = spot.tree.nodes[at]
        me = node.player
        where = np.flatnonzero(spot.combos[me] == combo)
        if not len(where):
            return {}
        reach_o = solver.average_reach(1 - me)[at] if at else solver.ranges[1 - me]
        mass = solver.payoffs.mass(me, reach_o)[where[0]]
        if mass <= 0:
            return {}
        return {a: solver._values(child, me, reach_o, False)[where[0]] / mass
                for a, child in zip(node.actions, node.children)}

    def _sample(self, probs: dict[str, float]) -> str:
        r, acc = self.rng.random(), 0.0
        labels = list(probs)
        total = sum(max(0.0, p) for p in probs.values()) or 1.0
        for label in labels:
            acc += max(0.0, probs[label]) / total
            if r < acc:
                return label
        return labels[-1]

    def _to_action(self, obs: Observation, label: str, amount: float, preflop: bool,
                   tree_call_level: float = 0.0) -> Action:
        if label == "fold":
            return Action.fold() if obs.can(ActionType.FOLD) else check_or_call(obs)
        if label in ("check", "call"):
            return check_or_call(obs)
        if label == "allin":
            return all_in(obs)
        kind = ActionType.RAISE if obs.can(ActionType.RAISE) else ActionType.BET
        if not obs.can(kind):
            return check_or_call(obs)
        if preflop:
            actual_level = obs.current_bet
            tree_level = tree_call_level * self.scale
            target = amount * self.scale
            if tree_level > self.big_blind and actual_level > 0:  # re-raise: keep the solved multiple
                target = amount / tree_call_level * actual_level
        else:
            target = amount
        target = int(round(max(obs.min_raise_to, min(obs.max_raise_to, target))))
        return Action(kind, target)

    # --- history processing --------------------------------------------------------

    def _process(self, obs: Observation) -> None:
        history = obs.history
        while self.processed < len(history):
            k = self.processed
            a = history[k]
            if a.street == Street.PREFLOP:
                self._process_preflop(a)
            else:
                self._enter_street(a.street, obs.board[: 2 + a.street])
                self._process_postflop(obs, k, a)
            self.processed += 1

    def _process_preflop(self, a: ActionRecord) -> None:
        if a.seat != self.me and a.type is ActionType.RAISE and not a.all_in:
            self._take_size(a.amount / self.scale)
        node = self.preflop.tree.nodes[self.pf_node]
        if a.seat == self.me and self.pending and self.pending[0] == "pre" and self.pending[1] == self.pf_node:
            idx = self.pending[2]
        else:
            amount = a.amount / self.scale if a.type in (ActionType.BET, ActionType.RAISE) else 0.0
            near = [i for i, (label, t) in enumerate(zip(node.actions, node.amounts))
                    if label.startswith("raise") and t / 1.15 < amount < t * 1.15 and not a.all_in]
            # A size like the solved one is that one: between it and all-in, a few in a hundred would count as all-in.
            idx = near[0] if near else self._map_action(self.preflop.tree, self.pf_node, a, amount)
        self.pf_path.append((self.pf_node, idx))
        self.pf_node = node.children[idx]
        self.pending = None

    def _take_size(self, amount: float) -> None:
        """The opponent raises to ``amount`` (tree chips): if we solved another size, solve again with this one."""
        sizing = with_size(self.preflop, self.pf_path, self.pf_node, amount)
        if sizing is None:
            return
        solution = self._resolve_size(sizing)
        node, path = 0, []
        for _, a in self.pf_path:  # the same actions, in the new tree
            path.append((node, a))
            node = solution.tree.nodes[node].children[a]
        if any(label.startswith("raise") for label in solution.tree.nodes[node].actions):
            self.preflop, self.pf_path, self.pf_node = solution, path, node
            self.stats["preflop_sizes"] += 1

    def _resolve_size(self, sizing: Sizing) -> PreflopSolution:
        key = (round(self.preflop.stack / TREE_BB), self.preflop_iterations, self.realization, self.measured_preflop,
               sizing, tuple(a for _, a in self.pf_path), self.preflop.rake)
        if key not in _SIZE_CACHE:
            while len(_SIZE_CACHE) >= SIZES_KEPT:
                _SIZE_CACHE.pop(next(iter(_SIZE_CACHE)))
            _SIZE_CACHE[key] = resolve_size(self.preflop, self.pf_path, sizing, self.preflop_iterations, self.realization,
                                            self.measured_preflop)
        return _SIZE_CACHE[key]

    def _enter_street(self, street: Street, board: tuple[int, ...]) -> None:
        if self.ranges is None:
            ranges = [np.zeros(1326), np.zeros(1326)]
            for seat, pre in self.pre_player.items():
                reach = self.preflop.range_after(self.pf_path, pre)
                ranges[self.post_player[seat]] = expand_classes(dict(zip(CLASSES, reach)))
            self.ranges = ranges
        if street != self.range_street:
            mask = card_mask(board)
            spot, villain = self.spot, self.post_player[self.villain]
            self._gate, handed, self._handed = None, self._handed, None
            if handed is not None and len(board) == 5:
                self._gate = _point(), handed
            elif self.gate and spot is not None and len(board) == len(spot.board) + 1:
                came = self.gate * spot.given[villain]
                if len(board) == 5:  # what came through the gate of the turn may be here too
                    self._gate = _point(), river_gate(spot, self.spot_node, villain, came if spot.extra is None else np.maximum(came, spot.extra), board[-1])
                elif self.turn_gate:
                    self._gate = _point(), turn_gate(spot, self.spot_node, villain, came, board[-1], even=False)
            self.ranges = [r * mask for r in self.ranges]
            self.range_street = street
            self.spot = None

    def _process_postflop(self, obs: Observation, k: int, a: ActionRecord) -> None:
        actor = self.post_player[a.seat]
        if a.seat == self.me and self.pending and self.pending[0] == "post":
            _, spot, node, label = self.pending
            idx = spot.tree.nodes[node].actions.index(label)
            self._apply(spot, node, idx, actor)
            self.pending = None
            return
        spot, node = self.spot, self.spot_node
        ours = a.seat == self.me  # only when following another player's hand: its action, from the solution it used
        usable = self._known(a.street) if ours else (
            spot is not None and self.spot_street == a.street and spot.tree.nodes[node].kind == DECISION
            and spot.tree.nodes[node].player == actor)
        board, state = obs.board[: 2 + a.street], self._street_state(obs.history, k, obs)
        if not usable:
            node = 0
            tree = build_street(state["pot"], state["bets"], state["behind"], actor, self.sizing, self.big_blind,
                                state["acted"], state["raises"], state["last_raise"])
            spot = self._solve(board, state, to_act=actor,
                               sizing=None if ours else self._exact_sizing(tree, 0, a, state["raises"]))
            self.stats["solves"] += 1
            self.spot_street = a.street
        elif exact := None if ours else self._exact_sizing(spot.tree, node, a, state["raises"]):
            if self._gate and self._gate[1] and _point(state) != self._gate[0]:
                gate = self._gate[1]
                self._gate = _point(state), (river_gate if len(board) == 5 else turn_gate)(spot, node, gate.player, gate.extra)
            spot, node = self._solve(board, state, to_act=actor, sizing=exact), 0
            self.stats["solves"] += 1
        idx = self._map_action(spot.tree, node, a, a.amount if a.type in (ActionType.BET, ActionType.RAISE) else 0.0)
        self._apply(spot, node, idx, actor)

    def _apply(self, spot: SpotSolution, node: int, idx: int, actor: int) -> None:
        probs = spot.full_strategy(node)[idx]
        if actor == self.post_player[self.villain] and self.villain_floor > 0:
            probs = np.maximum(probs, self.villain_floor)
        updated = self.ranges[actor] * probs
        if updated.sum() > 1e-9 * self.ranges[actor].sum():
            self.ranges[actor] = updated
        else:  # an action the solution never takes: keep the range rather than empty it
            self.stats["off_model"] += 1
        self.spot = spot
        self.spot_node = spot.tree.nodes[node].children[idx]

    def _exact_sizing(self, tree: StreetTree, node_id: int, a: ActionRecord, raises: int) -> Sizing | None:
        """Our bet sizes with the size of this bet in place of the nearest one (no slower to solve); None if a solved
        size is close to it. ``raises``: bets and raises so far, for a street with more of them than we solve."""
        if not self.exact_sizes or a.type not in (ActionType.BET, ActionType.RAISE):
            return None
        node = tree.nodes[node_id]
        level, mine = node.bets[1 - node.player], node.bets[node.player]
        pot = max(tree.pot + 2 * level, 1e-9)
        x = (a.amount - level) / pot
        solved = [(t - level) / pot for t, name in zip(node.amounts, node.actions)
                  if name.startswith(BETS) or name == "allin"]
        if x <= 0 or a.amount <= mine or any(1 / SIMILAR < x / max(y, 1e-9) < SIMILAR for y in solved):
            return None
        self.stats["exact_sizes"] += 1
        x = round(x, 3)
        if level > 0:
            # the answer comes from this solution too: after a tiny raise, leave a normal re-raise in it
            return replace(self.sizing, raises=(x,) if x >= 0.5 else (x, *self.sizing.raises),
                           max_raises=max(self.sizing.max_raises, raises + 1))
        near = min(self.sizing.bets, key=lambda b: abs(math.log(b / x)), default=None)
        return replace(self.sizing, bets=tuple(b for b in self.sizing.bets if b != near) + (x,))

    def _map_action(self, tree: StreetTree, node_id: int, a: ActionRecord, amount: float) -> int:
        node = tree.nodes[node_id]
        labels = node.actions
        if a.type is ActionType.FOLD:
            return labels.index("fold") if "fold" in labels else labels.index("check")
        if a.type in (ActionType.CHECK, ActionType.CALL):
            for label in ("call", "check") if a.type is ActionType.CALL else ("check", "call"):
                if label in labels:
                    return labels.index(label)
        sizes = [(i, node.amounts[i]) for i, label in enumerate(labels) if label.startswith(("bet", "raise")) or label == "allin"]
        if not sizes:
            self.stats["off_tree"] += 1
            return labels.index("call") if "call" in labels else labels.index("check")
        if a.all_in and "allin" in labels:
            return labels.index("allin")
        b_p, b_o = node.bets[node.player], node.bets[1 - node.player]
        pot = tree.pot + b_p + b_o + (b_o - b_p)

        def frac(t: float) -> float:
            return (t - b_o) / max(pot, 1e-9)

        x = frac(amount)
        sizes.sort(key=lambda s: s[1])
        if self.exact_sizes:  # a size that is not close to a solved one was put into the tree
            return min(sizes, key=lambda s: abs(math.log(max(frac(s[1]), 1e-9) / max(x, 1e-9))))[0]
        below = [s for s in sizes if frac(s[1]) <= x]
        above = [s for s in sizes if frac(s[1]) >= x]
        if not below:
            return above[0][0]
        if not above:
            return below[-1][0]
        lo, hi = below[-1], above[0]
        if lo[0] == hi[0]:
            return lo[0]
        if not math.isclose(frac(lo[1]), x, rel_tol=0.05) and not math.isclose(frac(hi[1]), x, rel_tol=0.05):
            self.stats["translated"] += 1
        return lo[0] if self.rng.random() < pseudo_harmonic(x, frac(lo[1]), frac(hi[1])) else hi[0]

    # --- game state ------------------------------------------------------------------

    def _street_state(self, history: tuple[ActionRecord, ...], upto: int, obs: Observation) -> dict[str, Any]:
        """Pot, bets, chips behind and betting status just before ``history[upto]``
        (or now, if ``upto == len(history)``), for the street that action is on."""
        street = history[upto].street if upto < len(history) else obs.street
        committed = dict.fromkeys(self.start_stack, 0.0)
        bets = dict.fromkeys(self.start_stack, 0.0)
        bets.update(self.blinds)
        current = Street.PREFLOP
        acted = dict.fromkeys(self.start_stack, False)
        raises, last_raise = 0, 0.0
        for a in history[:upto]:
            if a.street != current:
                for s in committed:
                    committed[s] += bets[s]
                bets = dict.fromkeys(self.start_stack, 0.0)
                acted = dict.fromkeys(self.start_stack, False)
                raises, last_raise, current = 0, 0.0, a.street
            if a.type in (ActionType.BET, ActionType.RAISE):
                other = max(bets.values())
                last_raise = max(last_raise, a.amount - other)
                bets[a.seat] = a.amount
                raises += 1
            elif a.type is ActionType.CALL:
                bets[a.seat] += a.amount
            acted[a.seat] = True
        if current != street:  # first action of a new street
            for s in committed:
                committed[s] += bets[s]
            bets = dict.fromkeys(self.start_stack, 0.0)
            acted = dict.fromkeys(self.start_stack, False)
            raises, last_raise = 0, 0.0
        p0, p1 = self.order
        return {
            "pot": sum(committed.values()),  # includes players who folded preflop
            "bets": (bets[p0], bets[p1]),
            "behind": (self.start_stack[p0] - committed[p0] - bets[p0], self.start_stack[p1] - committed[p1] - bets[p1]),
            "acted": (acted[p0], acted[p1]),
            "raises": raises,
            "last_raise": last_raise,
            "rake": table_rake(obs, self.count_rake),
        }

    def _solve(self, board: tuple[int, ...], state: dict[str, Any], to_act: int, locks=None,
               sizing: Sizing | None = None) -> SpotSolution:
        turn = self.turn_lookahead and len(board) == 4
        flop = self.deep_flop if len(board) == 3 else None
        gate = self._gate[1] if self._gate and len(board) > 3 and _point(state) == self._gate[0] else None
        self.stats["gated"] += gate is not None
        iterations = (flop[2] if flop else self.lookahead_iterations if turn
                      else self.river_iterations if len(board) == 5 else self.postflop_iterations)
        return solve_spot(
            tuple(board), (self.ranges[0], self.ranges[1]), state["pot"], state["bets"], state["behind"], to_act,
            sizing or self.sizing, self.big_blind, state["acted"], state["raises"], state["last_raise"],
            iterations=iterations, samples=100 if flop else self.flop_samples,
            min_weight=0.0 if flop or turn else self.min_weight, drop=UNLIKELY if flop or turn else 0.0,
            locks=locks if locks is not None else self._locks(to_act),
            lookahead=turn, river_cards=self.river_cards, leaf_model=self.leaf_model, deep=flop[:2] if flop else None,
            keep=(self.post_player[self.me], self._own) if self._own is not None else None,
            others=bool(flop or turn), gate=gate, rake=state.get("rake", NO_RAKE), river_sizing=self.river_menu if turn else None,
            planned=bool(flop) and self.long_flop,
        )

    def _locks(self, to_act: int):
        """Hook for exploitative subclasses: node locks for the opponent."""
        return None
