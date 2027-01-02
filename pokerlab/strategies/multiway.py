"""Solves pots with three or more players on the flop while playing (``solver.multiway``).

``BlueprintStrategy`` uses this with ``multiway=S``: from street ``S`` on (1 flop,
2 turn, 3 river) such pots are solved live instead of played from the stored
strategy. On earlier streets it steps in only where the stored strategy has no
answer: too many players, unusual bet sizes, one raise too many.

Each decision solves the current street from its start, with everyone's real
actions, sizes and stacks in the tree, and plays the average strategy at the
node we are at. The ranges at the start of a street follow each player's
actions so far: before the flop from the blueprint (or the player's observed
looseness, where it has no range), after it from the stored strategy or
another solve, whichever fits the actions. Once only two players are left at the
start of a street, the heads-up solver takes over from those ranges.

Flop and turn solves expect a round of betting on the next street
(``solver.ahead``); with ``ahead=False`` they expect the hand to be checked down.

With ``gate`` a river also reckons with hands the others should not hold after the turn, as heads-up rivers do (``solver.gate``):
they come along if the river pays them more than our turn solution did. Also where the third player folded on the turn.

With ``thorough`` turns and rivers with three players are solved for longer, and turns tell more hands apart on the river (``LONG``).
Flops with three expect a raise and an all-in on the turn (``expected``). Flops with five or six players are then solved as well,
instead of played by simple rules; with wide ranges that takes up to 20 seconds with five and up to 90 with six on one core.
"""

from __future__ import annotations

import numpy as np

from pokerlab.agents.heuristics import check_or_call, check_or_fold, raise_to
from pokerlab.engine.actions import Action, ActionType, with_odds
from pokerlab.engine.observations import Observation, Street
from pokerlab.solver.ahead import NEXT, NEXT_RAISED, AheadSolver
from pokerlab.solver.gate import after_several
from pokerlab.solver.multiway import MultiSizing, MultiwaySolver
from pokerlab.solver.preflop import CLASSES
from pokerlab.solver.ranges import card_mask, combo_index, expand_classes
from pokerlab.strategies.gto import estimated_range, table_rake

RAISES = (ActionType.BET, ActionType.RAISE)
LONG = {Street.TURN: (240, 200), Street.RIVER: (300, None)}  # ``thorough``: rounds, and groups of hands on the next street
FLOOR = 0.01  # a range keeps this share of every hand after each action: our model of players is never exact


def sizing(street: int, players: int) -> MultiSizing:
    """Fewer sizes with more players or cards to come: the tree grows quickly."""
    if players > 3:
        return MultiSizing(bets=(0.7,), max_raises=1, all_in=1.0)
    return MultiSizing(bets=(0.5, 1.0) if street == Street.RIVER else (0.65,))


def expected(street: int, players: int, thorough: bool = False) -> MultiSizing:
    """The betting a solve expects on the next street. With three players on the flop a raise plays better too (it gives up 5.0% of the pot
    instead of 6.5%, measured heads-up), but takes 2.1 times as long: only with ``thorough``. With four players it takes up to 4.5 times as long."""
    return NEXT_RAISED if players == 3 and (thorough or street == Street.TURN) else NEXT


class MultiwayPlay:
    def __init__(self, table, iterations: int = 60, max_players: int | None = None, ahead: bool = True, gate: float = 0.0,
                 thorough: bool = False) -> None:
        self.table = table  # the BlueprintStrategy that asks
        self.iterations, self.max_players, self.ahead = iterations, max_players or (6 if thorough else 4), ahead
        self.thorough = thorough
        self.hand_id: int | None = None
        self.known: dict[int, dict[int, np.ndarray]] = {}  # street -> range of each seat at its start
        self.gate = gate  # weight of the hands that may come along on a river, next to the expected range
        self.promised: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # seat -> those hands and what each was worth, for this river

    # --- the hand so far ---------------------------------------------------------------

    @staticmethod
    def _paid(obs: Observation, street: int) -> dict[int, float]:
        """Chips each seat has put in before ``street``."""
        seats = sorted(obs.seat_positions, key=lambda s: (s - obs.button_seat - 1) % len(obs.stacks))
        total, bets, now = dict.fromkeys(seats, 0.0), dict.fromkeys(seats, 0.0), Street.PREFLOP
        bets[seats[0]], bets[seats[1]] = float(obs.game.small_blind), float(obs.big_blind)
        for a in obs.history:
            if a.street >= street:
                break
            if a.street != now:
                total = {s: total[s] + bets[s] for s in seats}
                bets, now = dict.fromkeys(seats, 0.0), a.street
            if a.type is ActionType.CALL:
                bets[a.seat] += a.amount
            elif a.type in RAISES:
                bets[a.seat] = a.amount
        return {s: total[s] + bets[s] for s in seats}

    @staticmethod
    def _players(obs: Observation, street: int) -> list[int]:
        """Seats still in at the start of ``street``, first to act first."""
        out = {a.seat for a in obs.history if a.type is ActionType.FOLD and a.street < street}
        return [s for s in sorted(obs.seat_positions, key=lambda s: (s - obs.button_seat - 1) % len(obs.stacks))
                if s not in out]

    def _path(self, obs: Observation, street: int, seats: list[int], paid: dict[int, float]) -> tuple:
        now, path = dict(paid), []
        for a in obs.history:
            if a.street != street:
                continue
            if a.type is ActionType.CALL:
                now[a.seat] += a.amount
            elif a.type in RAISES:
                now[a.seat] = paid[a.seat] + a.amount
            kind = "fold" if a.type is ActionType.FOLD else "raise" if a.type in RAISES else "call"
            path.append((seats.index(a.seat), kind, now[a.seat]))
        return tuple(path)

    # --- ranges ------------------------------------------------------------------------

    def _flop_range(self, obs: Observation, seat: int) -> np.ndarray:
        table = self.table
        solved = table._preflop_range(obs, seat)
        guess = estimated_range(obs, seat)
        if solved is None or solved.max() <= 0:
            return guess
        solved = np.maximum(expand_classes(dict(zip(CLASSES, solved / solved.max()))), 0.005)
        lean = getattr(table.search, "range_lean", None)  # as ExploitStrategy does in heads-up pots
        weight = lean(obs, seat) if lean and seat != obs.seat else 0.0
        if not weight:
            return solved
        mixed = (1 - weight) * solved / solved.sum() + weight * guess / guess.sum()
        return mixed / mixed.max()

    def ranges(self, obs: Observation, street: int) -> dict[int, np.ndarray]:
        """Every remaining player's range at the start of ``street``."""
        if obs.hand_id != self.hand_id:
            self.hand_id, self.known, self.promised = obs.hand_id, {}, {}
        if street not in self.known:
            if street == Street.FLOP:
                found = {s: self._flop_range(obs, s) for s in self._players(obs, street)}
            else:
                found = self._after(obs, street - 1)
            live = card_mask(obs.board[: 2 + street])
            self.known[street] = {s: r * live for s, r in found.items()}
        return self.known[street]

    def _after(self, obs: Observation, street: int) -> dict[int, np.ndarray]:
        """Ranges once ``street`` is over."""
        before = self.ranges(obs, street)
        stay = self._players(obs, street + 1)
        played, solver = self.table.street_play(obs, street) if street < self.table.multiway else None, None
        if played is None:
            solver, seats = self.solve(obs, street)
            end = solver.trail[-1]
            played = {s: np.zeros(1326) for s in seats}
            for k, s in enumerate(seats):
                played[s][solver.combos[k]] = solver.reach_to(end, k)
        out = {}
        for s in stay:
            r = before[s] * np.maximum(played.get(s, 1.0), FLOOR)
            top = max(r.max(), 1e-12)
            out[s] = r / top
            if self.gate and street == Street.TURN and isinstance(solver, AheadSolver):
                worth = solver.worth(end, obs.board[4], seats.index(s))
                if worth is not None:
                    self.promised[s] = self.gate * before[s] / top * card_mask(obs.board[:5]), worth
        return out

    # --- decisions ---------------------------------------------------------------------

    def solve(self, obs: Observation, street: int) -> tuple[MultiwaySolver, list[int]]:
        ranges, seats, paid = self.ranges(obs, street), self._players(obs, street), self._paid(obs, street)
        # The hand we hold is solved however unlikely it is; the solver leaves out hands below half of this.
        mine, held = ranges[obs.seat], combo_index(obs.hole_cards)
        mine[held] = max(mine[held], FLOOR * mine.max())
        whole = self._whole(obs)
        path = self._path(obs, street, seats, paid)
        first = path[0][0] if path else seats.index(obs.seat)
        ahead = self.ahead and street < Street.RIVER
        options = {"next_sizing": expected(street, len(seats), self.thorough)} if ahead else {}
        rounds, groups = self.iterations, None
        if self.thorough and len(seats) == 3:
            rounds, groups = LONG.get(street, (rounds, groups))
        if ahead and groups:
            options["groups"] = groups
        if street == Street.RIVER and self.promised:
            options["gates"] = {seats.index(s): known for s, known in self.promised.items() if s != obs.seat and s in seats}
            self.table.stats["multiway gated"] += 1
        solver = (AheadSolver if ahead else MultiwaySolver)(
            obs.board[: 2 + street], [ranges[s] for s in seats], [paid[s] for s in seats], [whole[s] for s in seats],
            sum(paid.values()) - sum(paid[s] for s in seats), first, sizing(street, len(seats)), obs.big_blind, path,
            min_weight=5e-3, runs=6 if ahead and len(seats) == 3 else 3, seed=len(obs.history),
            rake=table_rake(obs, self.table.count_rake), **options)
        solver.iterate(rounds)
        self.table.stats["multiway solves"] += 1
        return solver, seats

    def _whole(self, obs: Observation) -> dict[int, float]:
        """Every seat's stack at the start of the hand."""
        paid = self._paid(obs, obs.street + 1)
        return {s: obs.stacks[s] + paid[s] for s in paid}

    def decide(self, obs: Observation) -> Action | None:
        """Our action, or None if this pot is not ours to solve."""
        seats = self._players(obs, obs.street)
        if not 2 <= len(seats) <= self.max_players:
            return None
        if len(seats) == 2:
            if self.table.search is None:
                return None
            ranges, other = self.ranges(obs, obs.street), next(s for s in seats if s != obs.seat)
            known = self.promised.get(other) if obs.street == Street.RIVER else None
            self.table.search.take_over(obs, ranges, after_several(seats.index(other), *known) if known else None)
            return self.table.search.decide(obs)
        solver, seats = self.solve(obs, obs.street)
        node = solver.nodes[solver.trail[-1]]
        if node.player != seats.index(obs.seat):
            raise RuntimeError("multiway tree out of step")
        probs = solver.strategy(solver.trail[-1])[:, combo_index(obs.hole_cards)]
        probs = np.where(probs < self.table.min_probability, 0, probs)
        k = self.table.rng.choices(range(len(probs)), weights=probs.tolist())[0]
        self.table.stats[f"multiway {obs.street.name.lower()}"] += 1

        def action(k: int) -> Action:
            if node.actions[k] == "fold":
                return check_or_fold(obs)
            if node.actions[k] == "call" or not (obs.can(ActionType.BET) or obs.can(ActionType.RAISE)):
                return check_or_call(obs)
            return raise_to(obs, node.amounts[k] - solver.start[node.player])

        return with_odds(action(k), [(action(j), float(p)) for j, p in enumerate(probs) if p > 0])
