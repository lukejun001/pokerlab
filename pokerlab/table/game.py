"""A play-money table where people and bots sit together.

``play_hand`` runs every hand, exactly as in the simulations. A person's seat is
an agent whose ``act`` waits for a click; everyone else's screen is drawn from
the public part of the ``Observation`` each player gets on its turn. Cards that a
player may not see are never put in that player's ``view``.

Everyone starts every hand with at least ``stack`` chips (short stacks are topped
up), and finished hands go to a JSON-lines file with the luck of the board cards
taken out of the results (``analysis.luck``).

Bots remember players by seat. When a used seat goes to somebody else, all bots
start with a clean memory, so nobody is played on another person's habits.
"""

from __future__ import annotations

import json
import random
import secrets
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from pokerlab.agents import create_agent
from pokerlab.analysis.luck import luck_adjustments
from pokerlab.engine.actions import Action, ActionType, InvalidActionError, validate
from pokerlab.engine.cards import CATEGORY_NAMES, card_str, evaluate
from pokerlab.engine.game import HandResult, play_hand
from pokerlab.engine.observations import GameInfo, Observation, Street
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.simulation.controller import PublicStatsTracker

# What the page may seat: key -> (label, name at the table, strategy). A fixed list, because a strategy can also
# be an import path, and nobody on the web gets to choose one of those.
BOTS = {
    "exploit": ("PokerLab (reads opponents)", "PokerLab", "exploit"),
    "steady": ("PokerLab (ignores habits)", "Steady", "exploit?max_lock=0&exploit_preflop=false"),
    "tag": ("Simple: tight and aggressive", "Tight", "archetype:TAG"),
    "lag": ("Simple: loose and aggressive", "Loose", "archetype:LAG"),
    "station": ("Simple: calls too much", "Caller", "archetype:CallingStation"),
}
MAX_SEATS = 6  # the solved strategies cover tables of two to six
AWAY = 45.0  # seconds without a sign of a browser before its player is dealt out
VERBS = {ActionType.FOLD: "folds", ActionType.CHECK: "checks", ActionType.CALL: "calls",
         ActionType.BET: "bets", ActionType.RAISE: "raises to"}


class TableError(ValueError):
    """Something a player asked for that the table cannot do; the message is shown to them."""


@dataclass
class Player:
    name: str
    kind: str  # "person" or a key of BOTS
    token: str = ""  # proves that a request comes from this person
    stack: int = 0
    hands: int = 0
    won: int = 0  # chips won or lost so far, without top-ups
    lucky: float = 0.0  # how much of that was luck of the board cards
    sitting_out: bool = False
    leaving: bool = False
    seen: float = field(default_factory=time.monotonic)
    misses: int = 0  # turns in a row that ran out of time
    agent: object = None

    @property
    def person(self) -> bool:
        return self.kind == "person"


@dataclass
class Turn:
    number: int
    seat: int
    seen: Observation
    deadline: float
    action: Action | None = None


def passive(obs: Observation) -> Action:
    return Action.check() if obs.can(ActionType.CHECK) else Action.fold()


class Table:
    """All state is guarded by ``self.changed`` (a condition that also wakes waiting browsers)."""

    def __init__(self, seats: int = MAX_SEATS, stack_bb: int = 100, think: float = 60.0, pace: float = 1.0,
                 out: str | Path | None = None, small_blind: int = 50, big_blind: int = 100) -> None:
        if not 2 <= seats <= MAX_SEATS:
            raise ValueError(f"a table has 2 to {MAX_SEATS} seats")
        if stack_bb < 2 or think <= 0:
            raise ValueError("the stack and the time to think must be positive")
        self.size, self.stack, self.think, self.pace = seats, stack_bb * big_blind, think, pace
        self.game = GameInfo(num_seats=seats, small_blind=small_blind, big_blind=big_blind, starting_stack=self.stack,
                             rake_percentage=0.0, rake_cap=None, no_flop_no_drop=True, mode="continuous")
        self.rake = make_rake_function(SimulationConfig(rake={"percentage": 0.0, "cap": None}).rake_config())
        self.out = Path(out) if out else None
        self.key, self.host = secrets.token_urlsafe(9), secrets.token_urlsafe(18)
        self.invite = ""  # the address friends open; set by the server
        self.changed = threading.Condition(threading.RLock())
        self.version = 0
        self.players: dict[int, Player] = {}
        self.used: set[int] = set()  # seats that bots may remember somebody in
        self.forget = False
        self.tracker = PublicStatsTracker()
        self.turn: Turn | None = None
        self.turns = 0
        self.hand: dict | None = None  # the public side of the current or last hand
        self.cards: dict[int, tuple[int, int]] = {}
        self.hand_id = 0
        self.button: int | None = None
        self.closed = False

    # --- who sits where ----------------------------------------------------------------

    def _free_seat(self) -> int:
        free = [s for s in range(self.size) if s not in self.players]
        if not free:
            raise TableError("The table is full.")
        return min(free, key=lambda s: (s in self.used, s))  # a fresh seat costs nobody's memory

    def _name(self, wanted: str) -> str:
        name = " ".join("".join(c for c in wanted if c.isprintable()).split())[:16] or "Guest"
        taken, base, k = {p.name.lower() for p in self.players.values()}, name, 2
        while name.lower() in taken:
            name, k = f"{base} {k}", k + 1
        return name

    def _sit(self, player: Player) -> int:
        seat = self._free_seat()
        self.players[seat] = player
        player.stack = self.stack
        if seat in self.used:
            self.forget = True
        self._bump()
        return seat

    def join(self, name: str) -> tuple[int, str]:
        with self.changed:
            player = Player(self._name(name), "person", token=secrets.token_urlsafe(18))
            return self._sit(player), player.token

    def add_bot(self, kind: str) -> int:
        if kind not in BOTS:
            raise TableError("There is no such bot.")
        with self.changed:
            player = Player(self._name(BOTS[kind][1]), kind)
            player.agent = self._bot(player)
            return self._sit(player)

    def _bot(self, player: Player):
        return create_agent("Experimental", player.name, secrets.token_hex(8), {"strategy": BOTS[player.kind][2]})

    def find(self, token: str | None) -> int | None:
        """The seat this token belongs to. Tokens are long and random, and compared in constant time."""
        if not token:
            return None
        for seat, p in self.players.items():
            if p.person and not p.leaving and secrets.compare_digest(p.token.encode(), token.encode()):
                return seat
        return None

    def leave(self, seat: int) -> None:
        with self.changed:
            if seat not in self.players:
                raise TableError("Nobody sits there.")
            if self._playing(seat):
                self.players[seat].leaving = True  # folds, and goes when the hand is over
            else:
                del self.players[seat]
            self._bump()

    def sit_out(self, seat: int, out: bool) -> None:
        with self.changed:
            self.players[seat].sitting_out, self.players[seat].misses = out, 0
            self._bump()

    def _playing(self, seat: int) -> bool:
        return bool(self.hand and self.hand["phase"] == "play" and seat in self.hand["seats"])

    # --- a person's turn ---------------------------------------------------------------

    def ask(self, obs: Observation) -> Action:
        """Wait for this person's click; out of time means check or fold."""
        with self.changed:
            player = self.players[obs.seat]
            if player.leaving or player.sitting_out:
                return passive(obs)
            self.turns += 1
            turn = self.turn = Turn(self.turns, obs.seat, obs, time.monotonic() + self.think)
            self._bump()
            while turn.action is None and not (player.leaving or player.sitting_out or self.closed):
                left = turn.deadline - time.monotonic()
                if left <= 0:
                    break
                self.changed.wait(left)
            self.turn = None
            player.misses = 0 if turn.action else player.misses + 1
            if player.misses >= 2:
                player.sitting_out = True
            self._bump()
            return turn.action or passive(obs)

    def act(self, seat: int, number: int, kind: str, amount: int | None = None) -> None:
        with self.changed:
            turn = self.turn
            if turn is None or turn.seat != seat or turn.number != number or turn.action:
                raise TableError("It is not your turn any more.")
            try:
                action = Action(ActionType(kind), amount if kind in ("bet", "raise") else None)
                turn.action = validate(action, turn.seen.legal_actions, turn.seen.min_raise_to, turn.seen.max_raise_to)
            except (InvalidActionError, ValueError) as exc:
                raise TableError(f"That is not possible here: {exc}") from None
            self.changed.notify_all()

    # --- hands -------------------------------------------------------------------------

    def run(self) -> None:
        """Deal hands until ``close``."""
        while not self.closed:
            seats = self._next_seats()
            if seats is None:
                continue
            try:
                shown = self._play(seats)
            except Exception as exc:  # a broken hand is called off: nobody wins or loses
                print(f"hand {self.hand_id} was called off: {type(exc).__name__}: {exc}", file=sys.stderr)
                with self.changed:
                    self.hand, self.cards, self.turn = None, {}, None
                    self._bump()
                shown = False
            self._sleep(6.0 if shown else 3.0)

    def close(self) -> None:
        with self.changed:
            self.closed = True
            self._bump()

    def _next_seats(self) -> list[int] | None:
        with self.changed:
            for seat in [s for s, p in self.players.items() if p.leaving]:
                del self.players[seat]
                self._bump()
            now = time.monotonic()
            ready = [s for s, p in sorted(self.players.items())
                     if not p.person or not p.sitting_out and now - p.seen < AWAY]
            if len(ready) < 2 or not any(self.players[s].person for s in ready):
                if self.hand:
                    self.hand, self.cards = None, {}
                    self._bump()
                self.changed.wait(1.0)
                return None
            if self.forget:
                self.tracker, self.used, self.forget = PublicStatsTracker(), set(), False
                for p in self.players.values():
                    if not p.person:
                        p.agent = self._bot(p)
            later = [s for s in ready if self.button is not None and s > self.button]
            self.button = min(later or ready)
            self.hand_id += 1
            self.used |= set(ready)
            for s in ready:
                self.players[s].stack = max(self.players[s].stack, self.stack)
            return ready

    def _play(self, seats: list[int]) -> bool:
        """One hand. Returns whether cards were shown at the end."""
        with self.changed:
            stacks = {s: self.players[s].stack for s in seats}
            who = {s: self.players[s] for s in seats}

        def dealt(cards):
            with self.changed:
                self.cards = cards

        result = play_hand(
            agents={s: _Watched(self, who[s], who) for s in seats}, seats=seats, button_seat=self.button, stacks=stacks,
            game=self.game, rake_function=self.rake, deck_rng=random.SystemRandom(), hand_id=self.hand_id,
            player_stats=self.tracker.snapshot, on_deal=dealt)
        self._finish(result, who)
        return bool(result.shown_cards)

    def _show(self, obs: Observation, who: dict[int, Player]) -> None:
        """Draw the table as the player to act sees it, without its cards."""
        with self.changed:
            names = {s: p.name for s, p in who.items()}
            last = {a.seat: VERBS[a.type] + (f" {a.amount:,}" if a.amount else "") for a in obs.history
                    if a.street == obs.street or a.type is ActionType.FOLD}
            self.hand = {
                "phase": "play", "id": obs.hand_id, "seats": sorted(obs.seat_positions), "who": who,
                "positions": dict(obs.seat_positions), "button": obs.button_seat, "board": list(obs.board),
                "pot": obs.pot, "bets": list(obs.bets), "stacks": list(obs.stacks), "in_hand": list(obs.in_hand),
                "all_in": list(obs.all_in), "to_act": obs.seat, "last": last,
                "log": self._log(obs.history, obs.board, names), "shown": {}, "won": {},
            }
            self._bump()

    @staticmethod
    def _log(history, board, names) -> list[list]:
        lines, street = [], Street.PREFLOP
        for a in history:
            while street < a.street:
                street = Street(street + 1)
                lines.append(["street", street.name.capitalize(), [card_str(c) for c in board[: 2 + street]]])
            lines.append(["act", names[a.seat], VERBS[a.type] + (f" {a.amount:,}" if a.amount else "")
                          + (" (all-in)" if a.all_in else "")])
        while len(board) > (0 if street == Street.PREFLOP else 2 + street):
            street = Street(street + 1)
            lines.append(["street", street.name.capitalize(), [card_str(c) for c in board[: 2 + street]]])
        return lines

    def _finish(self, r: HandResult, who: dict[int, Player]) -> None:
        shown, names = dict(r.shown_cards), {s: p.name for s, p in who.items()}
        early = bool(shown) and set(shown) == set(r.showdown_seats)  # nobody mucked: turn the cards up before the rest of the board
        with self.changed:
            h = self.hand
            h.update(to_act=None, bets=[0] * self.size, pot=max(h["pot"], sum(r.winnings.values())),
                     last={s: t for s, t in h["last"].items() if t == "folds"},
                     in_hand=[s in r.showdown_seats or s in r.winnings for s in range(self.size)])
            seen = len(h["board"])
        for n in (3, 4, 5):
            if seen < n <= len(r.board):
                with self.changed:
                    h.update(board=list(r.board[:n]), log=self._log(r.actions, r.board[:n], names),
                             shown=shown if early else {})
                    self._bump()
                self._sleep(1.3)
        try:
            luck = luck_adjustments(r, self.game.small_blind, self.game.big_blind)
        except Exception as exc:  # only a statistic
            print(f"no luck estimate for hand {r.hand_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
            luck = {}
        with self.changed:
            log = self._log(r.actions, r.board, names)
            for s in sorted(r.winnings, key=r.winnings.get, reverse=True):
                made = f" with {CATEGORY_NAMES[evaluate((*shown[s], *r.board)) >> 20]}" if s in shown and len(r.board) == 5 else ""
                log.append(["win", names[s], f"wins {r.winnings[s]:,}{made}"])
            h.update(phase="over", board=list(r.board), log=log, shown=shown, won=dict(r.winnings), net=dict(r.net),
                     stacks=[r.final_stacks.get(s, 0) for s in range(self.size)])
            for s, p in who.items():
                p.stack = r.final_stacks[s]
                p.hands, p.won, p.lucky = p.hands + 1, p.won + r.net[s], p.lucky + luck.get(s, 0.0)
            self.tracker.update(r)
            self._bump()
        record = r.public_record()
        for p in who.values():
            if p.agent:
                p.agent.observe_hand(record)
        for e in r.errors:
            print(f"hand {r.hand_id}: {e}", file=sys.stderr)
        self._save(r, who, luck)

    def _save(self, r: HandResult, who: dict[int, Player], luck: dict[int, float]) -> None:
        if not self.out:
            return
        self.out.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out, "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "hand": r.hand_id, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "button": r.button_seat,
                "big_blind": self.game.big_blind,
                "players": {s: {"name": p.name, "kind": p.kind, "cards": [card_str(c) for c in r.hole_cards[s]],
                                "stack": r.starting_stacks[s], "net": r.net[s], "luck": round(luck.get(s, 0.0), 1)}
                            for s, p in who.items()},
                "board": [card_str(c) for c in r.board], "shown": sorted(r.shown_cards), "errors": r.errors,
                "actions": [[a.seat, a.street.name.lower(), a.type.value, a.amount] for a in r.actions],
            }) + "\n")

    def _sleep(self, seconds: float) -> None:
        """Give people time to look; ends early when the table closes."""
        end = time.monotonic() + seconds * self.pace
        with self.changed:
            while not self.closed and (left := end - time.monotonic()) > 0:
                self.changed.wait(left)

    # --- what a browser gets -----------------------------------------------------------

    def _bump(self) -> None:
        self.version += 1
        self.changed.notify_all()

    def wait(self, since: int, seconds: float) -> None:
        """Return once there is something newer than ``since``, or after ``seconds``."""
        end = time.monotonic() + seconds
        with self.changed:
            while self.version == since and not self.closed and (left := end - time.monotonic()) > 0:
                self.changed.wait(left)

    def view(self, token: str | None = None, host: bool = False) -> dict:
        """The table as one browser may see it: its own cards and nobody else's, until they are shown."""
        with self.changed:
            me, bb = self.find(token), self.game.big_blind
            if me is not None:
                self.players[me].seen = time.monotonic()
            now, h = time.monotonic(), self.hand
            seats = []
            for s in range(self.size):
                p = self.players.get(s)
                playing = bool(h and p and h["who"].get(s) is p)  # not somebody who left during the hand
                if p is None:
                    seats.append(None)
                    continue
                cards = None
                if playing and s == me and s in self.cards:
                    cards = [card_str(c) for c in self.cards[s]]
                elif playing and s in h["shown"]:
                    cards = [card_str(c) for c in h["shown"][s]]
                seats.append({
                    "name": p.name, "person": p.person, "stack": h["stacks"][s] if playing else p.stack,
                    "bet": h["bets"][s] if playing else 0, "dealt": playing, "in_hand": playing and h["in_hand"][s],
                    "all_in": playing and h["all_in"][s], "position": h["positions"].get(s, "") if playing else "",
                    "last": h["last"].get(s, "") if playing else "", "won": h["won"].get(s, 0) if playing else 0,
                    "cards": cards, "sitting_out": p.sitting_out, "leaving": p.leaving,
                    "away": p.person and now - p.seen > AWAY,
                    "hands": p.hands, "won_bb": p.won / bb, "fair_bb": (p.won - p.lucky) / bb,
                })
            turn = None
            if self.turn and self.turn.seat == me and not self.turn.action:
                o = self.turn.seen
                turn = {"number": self.turn.number, "legal": sorted(a.value for a in o.legal_actions), "to_call": o.to_call,
                        "min": o.min_raise_to, "max": o.max_raise_to, "pot": o.pot, "current_bet": o.current_bet}
            return {
                "version": self.version, "size": self.size, "small_blind": self.game.small_blind, "big_blind": bb,
                "me": me, "host": host, "seats": seats, "turn": turn,
                "seconds": round(max(0.0, self.turn.deadline - now), 1) if self.turn else None, "think": self.think,
                "hand": {"id": h["id"], "phase": h["phase"], "button": h["button"], "pot": h["pot"], "to_act": h["to_act"],
                         "board": [card_str(c) for c in h["board"]], "log": h["log"]} if h else None,
                "bots": {k: v[0] for k, v in BOTS.items()} if host else None, "invite": self.invite if host else None,
            }


class _Watched:
    """A seat for ``play_hand``: shows everyone the table, then lets the bot or the person decide."""

    def __init__(self, table: Table, player: Player, who: dict[int, Player]) -> None:
        self.table, self.player, self.who = table, player, who

    def act(self, obs: Observation) -> Action:
        self.table._show(obs, self.who)
        if self.player.person:
            return self.table.ask(obs)
        started = time.monotonic()
        action = self.player.agent.act(obs)
        self.table._sleep(max(0.0, 0.8 - (time.monotonic() - started)))  # slow enough to follow
        return action
