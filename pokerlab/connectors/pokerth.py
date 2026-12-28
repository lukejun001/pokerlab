"""Seat pokerlab bots at a PokerTH table (pokerth.net, an open-source poker game).

A bot logs in to a PokerTH server like any other player and sees exactly what a
player's program is sent. The network protocol (version 5.1) is a stream of
protocol-buffer messages, each after its length in four bytes. Only the few
messages a player needs are used here, by their field numbers, so there is no
generated code and nothing extra to install.

``Mirror`` follows one hand from those messages and turns each of our turns into
a pokerlab ``Observation``. ``Bot`` answers them with a pokerlab agent. ``Room``
keeps one table open: it creates it, hands it to the first person who joins (who
then has PokerTH's own Start button) and sits the bots down.

Use it with a server of your own: servers run by other people have their own
rules about bots.
"""

from __future__ import annotations

import json
import socket
import struct
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

from pokerlab.engine.actions import Action, ActionType, validate
from pokerlab.engine.cards import card_str
from pokerlab.engine.game import seat_order
from pokerlab.engine.observations import (
    ActionRecord,
    GameInfo,
    Observation,
    PublicHandRecord,
    Street,
    position_labels,
)
from pokerlab.simulation.controller import PublicStatsTracker

PORT = 7234
VERSION, BUILD = (5, 1), 0x01020006  # protocol, and the program version we answer for: type 1, 2.0.6

# Message types. The body of type t is field t + 1 of the envelope.
ANNOUNCE, INIT, INIT_ACK = 1, 2, 6
GAME_UPDATE, GAME_JOINED, GAME_LEFT = 14, 15, 16
INFO_REQUEST, INFO_REPLY = 18, 19
JOIN, CREATE, JOIN_ACK, JOIN_FAILED, PLAYER_JOINED, REMOVED, LEAVE = 21, 22, 24, 25, 26, 29, 31
START, START_ACK, GAME_START, HAND_START, TURN, ACT, REJECTED, ACTED = 36, 37, 38, 40, 41, 42, 43, 44
FLOP, TURN_CARD, RIVER, ALL_IN_CARDS, END_SHOWN, END_HIDDEN, END_GAME, NEW_ID = 45, 46, 47, 48, 49, 50, 53, 54
TIMEOUT_WARNING, RESET_TIMEOUT, ERROR = 67, 68, 73

FOLD, CHECK, CALL, BET, RAISE, ALL_IN = 1, 2, 3, 4, 5, 6  # PokerTH's actions
SMALL_BLIND, BIG_BLIND = 4, 5  # "streets" that mark the blinds; 0-3 are the real ones
NO_MONEY = 2  # seat state: out of the game
CLOSED = 3  # game mode


class PokerTHError(RuntimeError):
    pass


# --- protocol buffers, as much as is needed ---------------------------------------------


def _varint(n: int) -> bytes:
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def pack(*fields: tuple[int, object]) -> bytes:
    """``(number, value)`` pairs to bytes. Values: int, bool, str or bytes (also a packed message)."""
    out = bytearray()
    for number, value in fields:
        if isinstance(value, int):
            out += _varint(number << 3) + _varint(int(value))
        else:
            data = value.encode() if isinstance(value, str) else value
            out += _varint(number << 3 | 2) + _varint(len(data)) + data
    return bytes(out)


class Message:
    """A received message: field number -> values, read as ints or as nested messages on demand."""

    def __init__(self, data: bytes) -> None:
        self.data, self.fields = data, {}
        i = 0
        while i < len(data):
            tag, i = self._read(i)
            if tag & 7 == 0:
                value, i = self._read(i)
            elif tag & 7 == 2:
                size, i = self._read(i)
                value, i = data[i:i + size], i + size
                if len(value) < size:
                    raise PokerTHError("cut-off message")
            else:
                raise PokerTHError(f"unexpected wire type {tag & 7}")
            self.fields.setdefault(tag >> 3, []).append(value)

    def _read(self, i: int) -> tuple[int, int]:
        value = shift = 0
        while i < len(self.data):
            byte = self.data[i]
            value |= (byte & 127) << shift
            shift, i = shift + 7, i + 1
            if byte < 128:
                return value, i
        raise PokerTHError("cut-off message")

    def __contains__(self, number: int) -> bool:
        return number in self.fields

    def int(self, number: int, default: int = 0) -> int:
        return self.fields[number][-1] if number in self.fields else default

    def ints(self, number: int) -> list[int]:
        """A repeated number, packed or not."""
        out = []
        for value in self.fields.get(number, []):
            if isinstance(value, bytes):
                inner, i = Message(b""), 0
                inner.data = value
                while i < len(value):
                    n, i = inner._read(i)
                    out.append(n)
            else:
                out.append(value)
        return out

    def text(self, number: int) -> str:
        return self.fields[number][-1].decode("utf-8", "replace") if number in self.fields else ""

    def all(self, number: int) -> list[Message]:
        return [Message(v) for v in self.fields.get(number, [])]

    def sub(self, number: int) -> Message:
        return Message(self.fields.get(number, [b""])[-1])


def card(n: int) -> int:
    """PokerTH counts cards by suit (diamonds, hearts, spades, clubs), deuce to ace; pokerlab by rank."""
    if not 0 <= n < 52:
        raise PokerTHError(f"no such card: {n}")
    return n % 13 * 4 + (1, 2, 3, 0)[n // 13]


# --- a connection -----------------------------------------------------------------------


class Client:
    """One logged-in player. ``send`` may be called from any thread, ``receive`` from one."""

    def __init__(self, name: str, host: str = "127.0.0.1", port: int = PORT, timeout: float = 10.0) -> None:
        self.name, self.id, self.closed = name, 0, False
        self._buffer, self._lock = bytearray(), threading.Lock()
        self.socket = socket.create_connection((host, port), timeout)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            self.wait_for(ANNOUNCE, timeout)
            self.send(INIT, (1, pack((1, VERSION[0]), (2, VERSION[1]))), (2, BUILD), (5, 2), (6, name))
            self.id = self.wait_for(INIT_ACK, timeout).int(2)
        except BaseException:
            self.close()
            raise

    def send(self, kind: int, *fields: tuple[int, object]) -> None:
        data = pack((1, kind), (kind + 1, pack(*fields)))
        with self._lock:
            self.socket.sendall(struct.pack(">I", len(data)) + data)

    def receive(self, timeout: float | None = None) -> tuple[int, Message] | None:
        """The next message, or None if there is none in time. Raises ``PokerTHError`` once the connection is gone."""
        end = None if timeout is None else time.monotonic() + timeout
        while True:
            if len(self._buffer) >= 4:
                size = struct.unpack(">I", self._buffer[:4])[0]
                if size > 1 << 20:
                    raise PokerTHError(f"a message of {size} bytes")
                if len(self._buffer) >= 4 + size:
                    message = Message(bytes(self._buffer[4:4 + size]))
                    del self._buffer[:4 + size]
                    kind = message.int(1)
                    if kind == TIMEOUT_WARNING:  # "are you still there?"
                        self.send(RESET_TIMEOUT)
                    return kind, message.sub(kind + 1)
            left = None if end is None else end - time.monotonic()
            if left is not None and left <= 0:
                return None
            try:
                self.socket.settimeout(left)
                data = self.socket.recv(65536)
            except TimeoutError:
                return None
            except OSError as exc:
                raise PokerTHError(f"{self.name}: connection lost ({exc})") from None
            if not data:
                raise PokerTHError(f"{self.name}: the server closed the connection")
            self._buffer += data

    def wait_for(self, kind: int, timeout: float = 10.0) -> Message:
        """Skip to the next message of this kind."""
        end = time.monotonic() + timeout
        while (left := end - time.monotonic()) > 0 and (got := self.receive(left)):
            if got[0] == kind:
                return got[1]
            if got[0] == ERROR:
                raise PokerTHError(f"{self.name}: the server refused (reason {got[1].int(1)})")
            if got[0] == JOIN_FAILED:
                raise PokerTHError(f"{self.name}: could not join (reason {got[1].int(2)})")
        raise PokerTHError(f"{self.name}: no answer from the server")

    def close(self) -> None:
        self.closed = True
        try:
            self.socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.socket.close()


# --- one hand ---------------------------------------------------------------------------


class Mirror:
    """A hand rebuilt from what the server tells everyone. Seats are positions in PokerTH's seat list."""

    def __init__(self, hand_id: int, dealt: list[int], button: int, stacks: list[int], me: int,
                 hole: tuple[int, int], small_blind: int, starting_stack: int) -> None:
        n = len(stacks)
        self.id, self.button, self.me, self.hole = hand_id, button, me, hole
        self.start, self.stacks = list(stacks), list(stacks)
        self.bets, self.paid = [0] * n, [0] * n  # this street, and finished streets
        self.board: list[int] = []
        self.street = Street.PREFLOP
        self.order = seat_order(dealt, button)  # left of the button first; heads-up the button is the small blind
        self.folded: set[int] = set()
        self.history: list[ActionRecord] = []
        self.shown: dict[int, tuple[int, int]] = {}
        self.flop: tuple[int, ...] = ()
        self.positions = MappingProxyType(dict(zip(self.order, position_labels(len(self.order)))))
        self.game = GameInfo(num_seats=n, small_blind=small_blind, big_blind=2 * small_blind,
                             starting_stack=starting_stack, rake_percentage=0.0, rake_cap=None,
                             no_flop_no_drop=True, mode="continuous")
        self.raise_by = 2 * small_blind

    def acted(self, seat: int, street: int, action: int, bet: int, stack: int, raise_by: int) -> None:
        """``bet`` is this player's total on this street, ``stack`` what is left behind."""
        before, high = self.bets[seat], max(self.bets)
        self.bets[seat], self.stacks[seat], self.raise_by = bet, stack, raise_by
        if street in (SMALL_BLIND, BIG_BLIND):
            return
        if action == FOLD:
            self.folded.add(seat)
            kind, amount = ActionType.FOLD, 0
        elif action == CHECK:
            kind, amount = ActionType.CHECK, 0
        elif bet > high:
            kind, amount = ActionType.RAISE if high else ActionType.BET, bet
        else:
            kind, amount = ActionType.CALL, bet - before
        self.history.append(ActionRecord(seat, self.street, kind, amount, stack == 0 and kind is not ActionType.FOLD))

    def deal(self, *cards: int) -> None:
        self.board += cards
        self.street = Street(self.street + 1)
        self.paid = [p + b for p, b in zip(self.paid, self.bets)]
        self.bets = [0] * len(self.bets)
        self.raise_by = self.game.big_blind
        if self.street == Street.FLOP:
            self.flop = self.left

    @property
    def left(self) -> tuple[int, ...]:
        return tuple(s for s in self.order if s not in self.folded)

    @property
    def pot(self) -> int:
        return sum(self.paid) + sum(self.bets)

    def observation(self, previous: tuple[PublicHandRecord, ...] = (), stats=MappingProxyType({})) -> Observation:
        me, high = self.me, max(self.bets)
        stack = self.stacks[me]
        to_call = min(stack, high - self.bets[me])
        legal = {ActionType.FOLD, ActionType.CALL} if to_call else {ActionType.CHECK}
        low = top = None
        if stack > to_call and any(self.stacks[s] for s in self.left if s != me):
            legal.add(ActionType.RAISE if high else ActionType.BET)
            top = self.bets[me] + stack
            low = min(high + max(self.raise_by, self.game.big_blind), top)
        seats = range(len(self.stacks))
        inside = tuple(s in self.left for s in seats)
        return Observation(
            hand_id=self.id, seat=me, hole_cards=self.hole, board=tuple(self.board), street=self.street, pot=self.pot,
            stack=stack, stacks=tuple(self.stacks[s] if s in self.order else 0 for s in seats), bets=tuple(self.bets),
            in_hand=inside, all_in=tuple(inside[s] and self.stacks[s] == 0 for s in seats), button_seat=self.button,
            position=self.positions[me], position_index=self.order.index(me), num_players=len(self.order),
            legal_actions=frozenset(legal), to_call=to_call, min_raise_to=low, max_raise_to=top,
            history=tuple(self.history), seat_positions=self.positions, game=self.game, previous_hands=previous,
            player_stats=stats)

    def request(self, action: Action) -> tuple[int, int]:
        """The action as PokerTH wants it: its number, and the chips to add (not the total)."""
        stack = self.stacks[self.me]
        if action.type is ActionType.FOLD:
            return FOLD, 0
        if action.type is ActionType.CHECK:
            return CHECK, 0
        if action.type is ActionType.CALL:
            kind, chips = CALL, max(self.bets) - self.bets[self.me]
        else:
            kind, chips = BET if action.type is ActionType.BET else RAISE, action.amount - self.bets[self.me]
        return (ALL_IN, stack) if chips >= stack else (kind, chips)

    def record(self, final: list[int]) -> PublicHandRecord:
        return PublicHandRecord(
            hand_id=self.id, button_seat=self.button, seats=self.order, board=tuple(self.board),
            actions=tuple(self.history), shown_cards=MappingProxyType(dict(self.shown)),
            net=MappingProxyType({s: final[s] - self.start[s] for s in self.order}), rake=0)


# --- a bot at the table -----------------------------------------------------------------


class Bot:
    """Plays one seat. ``make`` builds the agent; it is called again when the people at the table change, so that
    nobody is played on another person's habits (agents remember players by seat)."""

    def __init__(self, client: Client, make: Callable[[], object], out: Path | None = None) -> None:
        self.client, self.make, self.out = client, make, out
        self.game = 0
        self.seats: list[int] = []  # player ids in seat order
        self.known: list[int] = []  # the players the agent remembers
        self.money: dict[int, int] = {}
        self.start_money = 0
        self.agent = None
        self.hand: Mirror | None = None
        self.hands = 0
        self.previous: list[PublicHandRecord] = []
        self.tracker = PublicStatsTracker()
        self.problems: list[str] = []
        self.slowest = 0.0

    def join(self, game: int) -> None:
        self.client.send(JOIN, (1, game))

    def leave(self) -> None:
        if self.game:
            self.client.send(LEAVE, (1, self.game))

    def run(self) -> None:
        """Play until the connection ends."""
        while not self.client.closed:
            try:
                got = self.client.receive(30.0)
            except PokerTHError as exc:
                if not self.client.closed:
                    self._problem(str(exc))
                return
            if got:
                try:
                    self.handle(*got)
                except Exception as exc:  # a hand we cannot follow must not end the evening
                    self._problem(f"message {got[0]}: {type(exc).__name__}: {exc}")

    def _problem(self, text: str) -> None:
        self.problems.append(text)
        print(f"{self.client.name}: {text}", file=sys.stderr, flush=True)

    def handle(self, kind: int, m: Message) -> None:
        h = self.hand
        if kind == JOIN_ACK:
            self.game, self.start_money = m.int(1), m.sub(3).int(13)
        elif kind == REMOVED:
            self.game, self.hand = 0, None
        elif kind == START:
            self.client.send(START_ACK, (1, self.game))
        elif kind == GAME_START:
            self.seats = m.ints(3)
            self.money = dict.fromkeys(self.seats, self.start_money)
            if self.agent is None or self.known and self.seats != self.known:
                self.agent = self.make()
                self.previous, self.tracker = [], PublicStatsTracker()
            self.known = list(self.seats)
        elif kind == NEW_ID:  # somebody came back after losing the connection
            old, new = m.int(1), m.int(2)
            self.seats = [new if p == old else p for p in self.seats]
            self.known = [new if p == old else p for p in self.known]
            if old in self.money:
                self.money[new] = self.money.pop(old)
        elif kind == HAND_START:
            self._deal(m)
        elif h is None:
            return
        elif kind == ACTED:
            h.acted(self.seats.index(m.int(2)), m.int(3), m.int(4), m.int(5), m.int(6), m.int(8))
        elif kind == FLOP:
            h.deal(card(m.int(2)), card(m.int(3)), card(m.int(4)))
        elif kind in (TURN_CARD, RIVER):
            h.deal(card(m.int(2)))
        elif kind == ALL_IN_CARDS:
            for p in m.all(2):
                h.shown[self.seats.index(p.int(1))] = card(p.int(2)), card(p.int(3))
        elif kind == TURN and m.int(2) == self.client.id:
            self._act(m.int(3))
        elif kind == REJECTED:
            self._problem(f"hand {h.id}: the server refused action {m.int(3)} with {m.int(4)} chips (reason {m.int(5)})")
            kind = CHECK if max(h.bets) == h.bets[h.me] else FOLD
            if m.int(5) != 2 and m.int(3) != kind:  # 2: not our turn any more
                self._send(m.int(2), kind, 0)
        elif kind == END_SHOWN:
            for r in m.all(2):
                seat = self.seats.index(r.int(1))
                self.money[r.int(1)] = r.int(6)
                # The server sends everybody's cards, folded ones too. Only what a table would show is looked at.
                if r.int(5) and seat in h.left:
                    h.shown[seat] = card(r.int(2)), card(r.int(3))
            self._finish()
        elif kind == END_HIDDEN:
            for seat, stack in enumerate(h.stacks):
                self.money[self.seats[seat]] = stack
            self.money[m.int(2)] = m.int(4)
            self._finish()

    def _deal(self, m: Message) -> None:
        self.hand = None
        states, cards = m.ints(5), m.sub(2)
        dealt = [i for i, state in enumerate(states) if state != NO_MONEY]
        me = self.seats.index(self.client.id)
        self.hands += 1
        if me not in dealt or len(dealt) < 2:
            return
        # The button may be left on the empty seat of somebody who just went out. Then the last to act counts as button.
        after = self.seats.index(m.int(6)) + 1
        button = max(dealt, key=lambda s: (s - after) % len(self.seats))
        self.hand = Mirror(self.hands, dealt, button, [self.money.get(p, 0) for p in self.seats],
                           me, (card(cards.int(1)), card(cards.int(2))), m.int(4), self.start_money)

    def _act(self, street: int) -> None:
        started = time.monotonic()
        obs = self.hand.observation(tuple(self.previous), self.tracker.snapshot)
        try:
            action = validate(self.agent.act(obs), obs.legal_actions, obs.min_raise_to, obs.max_raise_to)
        except Exception as exc:
            self._problem(f"hand {self.hand.id}: {type(exc).__name__}: {exc}")
            action = Action.check() if obs.can(ActionType.CHECK) else Action.fold()
        self.slowest = max(self.slowest, time.monotonic() - started)
        self._send(street, *self.hand.request(action))

    def _send(self, street: int, kind: int, chips: int) -> None:
        self.client.send(ACT, (1, self.game), (2, self.hands), (3, street), (4, kind), (5, chips))

    def _finish(self) -> None:
        h, self.hand = self.hand, None
        final = [self.money[p] for p in self.seats]
        if sum(final[s] for s in h.order) != sum(h.start[s] for s in h.order):
            self._problem(f"hand {h.id}: chips do not add up, {[h.start[s] for s in h.order]} became "
                          f"{[final[s] for s in h.order]}")
        record = h.record(final)
        self.previous = [*self.previous[-9:], record]
        self.tracker.update(SimpleNamespace(actions=record.actions, seats=record.seats, flop_seats=h.flop,
                                            showdown_seats=h.left if len(h.left) > 1 else ()))
        self.agent.observe_hand(record)
        if self.out:
            self.out.parent.mkdir(parents=True, exist_ok=True)
            with open(self.out, "a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "bot": self.client.name, "hand": h.id, "seat": h.me,
                    "cards": [card_str(c) for c in h.hole], "button": h.button, "big_blind": h.game.big_blind,
                    "stacks": {s: h.start[s] for s in h.order}, "net": dict(record.net),
                    "board": [card_str(c) for c in h.board],
                    "shown": {s: [card_str(c) for c in cards] for s, cards in h.shown.items()},
                    "actions": [[a.seat, a.street.name.lower(), a.type.value, a.amount] for a in h.history]}) + "\n")


# --- the table --------------------------------------------------------------------------


class Room:
    """Keeps a table called ``name`` open for people, with the bots at it.

    PokerTH gives the Start button to whoever created the table, and to the next player when that one leaves. So a
    helper creates it and leaves as soon as somebody joins. When the last person has gone, a new table is opened.
    """

    def __init__(self, name: str, bots: list[Bot], seats: int = 6, stack_bb: int = 100, think: int = 60,
                 small_blind: int = 50, host: str = "127.0.0.1", port: int = PORT) -> None:
        self.name, self.bots = name, bots
        self.info = pack((1, name), (2, 1), (3, seats), (4, 1), (5, 1000), (7, 3), (9, 8), (10, 5), (11, think),
                         (12, small_blind), (13, stack_bb * 2 * small_blind), (15, True))  # blinds stay as they are
        self.client = Client("Host", host, port)
        self.game = 0
        self.people: set[int] = set()

    def run(self) -> None:
        while not self.client.closed:
            try:
                for _ in self.evening():
                    pass
            except PokerTHError as exc:
                if self.client.closed:
                    return
                print(f"table: {exc}", file=sys.stderr, flush=True)
                if "connection" in str(exc):
                    return
                time.sleep(2.0)

    def evening(self) -> Iterator[str]:
        """One table from opening to closing; yields what happens, for tests."""
        c, bots = self.client, {b.client.id for b in self.bots}
        c.send(CREATE, (1, self.info))
        self.game, self.people = c.wait_for(JOIN_ACK).int(1), set()
        yield "open"
        while not self.people:
            got = c.receive(30.0)
            if got and got[0] == PLAYER_JOINED and got[1].int(2) != c.id:
                self.people.add(got[1].int(2))
            elif got and got[0] == REMOVED:
                return
        c.send(LEAVE, (1, self.game))
        c.wait_for(REMOVED)
        for b in self.bots:
            b.join(self.game)
        yield "seated"
        while self.people:
            got = c.receive(30.0)
            if not got or got[0] != INFO_REPLY and got[1].int(1) != self.game:
                continue
            kind, m = got
            if kind == GAME_JOINED and m.int(2) not in bots:
                self.people.add(m.int(2))
                c.send(INFO_REQUEST, (1, m.int(2)))
            elif kind == GAME_LEFT:
                self.people.discard(m.int(2))
            elif kind == INFO_REPLY and 2 in m and not m.sub(2).int(2):  # one of PokerTH's own computer players
                self.people.discard(m.int(1))
            elif kind == GAME_UPDATE and m.int(2) == CLOSED:
                return
        for b in self.bots:
            b.leave()
        end = time.monotonic() + 15
        while time.monotonic() < end:  # the name is free again once the old table is gone
            got = c.receive(1.0)
            if got and got[0] == GAME_UPDATE and got[1].int(1) == self.game and got[1].int(2) == CLOSED:
                break
        yield "closed"

    def close(self) -> None:
        for b in self.bots:
            b.client.close()
        self.client.close()
