import json
import random
import shutil
import socket
import struct
import subprocess
import threading
import urllib.error
import urllib.request

import pytest

from pokerlab.connectors import pokerth as P
from pokerlab.connectors.pokerth import Bot, Client, Message, Mirror, PokerTHError, Room, card, pack
from pokerlab.connectors.pokerth_host import GATE, listening
from pokerlab.engine.actions import Action, ActionType
from pokerlab.engine.cards import card_str
from pokerlab.engine.game import play_hand
from pokerlab.engine.observations import GameInfo, Street
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.configurations import SimulationConfig

HAND = {"2d": 0, "Ad": 12, "2h": 13, "Kh": 24, "7s": 31, "2c": 39, "7c": 44, "Tc": 47, "Ac": 51}  # PokerTH's numbers


def test_cards():
    assert {card_str(card(n)): n for n in HAND.values()} == HAND
    assert sorted(card(n) for n in range(52)) == list(range(52))
    with pytest.raises(PokerTHError):
        card(52)


def test_messages_survive_the_round_trip():
    data = pack((1, 300), (2, True), (3, "Zoë"), (4, pack((1, 7))), (5, pack((1, 8))), (5, b""), (6, 0), (6, 1 << 31))
    m = Message(data)
    assert (m.int(1), m.int(2), m.text(3), m.sub(4).int(1), m.ints(6)) == (300, 1, "Zoë", 7, [0, 1 << 31])
    assert [x.int(1, -1) for x in m.all(5)] == [8, -1] and m.int(9, 5) == 5 and 9 not in m
    assert Message(pack((3, b"\x01\xac\x02"))).ints(3) == [1, 300]  # packed
    for cut in range(1, len(data)):
        try:
            Message(data[:cut])
        except PokerTHError:
            pass  # cut off in the middle of a field; never another error


class FakeClient:
    """Records what is sent; ``script`` is what the server says."""

    def __init__(self, name="Me", ident=2, script=()):
        self.name, self.id, self.closed, self.sent, self.script = name, ident, False, [], list(script)

    def send(self, kind, *fields):
        self.sent.append((kind, *(v for _, v in fields)))

    def receive(self, timeout=None):
        kind, *fields = self.script.pop(0)
        return kind, Message(pack(*fields))

    def wait_for(self, kind, timeout=10.0):
        while (got := self.receive())[0] != kind:
            pass
        return got[1]


class Plays:
    def __init__(self, *actions):
        self.actions, self.seen, self.records = list(actions), [], []

    def act(self, obs):
        self.seen.append(obs)
        return self.actions.pop(0)

    def observe_hand(self, record):
        self.records.append(record)


def tell(bot, kind, *fields):
    bot.handle(kind, Message(pack(*fields)))


def acted(bot, who, street, action, bet, left, high, least=100):
    tell(bot, P.ACTED, (1, 9), (2, who), (3, street), (4, action), (5, bet), (6, left), (7, high), (8, least))


def deal(bot, dealer, hole=("Ad", "Ac"), states=(0, 0, 0)):
    tell(bot, P.HAND_START, (1, 9), (2, pack((1, HAND[hole[0]]), (2, HAND[hole[1]]))), (4, 50),
         *((5, s) for s in states), (6, dealer))


def seated(agent, out=None):
    bot = Bot(FakeClient(), lambda: agent, out)
    tell(bot, P.JOIN_ACK, (1, 9), (2, 0), (3, pack((1, "t"), (13, 10_000))))
    tell(bot, P.START, (1, 9))
    tell(bot, P.GAME_START, (1, 9), (2, 1), (3, 1), (3, 2), (3, 3))
    return bot


def test_a_hand(tmp_path):
    agent = Plays(Action.raise_to(900), Action.bet(500), Action.check(), Action.call())
    bot = seated(agent, tmp_path / "hands.jsonl")
    assert bot.client.sent == [(P.START_ACK, 9)]
    deal(bot, dealer=1)
    acted(bot, 2, 4, 0, 50, 9950, 50)
    acted(bot, 3, 5, 0, 100, 9900, 100)
    acted(bot, 1, 0, P.RAISE, 300, 9700, 300, 200)
    tell(bot, P.TURN, (1, 9), (2, 1), (3, 0))  # somebody else's turn
    assert not agent.seen
    tell(bot, P.TURN, (1, 9), (2, 2), (3, 0))
    o = agent.seen[-1]
    assert (o.position, o.to_call, o.pot, o.min_raise_to, o.max_raise_to) == ("SB", 250, 450, 500, 10_000)
    assert o.seat == 1 and [card_str(c) for c in o.hole_cards] == ["Ad", "Ac"]
    assert bot.client.sent[-1] == (P.ACT, 9, 1, 0, P.RAISE, 850)  # chips to add, not the total
    acted(bot, 2, 0, P.RAISE, 900, 9100, 900, 600)
    acted(bot, 3, 0, P.FOLD, 100, 9900, 900, 600)
    acted(bot, 1, 0, P.CALL, 900, 9100, 900, 600)
    tell(bot, P.FLOP, (1, 9), (2, HAND["2d"]), (3, HAND["Kh"]), (4, HAND["7s"]))
    tell(bot, P.TURN, (1, 9), (2, 2), (3, 1))
    o = agent.seen[-1]
    assert (o.street, o.pot, o.to_call, o.min_raise_to, o.max_raise_to) == (Street.FLOP, 1900, 0, 100, 9100)
    assert o.legal_actions == {ActionType.CHECK, ActionType.BET} and o.in_hand == (True, True, False)
    assert bot.client.sent[-1][-2:] == (P.BET, 500)
    acted(bot, 2, 1, P.BET, 500, 8600, 500, 500)
    acted(bot, 1, 1, P.CALL, 500, 8600, 500, 500)
    tell(bot, P.TURN_CARD, (1, 9), (2, HAND["2c"]))
    tell(bot, P.TURN, (1, 9), (2, 2), (3, 2))
    assert bot.client.sent[-1][-3:] == (2, P.CHECK, 0)
    acted(bot, 2, 2, P.CHECK, 0, 8600, 0)
    acted(bot, 1, 2, P.ALL_IN, 8600, 0, 8600, 8600)
    tell(bot, P.TURN, (1, 9), (2, 2), (3, 2))
    o = agent.seen[-1]
    assert o.to_call == 8600 and o.legal_actions == {ActionType.FOLD, ActionType.CALL} and o.all_in == (True, False, False)
    assert bot.client.sent[-1][-2:] == (P.ALL_IN, 8600)  # a call for everything has to be called all-in
    acted(bot, 2, 2, P.ALL_IN, 8600, 0, 8600, 8600)
    tell(bot, P.ALL_IN_CARDS, (1, 9), (2, pack((1, 1), (2, HAND["7c"]), (3, HAND["2h"]))),
         (2, pack((1, 2), (2, HAND["Ad"]), (3, HAND["Ac"]))))
    tell(bot, P.RIVER, (1, 9), (2, HAND["Tc"]))
    tell(bot, P.END_SHOWN, (1, 9), (2, pack((1, 1), (2, HAND["7c"]), (3, HAND["2h"]), (5, 20_100), (6, 20_100))),
         (2, pack((1, 2), (2, HAND["Ad"]), (3, HAND["Ac"]), (5, 0), (6, 0))),
         (2, pack((1, 3), (2, HAND["2d"]), (3, HAND["Kh"]), (5, 0), (6, 9900))))
    r = agent.records[-1]
    assert dict(r.net) == {0: 10_100, 1: -10_000, 2: -100} and len(r.board) == 5 and not bot.problems
    assert set(r.shown_cards) == {0, 1}  # the server also sends the folded hand; nobody at a table would see it
    assert [a.amount for a in r.actions] == [300, 900, 0, 600, 500, 500, 0, 8600, 8600]
    assert bot.tracker.snapshot[0].hands == 1
    saved = json.loads((tmp_path / "hands.jsonl").read_text())
    assert saved["cards"] == ["Ad", "Ac"] and saved["net"]["1"] == -10_000
    # We are out now: hands go on without us, and nothing is asked of the agent.
    deal(bot, dealer=2, states=(0, 2, 0))
    tell(bot, P.TURN, (1, 9), (2, 3), (3, 0))
    assert bot.hand is None and len(agent.seen) == 4


def test_the_winner_without_a_showdown_and_a_button_on_an_empty_seat():
    agent = Plays(Action.fold())
    bot = seated(agent)
    bot.money = {1: 0, 2: 15_000, 3: 15_000}
    deal(bot, dealer=1, states=(2, 0, 0))  # player 1 went out with the button to come
    # Next after the empty seat is player 2: big blind. Player 3 is small blind, so acts first: the button in effect.
    acted(bot, 3, 4, 0, 50, 14_950, 50)
    acted(bot, 2, 5, 0, 100, 14_900, 100)
    assert bot.hand.button == 2 and bot.hand.positions == {1: "BB", 2: "BTN"}
    acted(bot, 3, 0, P.RAISE, 300, 14_700, 300, 200)
    tell(bot, P.TURN, (1, 9), (2, 2), (3, 0))
    assert bot.client.sent[-1][-2:] == (P.FOLD, 0)
    acted(bot, 2, 0, P.FOLD, 100, 14_900, 300, 200)
    tell(bot, P.END_HIDDEN, (1, 9), (2, 3), (3, 400), (4, 15_100))
    assert dict(agent.records[-1].net) == {1: -100, 2: 100} and not bot.problems
    assert bot.money == {1: 0, 2: 14_900, 3: 15_100}


def test_trouble_is_survived(capsys):
    class Broken(Plays):
        def act(self, obs):
            raise ZeroDivisionError("oops")

    bot = seated(Broken())
    deal(bot, dealer=1)
    acted(bot, 2, 4, 0, 50, 9950, 50)
    acted(bot, 3, 5, 0, 100, 9900, 100)
    tell(bot, P.TURN, (1, 9), (2, 2), (3, 0))
    assert bot.client.sent[-1][-2:] == (P.FOLD, 0) and "oops" in bot.problems[-1]
    before = len(bot.client.sent)
    tell(bot, P.REJECTED, (1, 9), (2, 0), (3, P.CALL), (4, 50), (5, 3))
    assert bot.client.sent[-1][-2:] == (P.FOLD, 0) and len(bot.client.sent) == before + 1
    tell(bot, P.REJECTED, (1, 9), (2, 0), (3, P.CALL), (4, 50), (5, 2))  # the turn was over: say nothing more
    tell(bot, P.REJECTED, (1, 9), (2, 0), (3, P.FOLD), (4, 0), (5, 3))
    assert len(bot.client.sent) == before + 1


def test_memory_is_kept_for_the_same_people_only():
    made = []
    bot = Bot(FakeClient(), lambda: made.append(Plays()) or made[-1])
    for seats in ((1, 2), (1, 2), (2, 5), (2, 6)):
        if seats == (2, 6):
            tell(bot, P.NEW_ID, (1, 5), (2, 6))  # player 5 lost the connection and came back as 6
        tell(bot, P.GAME_START, (1, 9), (2, 1), *((3, s) for s in seats))
    assert len(made) == 2


@pytest.mark.parametrize("seats", [2, 3, 6])
def test_the_mirror_sees_what_our_own_engine_shows(seats):
    """The same hands through both: every decision has to look the same to a bot."""
    rng, checked = random.Random(seats), 0
    game = GameInfo(num_seats=6, small_blind=50, big_blind=100, starting_stack=10_000, rake_percentage=0.0,
                    rake_cap=None, no_flop_no_drop=True, mode="continuous")
    rake = make_rake_function(SimulationConfig(rake={"percentage": 0.0, "cap": None}).rake_config())

    def mirror(o):
        start = [s + b for s, b in zip(o.stacks, o.bets)]
        dealt = sorted(o.seat_positions)
        return Mirror(o.hand_id, dealt, o.button_seat, start, o.seat, o.hole_cards, 50, 10_000)

    class Same:
        def act(self, o):
            nonlocal checked
            m = mirror(o)
            m.stacks = m.start = [stacks.get(s, 0) for s in range(6)]
            m.stacks = list(m.stacks)
            for blind, s in zip((4, 5), m.order[:2] if len(m.order) > 2 else m.order[::-1]):
                paid = min(50 * (blind - 3), m.stacks[s])
                m.acted(s, blind, 0, paid, m.stacks[s] - paid, 100)
            for a in o.history:
                while m.street < a.street:
                    m.deal(*o.board[0 if m.street == 0 else 2 + m.street:3 + m.street])
                high, bet, least = max(m.bets), m.bets[a.seat], m.raise_by
                total = a.amount if a.type in (ActionType.BET, ActionType.RAISE) else bet + a.amount
                kind = {ActionType.FOLD: P.FOLD, ActionType.CHECK: P.CHECK, ActionType.CALL: P.CALL}.get(a.type, P.RAISE)
                m.acted(a.seat, int(a.street), kind, total, m.stacks[a.seat] - total + bet, max(least, total - high))
            while m.street < o.street:
                m.deal(*o.board[0 if m.street == 0 else 2 + m.street:3 + m.street])
            seen = m.observation()
            for f in ("hole_cards", "board", "street", "pot", "stack", "stacks", "in_hand", "all_in", "position",
                      "position_index", "num_players", "history", "bets", "to_call", "button_seat"):
                assert getattr(seen, f) == getattr(o, f), f
            assert dict(seen.seat_positions) == o.seat_positions
            if o.min_raise_to is not None:
                assert (seen.min_raise_to, seen.max_raise_to) == (o.min_raise_to, o.max_raise_to)
                assert seen.legal_actions == o.legal_actions
            checked += 1
            up = next((t for t in (ActionType.BET, ActionType.RAISE) if o.can(t)), None)
            if up and rng.random() < 0.3:
                return Action(up, rng.choice([o.min_raise_to, o.max_raise_to, rng.randint(o.min_raise_to, o.max_raise_to)]))
            return Action.check() if o.can(ActionType.CHECK) else Action.fold() if rng.random() < 0.2 else Action.call()

        def observe_hand(self, record):
            pass

    for hand in range(60):
        chairs = sorted(rng.sample(range(6), seats))
        stacks = {s: rng.choice([150, 900, 10_000]) for s in chairs}
        play_hand(agents={s: Same() for s in chairs}, seats=chairs, button_seat=rng.choice(chairs), stacks=stacks,
                  game=game, rake_function=rake, deck_rng=rng, hand_id=hand, strict=True)
    assert checked > 100


def test_a_table_from_opening_to_closing(monkeypatch):
    joined = lambda who: (P.GAME_JOINED, (1, 9), (2, who))  # noqa: E731
    host = FakeClient("Host", 1, [
        (P.JOIN_ACK, (1, 9), (2, 1)), (P.PLAYER_JOINED, (1, 9), (2, 1)), (P.PLAYER_JOINED, (1, 9), (2, 20)),
        (P.REMOVED, (1, 9), (2, 0)), joined(2), joined(21), joined(30),
        (P.INFO_REPLY, (1, 21), (2, pack((1, "Friend"), (2, True)))),
        (P.INFO_REPLY, (1, 30), (2, pack((1, "Computer1"), (2, False)))),
        (P.GAME_LEFT, (1, 8), (2, 21)), (P.GAME_LEFT, (1, 9), (2, 20)), (P.GAME_UPDATE, (1, 9), (2, 2)),
        (P.GAME_LEFT, (1, 9), (2, 21)), (P.GAME_UPDATE, (1, 9), (2, P.CLOSED))])
    monkeypatch.setattr(P, "Client", lambda *a: host)
    bot = Bot(FakeClient(), Plays)
    bot.game = 9
    room = Room("PokerLab", [bot])
    steps = room.evening()
    assert next(steps) == "open" and [s[0] for s in host.sent] == [P.CREATE]
    info = Message(Message(pack((1, host.sent[0][1]))).fields[1][0])
    assert (info.text(1), info.int(3), info.int(11), info.int(12), info.int(13)) == ("PokerLab", 6, 60, 50, 10_000)
    assert next(steps) == "seated" and host.sent[1:] == [(P.LEAVE, 9)] and bot.client.sent == [(P.JOIN, 9)]
    assert next(steps) == "closed" and bot.client.sent[1:] == [(P.LEAVE, 9)] and not host.script


def serve_one(*answers):
    """A server for one connection: sends each answer after the greeting, in small pieces."""
    listener = socket.create_server(("127.0.0.1", 0))
    got = []

    def run():
        connection, _ = listener.accept()
        with connection:
            for i, (kind, *fields) in enumerate(((P.ANNOUNCE, (5, 0)), *answers)):
                if i == 1:
                    size = struct.unpack(">I", connection.recv(4))[0]
                    got.append(Message(connection.recv(size)))
                data = pack((1, kind), (kind + 1, pack(*fields)))
                for byte in struct.pack(">I", len(data)) + data:
                    connection.sendall(bytes([byte]))
            connection.settimeout(5)
            got.append(connection.recv(64))

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return listener.getsockname()[1], got, thread


def test_logging_in():
    port, got, thread = serve_one((P.INIT_ACK, (1, b"x" * 16), (2, 77)), (P.TIMEOUT_WARNING, (1, 1), (2, 60)),
                                  (P.FLOP, (1, 9)))
    client = Client("PokerLab", port=port)
    assert client.id == 77 and got[0].sub(P.INIT + 1).text(6) == "PokerLab"
    assert client.receive(5)[0] == P.TIMEOUT_WARNING and client.receive(5)[0] == P.FLOP
    thread.join(5)
    assert Message(got[1][4:]).int(1) == P.RESET_TIMEOUT  # "yes, still here"
    with pytest.raises(PokerTHError, match="closed the connection"):
        client.receive(5)
    client.close()
    port, *_ = serve_one((P.ERROR, (1, 4)))
    with pytest.raises(PokerTHError, match="reason 4"):
        Client("PokerLab", port=port)


@pytest.mark.skipif(not shutil.which("node"), reason="needs Node")
def test_the_gate(tmp_path):
    """PokerTH's page server is replaced by a tiny one; the gate has to keep everybody without the key away from it."""
    (tmp_path / "page.js").write_text(
        "const s = require('http').createServer((q, r) => r.end('page ' + q.url));"
        "s.on('upgrade', (q, socket) => socket.on('error', () => 0).end('HTTP/1.1 101 ok\\r\\n\\r\\n'));"
        "s.listen(0, () => console.log(JSON.stringify(s.address())));")
    key = "k" * 20
    node = subprocess.Popen([shutil.which("node"), "-r", str(GATE), "page.js"], cwd=tmp_path, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, env={**__import__("os").environ, "TABLE_KEY": key})
    try:
        where = json.loads(node.stdout.readline())
        assert where["address"] == "127.0.0.1"
        base = f"http://127.0.0.1:{where['port']}"

        class Stay(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *a):
                return None

        def get(path, cookie=""):
            request = urllib.request.Request(base + path, headers={"Cookie": cookie} if cookie else {})
            try:
                with urllib.request.build_opener(Stay).open(request, timeout=5) as r:
                    return r.status, r.read().decode(), r.headers
            except urllib.error.HTTPError as exc:
                return exc.code, exc.read().decode(), exc.headers

        assert get("/")[0] == get("/?key=" + "x" * 20)[0] == get("/?key=")[0] == get("/", "table=nope")[0] == 403
        status, _, headers = get(f"/a?key={key}&b=1")
        assert status == 302 and headers["Location"] == "/a?b=1" and f"table={key};" in headers["Set-Cookie"]
        assert get("/a", f"x=1; table={key}")[:2] == (200, "page /a")
        for cookie, answer in ((f"table={key}", b"HTTP/1.1 101"), ("table=nope", b"")):
            with socket.create_connection(("127.0.0.1", where["port"]), 5) as s:
                s.sendall(f"GET /ws HTTP/1.1\r\nHost: x\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
                          f"Cookie: {cookie}\r\n\r\n".encode())
                try:
                    assert s.recv(12) == answer
                except ConnectionResetError:
                    assert not answer
        node.stdin.close()  # it ends with the program that started it
        assert node.wait(5) == 0 and not listening(where["port"])
    finally:
        node.kill()
        node.stdout.close()
