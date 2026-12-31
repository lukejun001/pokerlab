"""Bots from outside at our table (``connectors.outside``): they must see the same hand as our engine does."""

import json
import sys
import threading
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest
from outside_fakes import STREETS, Referee

from pokerlab.connectors.outside import G5Agent, OutsideError, SharinganAgent, events, posted
from pokerlab.connectors.outside_check import check
from pokerlab.engine.actions import ActionType
from pokerlab.engine.observations import ActionRecord, Street

FAKES = [sys.executable, str(Path(__file__).with_name("outside_fakes.py"))]


def answer(q):
    """What ``sharingan-serve`` would say about the rules, from the request alone; it plays the smallest raise or calls."""
    seats = [p["seat"] for p in q["players"]]
    k = seats.index(q["button_seat"]) + 1
    ring = seats[k:] + seats[:k]
    stacks = {p["seat"]: p["stack_start"] for p in q["players"]}
    table = Referee([stacks[s] for s in ring], q["small_blind"], q["big_blind"])
    for h in q["history"]:
        while STREETS.index(h["street"]) > table.street:
            table.deal()
        assert ring[table.turn] == h["seat"] and not table.closed
        table.play("raise" if h["type"] in ("bet", "raise") else h["type"], h.get("to"))
    while len(q["board"]) > [0, 3, 4, 5][table.street]:
        table.deal()
    assert ring[table.turn] == q["hero_seat"] and len(q["hole_cards"]) == 2
    price, room = table.price(), table.raising()
    call = {"type": "call", "to": table.bet[table.turn] + price} if price else {"type": "check"}
    up = {"type": "raise", "to": room[0]} if room else call
    return {"street": STREETS[table.street], "action": up, "source": "blueprint", "fallback_reason": None,
            "probs": [{**up, "p": 0.75}, {**call, "p": 0.25}] if room else [{**call, "p": 1.0}],
            "legal": {"fold": bool(price), "check": not price, "call": {"to": 0, "added": price, "all_in": False} if price else None,
                      "raise": {"min_to": room[0], "max_to": room[1]} if room else None}}


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        change = staticmethod(lambda a: a)
        seen = []

        def do_POST(self):
            q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            Handler.seen.append(q)
            body = json.dumps(Handler.change(answer(q))).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=http.serve_forever, daemon=True).start()
    Handler.url = f"http://127.0.0.1:{http.server_port}"
    yield Handler
    http.shutdown()
    http.server_close()


def test_running_amounts():
    blinds = posted({0: "SB", 1: "BB", 2: "BTN"}, 25, 50)
    acts = [ActionRecord(2, Street.PREFLOP, ActionType.RAISE, 125), ActionRecord(0, Street.PREFLOP, ActionType.FOLD, 0),
            ActionRecord(1, Street.PREFLOP, ActionType.CALL, 75), ActionRecord(1, Street.FLOP, ActionType.CHECK, 0),
            ActionRecord(2, Street.FLOP, ActionType.BET, 200), ActionRecord(1, Street.FLOP, ActionType.CALL, 200)]
    done, paid = events(tuple(acts), blinds)
    assert [(e.to, e.total) for e in done] == [(125, 125), (25, 25), (125, 125), (0, 125), (200, 325), (200, 325)]
    assert paid == {0: 25, 1: 325, 2: 325}
    assert posted({0: "BTN", 1: "BB"}, 25, 50) == {0: 25, 1: 50}


@pytest.mark.parametrize("players", [2, 3, 6])
def test_sharingan_gets_the_hand_as_our_engine_plays_it(server, players):
    out = check(SharinganAgent(url=server.url), hands=60, players=players)
    assert not out["differences"], out["examples"]
    assert out["decisions"] > 60 and out["bot"]["blueprint"] == out["decisions"]
    q = server.seen[-1]
    assert (q["small_blind"], q["big_blind"]) == (50, 100) and all(p["stack_start"] == 10000 for p in q["players"])
    assert not q["options"]["search"] and "hole_cards" in q and "holes" not in json.dumps(q)


@pytest.mark.parametrize("players", [2, 3, 6])
def test_g5_follows_hands_to_the_end(players):
    bot = G5Agent(command=[*FAKES])
    out = check(bot, hands=60, players=players)
    bot.close()
    assert not out["differences"], out["examples"]
    assert out["bot"]["decisions"] == out["decisions"] > 60 and out["answers"]["call"] > 10


def test_other_rules_are_noticed(server):
    server.change = staticmethod(lambda a: {**a, "legal": {**a["legal"], "raise": a["legal"]["raise"] and {"min_to": a["legal"]["raise"]["min_to"] + 1,
                                                                                                        "max_to": a["legal"]["raise"]["max_to"]}}})
    out = check(SharinganAgent(url=server.url), hands=5)
    assert list(out["differences"]) == ["the rules differ: the smallest raise"]
    assert "for us" in out["examples"]["the rules differ: the smallest raise"]


def test_rules_of_thumb_are_counted(server):
    server.change = staticmethod(lambda a: {**a, "source": "fallback", "fallback_reason": "desync: too small a bet"})
    bot = SharinganAgent(url=server.url)
    out = check(bot, hands=5)
    assert out["bot"]["fallback: desync"] == out["bot"]["fallback"] == out["decisions"]


def test_only_a_program_on_this_computer_is_asked():
    for url in ("https://sharingan.poker", "http://192.168.0.7:8080", "http://example.com"):
        with pytest.raises(ValueError):
            SharinganAgent(url=url)
    out = check(SharinganAgent(url="http://127.0.0.1:9", timeout=1), hands=2)
    assert list(out["differences"]) == [k for k in out["differences"] if k.startswith("no answer")]


def test_a_program_that_ends_is_a_problem():
    out = check(G5Agent(command=[sys.executable, "-c", "print('{}')"]), hands=2)
    assert out["differences"] and not out["answers"]


def test_answers_are_made_legal_and_counted():
    class Obs:
        legal_actions, min_raise_to, max_raise_to = frozenset({ActionType.CHECK, ActionType.BET}), 50, 400

    bot = SharinganAgent("x")
    assert bot.fitting(Obs, "raise", 20).amount == 50 and bot.fitting(Obs, "raise", 900).amount == 400
    assert bot.fitting(Obs, "raise", 100).type is ActionType.BET and bot.fitting(Obs, "fold").type is ActionType.CHECK
    assert bot.counts == Counter({"raise size adjusted": 2, "folded for free": 1})
    with pytest.raises(OutsideError):
        bot.fitting(Obs, "dance")
