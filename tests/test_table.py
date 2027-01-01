"""The table for people and bots: rules of the seats, and what a browser may see and do."""

import json
import random
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import pytest

from pokerlab.table import game, server
from pokerlab.table.game import BOTS, Table, TableError


@pytest.fixture
def table(tmp_path):
    t = Table(pace=0, think=20, out=tmp_path / "hands.jsonl")
    yield t
    t.close()


def start(table):
    thread = threading.Thread(target=table.run, daemon=True)
    thread.start()
    return thread


def until(table, ready, seconds=20):
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "the table got stuck"
        version = table.version
        if not ready():
            table.wait(version, 0.2)


def cards_in(view):
    return [c for s in view["seats"] if s and s["cards"] for c in s["cards"]]


def test_two_people_and_a_bot_play_and_nobody_sees_hidden_cards(table, tmp_path):
    table.add_bot("station")
    people = dict(table.join(n) for n in ("Ana", "Ben"))  # seat -> token
    thread = start(table)
    rng, checked = random.Random(1), 0
    end = time.monotonic() + 60
    while table.hand_id <= 25 and time.monotonic() < end:
        with table.changed:  # one moment, seen by everybody
            hand, turn, dealt = table.hand, table.turn, dict(table.cards)
            views = {s: table.view(t) for s, t in people.items()}
            watcher = table.view("not a token")
            if hand and hand["phase"] == "play":
                hidden = [s for s in dealt if s not in hand["shown"]]
                assert len(cards_in(watcher)) == 2 * len(hand["shown"]) and watcher["turn"] is None
                for s, v in views.items():
                    assert v["me"] == s and all(v["seats"][o]["cards"] is None for o in hidden if o != s)
                    assert v["seats"][s]["cards"] == [game.card_str(c) for c in dealt[s]]
                    assert (v["turn"] is not None) == (turn is not None and turn.seat == s)
                checked += 1
                assert "host" not in json.dumps(watcher["hand"]) and watcher["bots"] is None and watcher["invite"] is None
            if turn and not turn.action:
                legal = sorted(a.value for a in turn.seen.legal_actions)
                kind = rng.choice([k for k in legal if k != "fold"] or legal)
                table.act(turn.seat, turn.number, kind, turn.seen.min_raise_to if kind in ("bet", "raise") else None)
        table.wait(table.version, 0.02)
    assert table.hand_id > 25 and checked > 50
    table.close()
    thread.join(20)  # the last hand may still be finishing
    assert not thread.is_alive()
    hands = [json.loads(line) for line in open(tmp_path / "hands.jsonl", encoding="utf-8")]
    assert len(hands) >= 25 and not any(h["errors"] for h in hands)
    assert all(sum(p["net"] for p in h["players"].values()) == 0 for h in hands)
    assert all(p["stack"] >= table.stack for h in hands for p in h["players"].values())
    for s, p in table.players.items():
        assert p.won == sum(h["players"][str(s)]["net"] for h in hands[: p.hands])


def test_only_the_player_to_act_can_act_and_only_legally(table):
    table.add_bot("tag")
    seat, _ = table.join("Ana")
    start(table)
    until(table, lambda: table.turn is not None)
    turn = table.turn
    for args in ((seat + 1, turn.number, "fold"), (seat, turn.number - 1, "fold")):
        with pytest.raises(TableError, match="not your turn"):
            table.act(*args)
    for kind, amount in (("raise", 10**9), ("raise", None), ("dance", None), ("bet", -5)):
        with pytest.raises(TableError, match="not possible"):
            table.act(seat, turn.number, kind, amount)
    assert table.turn is turn and turn.action is None


def test_the_clock_folds_and_then_seats_the_player_out(table):
    table.think = 0.05
    table.add_bot("lag")
    seat, token = table.join("Ana")
    start(table)
    until(table, lambda: table.players[seat].sitting_out)
    until(table, lambda: table.hand is None)
    hands = table.hand_id
    time.sleep(0.2)
    assert table.hand_id == hands  # bots do not play among themselves
    table.think = 20
    table.sit_out(seat, False)
    until(table, lambda: table.turn is not None)
    assert table.hand_id > hands and table.view(token)["turn"]


def test_leaving_in_the_middle_of_a_hand_and_somebody_new_in_the_seat(table):
    table.add_bot("station")
    seat, token = table.join("Ana")
    start(table)
    until(table, lambda: table.turn is not None)
    bot, tracker = table.players[0].agent, table.tracker
    table.leave(seat)
    assert table.find(token) is None
    until(table, lambda: seat not in table.players)
    table.size = 2  # only the used seat is free
    with table.changed:
        again, other = table.join("Ana")
        old = table.hand
        assert again == seat and (old is None or table.view(other)["seats"][seat]["cards"] is None)
    until(table, lambda: table.turn is not None)
    assert table.players[0].agent is not bot and table.tracker is not tracker  # nobody is played on another's habits
    with pytest.raises(TableError, match="full"):
        table.join("Cem")


def test_names_are_cleaned_and_unique(table):
    seats = [table.join(n)[0] for n in ("  Ana\n\t ", "ana", "", "x" * 99)]
    assert [table.players[s].name for s in seats] == ["Ana", "ana 2", "Guest", "x" * 16]


@pytest.mark.parametrize("kind", BOTS)
def test_every_bot_on_offer_can_be_seated(table, kind):
    assert table.players[table.add_bot(kind)].agent.act


# --- the server ------------------------------------------------------------------------


@pytest.fixture
def web(table, monkeypatch):
    monkeypatch.setattr(server, "HOLD", 0.2)
    running = server.serve(table, 0)
    address = f"http://127.0.0.1:{running.server_port}"

    def post(path, raw=None, **ask):
        request = urllib.request.Request(address + path, data=raw if raw is not None else json.dumps(ask).encode(), method="POST")
        try:
            with urllib.request.urlopen(request, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    post.address = address
    yield post
    running.shutdown()
    running.server_close()


def test_the_page_holds_no_secrets(table, web):
    with urllib.request.urlopen(web.address + "/", timeout=10) as r:
        page, rules = r.read().decode(), r.headers["Content-Security-Policy"]
    assert table.key not in page and table.host not in page and "NONCE" not in page
    assert "default-src 'none'" in rules and "unsafe" not in rules
    with pytest.raises(urllib.error.HTTPError):
        urllib.request.urlopen(web.address + "/game.py", timeout=10)


def test_requests_need_the_right_keys(table, web):
    key, bad = table.key, {"kind": "tag"}
    assert web("/api/state")[0] == web("/api/state", key="x")[0] == web("/api/join", key=None, name="Eve")[0] == 403
    assert web("/api/add", key=key, **bad)[0] == web("/api/add", key=key, host=key, **bad)[0] == 403
    assert web("/api/remove", key=key, seat=0)[0] == 403 and not table.players
    assert web("/api/add", key=key, host=table.host, **bad)[0] == 200
    assert web("/api/add", key=key, host=table.host, kind="archetype:TAG")[0] == 400  # only bots on the list
    status, joined = web("/api/join", key=key, name="Ana")
    assert status == 200 and web("/api/join", key=key, name="Ana", token=joined["token"])[1] == joined  # still one seat
    assert len(table.players) == 2
    view = web("/api/state", key=key, token=joined["token"])[1]
    assert view["me"] == 1 and not view["host"] and joined["token"] not in json.dumps(view) and table.host not in json.dumps(view)
    assert web("/api/state", key=key, host=table.host)[1]["invite"].endswith("#" + key)
    assert web("/api/act", key=key, kind="fold", number=1)[0] == 400
    assert web("/api/leave", key=key, token=joined["token"])[0] == 200 and len(table.players) == 1


def test_nonsense_is_refused(table, web):
    key = table.key
    assert web("/api/state", raw=b"not json")[0] == web("/api/state", raw=b"[1]")[0] == 400
    assert web("/api/state", raw=b"x" * 5000)[0] == 413
    assert web("/api/nothing", key=key)[0] == 400 and web("/other", key=key)[0] == 400
    assert web("/api/remove", key=key, host=table.host, seat="0")[0] == 400
    assert web("/api/state", key=key, token=["x"], since="y")[0] == 200


def test_who_sends_too_much_still_gets_the_answer(web):
    host, port = web.address.removeprefix("http://").split(":")
    with socket.create_connection((host, int(port)), timeout=10) as s:
        s.sendall(b"POST /api/state HTTP/1.1\r\nHost: x\r\nContent-Length: 50000\r\n\r\n")
        time.sleep(0.3)  # it has already refused; if it has hung up as well, sending the rest cuts us off from the answer
        s.sendall(b"x" * 50000)
        time.sleep(0.1)
        got = b""
        while part := s.recv(4096):
            got += part
    assert got.startswith(b"HTTP/1.1 413") and got.endswith(b"}")


def test_a_link_for_friends_comes_from_the_tunnel(table, tmp_path, monkeypatch):
    says = tmp_path / "says.py"
    real = server.subprocess.Popen

    def fake(command, **kw):
        assert command[1:4] == ["tunnel", "--no-autoupdate", "--url"] and command[4] == "http://127.0.0.1:1234"
        return real([sys.executable, str(says)], **kw)

    monkeypatch.setattr(server.subprocess, "Popen", fake)
    monkeypatch.setattr(server.shutil, "which", lambda name: name)
    asked, answers = [], [False, True]
    monkeypatch.setattr(server, "known", lambda name: asked.append((name, table.invite)) or answers.pop(0))
    monkeypatch.setattr(server.time, "sleep", lambda s, real=time.sleep: real(min(s, 0.05)))
    says.write_text("import sys, time\nprint('POST https://api.trycloudflare.com/tunnel', file=sys.stderr)\n"
                    "print('|  https://some-words-here.trycloudflare.com  |', file=sys.stderr, flush=True)\ntime.sleep(30)")
    tunnel = server.share(table, 1234)
    tunnel.terminate()
    assert table.invite == f"https://some-words-here.trycloudflare.com/#{table.key}"
    assert asked == [("some-words-here.trycloudflare.com", "")] * 2  # no link before the address works
    says.write_text("import sys\nprint('no network', file=sys.stderr)")
    with pytest.raises(RuntimeError, match="no network"):
        server.share(table, 1234)
    monkeypatch.setattr(server.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="not installed"):
        server.share(table, 1234)
