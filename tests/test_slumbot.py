import pytest

from pokerlab.agents.base import Agent
from pokerlab.connectors.slumbot import SlumbotError, SlumbotSession, parse_action, summarize, to_incr
from pokerlab.engine.actions import Action, ActionType
from pokerlab.engine.observations import Street


def test_parse_full_hand():
    s = parse_action("b200c/kk/kk/kb200")
    assert s.street == 3 and s.to_act == 0  # big blind faces the river bet
    assert s.bets == [0, 200] and s.committed == [200, 200]
    kinds = [(a.seat, a.street, a.type, a.amount) for a in s.history]
    assert kinds[0] == (1, Street.PREFLOP, ActionType.RAISE, 200)
    assert kinds[1] == (0, Street.PREFLOP, ActionType.CALL, 100)
    assert kinds[-1] == (1, Street.RIVER, ActionType.BET, 200)


def test_parse_limp_and_check():
    s = parse_action("ck/")
    assert (s.street, s.to_act, s.pot) == (1, 0, 200)


def test_parse_all_in_and_fold():
    s = parse_action("b20000c///")
    assert s.to_act == -1 and s.history[0].all_in and s.history[1].all_in
    assert parse_action("b300f").folded == 0


@pytest.mark.parametrize("bad", ["kk", "b200k", "x"])
def test_parse_rejects_bad_strings(bad):
    with pytest.raises(SlumbotError):
        parse_action(bad)


def test_to_incr():
    assert [to_incr(a) for a in (Action.fold(), Action.check(), Action.call(), Action.raise_to(650))] == \
        ["f", "k", "c", "b650"]


class CheckCall(Agent):
    archetype = "CheckCall"

    def __init__(self):
        super().__init__("cc")
        self.seen = []
        self.records = []

    def act(self, obs):
        self.seen.append(obs)
        return Action.call() if obs.to_call else Action.check()

    def observe_hand(self, record):
        self.records.append(record)


def test_session_plays_a_scripted_hand():
    script = {
        "": {"action": "b300", "client_pos": 0, "hole_cards": ["Ac", "9d"], "board": [], "token": "t1"},
        "c": {"action": "b300c/", "board": ["2c", "7h", "Kd"], "token": "t2"},
        "k": {"action": "b300c/kb200", "board": ["2c", "7h", "Kd"]},
        "c2": {"action": "b300c/kb200c/", "board": ["2c", "7h", "Kd", "5s"]},
        "k2": {"action": "b300c/kb200c/kk/", "board": ["2c", "7h", "Kd", "5s", "9s"]},
        "k3": {"action": "b300c/kb200c/kk/kk", "board": ["2c", "7h", "Kd", "5s", "9s"], "winnings": 500},
    }
    sent = []
    order = iter(["c", "k", "c2", "k2", "k3"])

    def transport(path, body):
        sent.append((path, body))
        if path == "/api/new_hand":
            return script[""]
        return script[next(order)]

    agent = CheckCall()
    outcome = SlumbotSession(agent, transport).play_hand()
    assert outcome.winnings == 500 and outcome.position == 0
    assert [b.get("incr") for _, b in sent[1:]] == ["c", "k", "c", "k", "k"]
    assert sent[1][1]["token"] == "t1" and sent[2][1]["token"] == "t2"  # new tokens are used
    first = agent.seen[0]
    assert (first.to_call, first.position, first.stack, first.street) == (200, "BB", 19_900, Street.PREFLOP)
    assert agent.records[0].net == {0: 500, 1: -500}
    assert summarize([outcome])["bb100"] == pytest.approx(500)


def test_session_drops_failed_hands_and_gives_up_after_repeated_failures():
    calls = {"n": 0}

    def flaky(path, body):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("connection reset")
        # Slumbot folds its small blind immediately: we win the big blind
        return {"action": "f", "client_pos": 0, "hole_cards": ["Ac", "9d"], "board": [], "winnings": 50}

    session = SlumbotSession(CheckCall(), flaky)
    outcomes = session.play(3, backoff=0.0)
    assert len(outcomes) == 3 and session.failed_hands == 1

    def dead(path, body):
        raise OSError("down")

    session = SlumbotSession(CheckCall(), dead)
    assert session.play(5, max_failures=2, backoff=0.0) == [] and session.failed_hands == 2
