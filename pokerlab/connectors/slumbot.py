"""Play heads-up no-limit hold'em against Slumbot through its public API.

Slumbot (slumbot.com) is a strong heads-up bot that offers an HTTP API for
exactly this purpose: blinds 50/100, 200 big blind stacks reset every hand.
Protocol (from its sample client): POST JSON to ``/api/new_hand`` (optional
``token``) and ``/api/act`` (``token`` and ``incr``, our action). Responses
carry ``action`` (the whole hand so far), ``client_pos``, ``hole_cards``,
``board``, ``token`` and, when the hand is over, ``winnings``.

Action strings: ``k`` check, ``c`` call, ``f`` fold, ``bN`` bet/raise to N
chips on the current street, ``/`` ends a street, e.g. ``b200c/kk/kk/kb200``.
Position 1 is the button (small blind, first to act preflop); position 0 is
the big blind (first to act after the flop).

``SlumbotSession.play`` turns every Slumbot decision into a pokerlab
``Observation`` and asks a pokerlab ``Agent`` for the action, so any strategy
can be benchmarked against an opponent outside this repository. No account is
used.

When a hand is over Slumbot sends its own cards as well, folded or not. So the
luck of the deal, of the board and of our own choices can be taken out of every
result (``analysis.choices``); only the luck of Slumbot's choices stays, because
it does not say what else it might have done.
"""

from __future__ import annotations

import json
import math
import time
import urllib.request
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from types import MappingProxyType, SimpleNamespace

from pokerlab.engine.actions import Action, ActionType, validate
from pokerlab.engine.cards import card_id
from pokerlab.engine.observations import ActionRecord, GameInfo, Observation, PublicHandRecord, Street

HOST = "https://slumbot.com"
SMALL_BLIND, BIG_BLIND, STACK = 50, 100, 20_000
BUTTON = 1  # Slumbot position of the small blind / button

Transport = Callable[[str, dict], dict]


def http_transport(path: str, body: dict, timeout: float = 30.0) -> dict:
    request = urllib.request.Request(
        HOST + path, data=json.dumps(body).encode(), method="POST",
        headers={"Content-Type": "application/json", "User-Agent": "python-client"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode())


class SlumbotError(RuntimeError):
    pass


@dataclass
class HandState:
    """Betting state reconstructed from an action string."""

    street: int = 0
    to_act: int = BUTTON  # -1 once the hand is over
    bets: list[int] = field(default_factory=lambda: [BIG_BLIND, SMALL_BLIND])  # by position, this street
    committed: list[int] = field(default_factory=lambda: [0, 0])  # chips from finished streets
    last_raise: int = BIG_BLIND - SMALL_BLIND
    history: list[ActionRecord] = field(default_factory=list)
    folded: int | None = None

    def stack(self, pos: int) -> int:
        return STACK - self.committed[pos] - self.bets[pos]

    @property
    def pot(self) -> int:
        return sum(self.committed) + sum(self.bets)


def parse_action(action: str) -> HandState:
    """Replay a Slumbot action string; raises ``SlumbotError`` if it is malformed."""
    s = HandState()
    closing = False  # the next check/call ends the street
    i = 0
    while i < len(action):
        c = action[i]
        i += 1
        if c == "/":
            continue
        if s.to_act < 0:
            raise SlumbotError(f"action after the hand ended: {action!r}")
        p, o = s.to_act, 1 - s.to_act
        street = Street(s.street)
        if c == "f":
            s.history.append(ActionRecord(p, street, ActionType.FOLD, 0))
            s.folded, s.to_act = p, -1
            continue
        if c in "kc":
            to_call = s.bets[o] - s.bets[p]
            if c == "k" and to_call:
                raise SlumbotError(f"illegal check in {action!r}")
            if c == "c" and not to_call:
                raise SlumbotError(f"illegal call in {action!r}")
            added = min(to_call, s.stack(p))
            s.bets[p] += added
            all_in = s.stack(p) == 0
            kind = ActionType.CALL if c == "c" else ActionType.CHECK
            s.history.append(ActionRecord(p, street, kind, added, all_in and kind is ActionType.CALL))
            everyone_in = s.stack(0) == 0 or s.stack(1) == 0
            if closing or (c == "c" and everyone_in):
                s.committed = [s.committed[k] + s.bets[k] for k in (0, 1)]
                s.bets = [0, 0]
                s.last_raise = 0
                closing = False
                if s.street == 3 or everyone_in:
                    s.to_act = -1
                else:
                    s.street += 1
                    s.to_act = 0
            else:
                s.to_act = o
                closing = True
            continue
        if c == "b":
            j = i
            while i < len(action) and action[i].isdigit():
                i += 1
            if i == j:
                raise SlumbotError(f"missing bet size in {action!r}")
            to = int(action[j:i])
            kind = ActionType.RAISE if max(s.bets) > 0 else ActionType.BET
            s.last_raise = max(s.last_raise, to - s.bets[o])
            s.bets[p] = to
            s.history.append(ActionRecord(p, street, kind, to, s.stack(p) == 0))
            s.to_act = o
            closing = True
            continue
        raise SlumbotError(f"unexpected character {c!r} in {action!r}")
    return s


def to_incr(action: Action) -> str:
    return {ActionType.FOLD: "f", ActionType.CHECK: "k", ActionType.CALL: "c"}.get(action.type) or f"b{action.amount}"


GAME = GameInfo(num_seats=2, small_blind=SMALL_BLIND, big_blind=BIG_BLIND, starting_stack=STACK,
                rake_percentage=0.0, rake_cap=None, no_flop_no_drop=True, mode="independent")
POSITIONS = MappingProxyType({0: "BB", 1: "BTN"})


def observation(state: HandState, me: int, hole: tuple[int, int], board: tuple[int, ...], hand_id: int,
                previous: tuple[PublicHandRecord, ...] = ()) -> Observation:
    o = 1 - me
    to_call = max(0, state.bets[o] - state.bets[me])
    stack = state.stack(me)
    legal = {ActionType.FOLD, ActionType.CALL} if to_call else {ActionType.CHECK}
    min_to = max_to = None
    if stack > to_call and state.stack(o) > 0:
        legal.add(ActionType.RAISE if max(state.bets) > 0 else ActionType.BET)
        max_to = state.bets[me] + stack
        min_to = min(state.bets[o] + max(state.last_raise, BIG_BLIND), max_to)
    return Observation(
        hand_id=hand_id, seat=me, hole_cards=hole, board=board, street=Street(state.street), pot=state.pot,
        stack=stack, stacks=(state.stack(0), state.stack(1)), bets=tuple(state.bets), in_hand=(True, True),
        all_in=(state.stack(0) == 0, state.stack(1) == 0), button_seat=BUTTON, position=POSITIONS[me],
        position_index=me, num_players=2, legal_actions=frozenset(legal), to_call=to_call, min_raise_to=min_to,
        max_raise_to=max_to, history=tuple(state.history), seat_positions=POSITIONS, game=GAME,
        previous_hands=previous,
    )


@dataclass
class HandOutcome:
    winnings: int  # chips won by us (Slumbot's count)
    baseline: float | None  # Slumbot's variance-reduced score, when it sends one
    action: str
    position: int
    cards: tuple[tuple[int, ...], ...] = ()  # ours, Slumbot's (if it sent them) and the board
    odds: tuple = ()  # what our actions were drawn from: (index in the hand, ((action, probability), ...))
    luck: tuple[float, ...] | None = None  # chips: hole cards, flop, turn, river, our choices


def hand_luck(outcome: HandOutcome, hand_id: int) -> tuple[float, ...] | None:
    """Our luck in one hand, by where it came from; None if Slumbot did not show its cards."""
    from pokerlab.analysis.choices import deal_luck, luck_terms

    ours, theirs, board = outcome.cards
    if not theirs:
        return None
    me, history = outcome.position, tuple(parse_action(outcome.action).history)
    result = SimpleNamespace(
        hand_id=hand_id, seats=(1 - BUTTON, BUTTON), positions=dict(POSITIONS), button_seat=BUTTON, board=board,
        hole_cards={me: ours, 1 - me: theirs}, starting_stacks={0: STACK, 1: STACK}, actions=history)
    odds = {k: tuple((Action(ActionType(kind), amount), p) for kind, amount, p in options) for k, options in outcome.odds}
    cards, choices = luck_terms(result, [odds.get(k) for k in range(len(history))], SMALL_BLIND, BIG_BLIND)
    at = result.seats.index(me)
    return (deal_luck(result, BIG_BLIND)[me], *cards[1:, at].tolist(), float(choices[:, at].sum()))


class SlumbotSession:
    def __init__(self, agent, transport: Transport = http_transport, pause: float = 0.0) -> None:
        self.agent = agent
        self.transport = transport
        self.pause = pause
        self.token: str | None = None
        self.hands = 0
        self.previous: list[PublicHandRecord] = []

    def _call(self, path: str, body: dict) -> dict:
        if self.token:
            body = {**body, "token": self.token}
        response = self.transport(path, body)
        if "error_msg" in response:
            raise SlumbotError(response["error_msg"])
        self.token = response.get("token") or self.token
        if self.pause:
            time.sleep(self.pause)
        return response

    def play_hand(self) -> HandOutcome:
        response = self._call("/api/new_hand", {})
        hand_id = self.hands
        self.hands += 1
        me = int(response.get("client_pos", 0))
        hole = tuple(card_id(c) for c in response["hole_cards"])
        odds = []
        while response.get("winnings") is None:
            state = parse_action(response.get("action", ""))
            if state.to_act != me:
                raise SlumbotError(f"expected our turn, got action {response.get('action')!r}")
            board = tuple(card_id(c) for c in response.get("board", []))
            obs = observation(state, me, hole, board, hand_id, tuple(self.previous[-10:]))
            try:
                action = validate(self.agent.act(obs), obs.legal_actions, obs.min_raise_to, obs.max_raise_to)
                drawn = action.odds() if callable(action.odds) else action.odds
                if drawn:
                    odds.append((len(obs.history), tuple((a.type.value, a.amount, round(p, 6)) for a, p in drawn)))
            except Exception:
                action = Action.check() if ActionType.CHECK in obs.legal_actions else Action.fold()
            response = self._call("/api/act", {"incr": to_incr(action)})
        final = parse_action(response.get("action", ""))
        board = tuple(card_id(c) for c in response.get("board", []))
        winnings = int(response["winnings"])
        record = PublicHandRecord(
            hand_id=hand_id, button_seat=BUTTON, seats=(0, 1), board=board, actions=tuple(final.history),
            shown_cards=MappingProxyType({}), net=MappingProxyType({me: winnings, 1 - me: -winnings}), rake=0,
        )
        self.previous.append(record)
        self.agent.observe_hand(record)
        baseline = response.get("baseline_winnings")
        theirs = tuple(card_id(c) for c in response.get("bot_hole_cards") or ())
        outcome = HandOutcome(winnings, None if baseline is None else float(baseline), response.get("action", ""), me,
                              (hole, theirs, board), tuple(odds))
        try:
            outcome.luck = hand_luck(outcome, hand_id)
        except Exception as exc:  # only a statistic
            print(f"no luck estimate for hand {hand_id}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return outcome

    def play(self, hands: int, progress: Callable[[int, list[HandOutcome]], None] | None = None,
             max_failures: int = 5, backoff: float = 5.0) -> list[HandOutcome]:
        """Play ``hands`` hands. A hand that fails (network error, unexpected reply) is dropped
        and a new one started after a growing pause; ``max_failures`` failures in a row end
        the session early with the hands played so far."""
        outcomes: list[HandOutcome] = []
        failures = 0
        self.failed_hands = 0
        while len(outcomes) < hands:
            try:
                outcomes.append(self.play_hand())
            except (OSError, SlumbotError, KeyError, ValueError) as exc:
                failures += 1
                self.failed_hands += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                if failures >= max_failures:
                    break
                time.sleep(min(60.0, backoff * 2 ** (failures - 1)))
                continue
            failures = 0
            if progress:
                progress(len(outcomes), outcomes)
        return outcomes


def summarize(outcomes: list[HandOutcome]) -> dict[str, float | int | None]:
    n = len(outcomes)
    if not n:
        return {"hands": 0}

    def rate(values: list[float]) -> tuple[float, float]:
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / max(1, len(values) - 1)
        return 100 * mean / BIG_BLIND, 100 * math.sqrt(var / len(values)) / BIG_BLIND

    bb100, se = rate([o.winnings for o in outcomes])
    out: dict[str, float | int | None] = {"hands": n, "bb100": bb100, "bb100_se": se}
    baselines = [o.baseline for o in outcomes if o.baseline is not None]
    if len(baselines) == n:
        out["baseline_bb100"], out["baseline_se"] = rate(baselines)
        # Slumbot does not document baseline_winnings. Per hand it is only moderately correlated
        # with our winnings and no less noisy, which fits "what Slumbot would have won in our
        # seat with our cards" (a control variate) rather than a variance-reduced score of ours;
        # under that reading the estimate is winnings minus baseline.
        out["minus_baseline_bb100"], out["minus_baseline_se"] = rate(
            [o.winnings - o.baseline for o in outcomes])
    known = [o for o in outcomes if o.luck is not None]
    if known:
        out["adjusted_hands"] = len(known)
        out["adjusted_bb100"], out["adjusted_se"] = rate([o.winnings - sum(o.luck) for o in known])
    return out
