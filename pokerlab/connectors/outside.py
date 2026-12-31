"""Poker bots from outside this repository as opponents at our own table.

Nothing of theirs is in here. Each bot runs as a program of its own, started and locked in by the scripts in
``experiments/outside``: no network, no other files. We only send it what its player may see, the public hand so
far and its own two cards, and read its answer:

* ``SharinganAgent`` asks SHARINGAN (github.com/markokraemer/poker-sharingan, Apache-2.0), through a program that answers
  line by line or through its own ``sharingan-serve`` on this computer. It gets the whole hand with every question and
  remembers nothing.
* ``G5Agent`` talks to ``experiments/outside/g5`` (github.com/Nemandza82/g5-poker-bot, MIT), the winner of the
  six-player event of the 2018 Annual Computer Poker Competition. It learns its opponents from hand to hand.

Both compare the bot's idea of the hand (what it costs to call, how much a raise must and may be) with our engine's at
every decision. A difference, an unknown answer or a time-out raises ``OutsideError``: the engine counts it as a problem,
and a match with problems does not count. What had to be adjusted harmlessly shows up in ``diagnostics``.
"""

from __future__ import annotations

import json
import subprocess
import threading
import urllib.error
import urllib.request
import weakref
from collections import Counter
from dataclasses import dataclass
from queue import Empty, Queue
from urllib.parse import urlsplit

from pokerlab.agents.base import Agent
from pokerlab.engine.actions import Action, ActionType, with_odds
from pokerlab.engine.cards import card_str
from pokerlab.engine.observations import ActionRecord, Observation, PublicHandRecord, Street

RAISES = (ActionType.BET, ActionType.RAISE)
UNIT = 100  # chips in a big blind on their side, as both were made for


class OutsideError(RuntimeError):
    pass


@dataclass(frozen=True)
class Event:
    """One public action. ``to``: chips the player has in on this street afterwards; ``total``: in the whole hand."""

    seat: int
    street: Street
    type: ActionType
    to: int
    total: int


def events(actions: tuple[ActionRecord, ...], blinds: dict[int, int]) -> tuple[list[Event], dict[int, int]]:
    """The hand's actions with running amounts, and what every seat in ``blinds`` has put in altogether.

    ``blinds``: what each seat posted (0 for the others)."""
    street, bets, before, out = Street.PREFLOP, dict(blinds), dict.fromkeys(blinds, 0), []
    for a in actions:
        if a.street != street:
            before = {s: before[s] + bets[s] for s in bets}
            bets, street = dict.fromkeys(bets, 0), a.street
        if a.type is ActionType.CALL:
            bets[a.seat] += a.amount
        elif a.type in RAISES:
            bets[a.seat] = a.amount
        out.append(Event(a.seat, a.street, a.type, bets[a.seat], before[a.seat] + bets[a.seat]))
    return out, {s: before[s] + bets[s] for s in bets}


def posted(positions: dict[int, str], small_blind: int, big_blind: int) -> dict[int, int]:
    small = "SB" if "SB" in positions.values() else "BTN"  # heads-up the button posts it
    return {s: small_blind if p == small else big_blind if p == "BB" else 0 for s, p in positions.items()}


class OutsideAgent(Agent):
    """What both have in common: chips in their unit, checks of the rules, counting."""

    def __init__(self, agent_id=None, seed=0, **params) -> None:
        super().__init__(agent_id, seed, **params)
        self.counts: Counter = Counter()

    def diagnostics(self) -> dict[str, float]:
        return {k: float(v) for k, v in self.counts.items()}

    @staticmethod
    def scale(obs: Observation) -> int:
        """How many of their chips one of ours is. Whole numbers only: SHARINGAN's answers go wrong when chips are rounded."""
        if UNIT % obs.game.big_blind or 2 * obs.game.small_blind != obs.game.big_blind:
            raise OutsideError(f"blinds {obs.game.small_blind}/{obs.game.big_blind} do not fit {UNIT // 2}/{UNIT}")
        return UNIT // obs.game.big_blind

    def same(self, what: str, theirs, ours) -> None:
        if theirs != ours:
            raise OutsideError(f"the rules differ: {what} is {theirs} for them and {ours} for us")

    def fitting(self, obs: Observation, kind: str, to: int | None = None) -> Action:
        """Their answer as an action of ours; ``to`` in our chips."""
        legal = obs.legal_actions
        if kind == "fold":
            if ActionType.FOLD in legal:
                return Action.fold()
            self.counts["folded for free"] += 1
            return Action.check()
        if kind in ("check", "call"):
            return Action.call() if ActionType.CALL in legal else Action.check()
        if kind != "raise" or to is None:
            raise OutsideError(f"unknown answer {kind!r} {to!r}")
        if obs.min_raise_to is None:
            self.counts["raise not possible"] += 1
            return Action.call() if ActionType.CALL in legal else Action.check()
        size = min(max(to, obs.min_raise_to), obs.max_raise_to)
        if size != to:
            self.counts["raise size adjusted"] += 1
        return Action(ActionType.RAISE if ActionType.RAISE in legal else ActionType.BET, size)


class Lines:
    """A program that reads one JSON line and answers with one."""

    def __init__(self, command: list[str], cwd: str | None = None) -> None:
        self.process = subprocess.Popen(command, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=subprocess.DEVNULL, text=True, encoding="utf-8", bufsize=1)
        self.answers: Queue = Queue()
        self.lock = threading.Lock()
        threading.Thread(target=self._read, daemon=True).start()
        self._end = weakref.finalize(self, Lines._stop, self.process)

    def _read(self) -> None:
        for line in self.process.stdout:
            self.answers.put(line)
        self.answers.put(None)

    @staticmethod
    def _stop(process) -> None:
        if process.poll() is None:
            process.kill()
        process.wait()

    def close(self) -> None:
        self._end()

    def ask(self, body: dict, timeout: float) -> dict:
        with self.lock:
            try:
                self.process.stdin.write(json.dumps(body) + "\n")
                self.process.stdin.flush()
                line = self.answers.get(timeout=timeout)
            except (OSError, ValueError, Empty) as e:
                self.close()  # a late answer would be taken for the next one
                raise OutsideError(f"no answer: {type(e).__name__}") from None
        if line is None:
            raise OutsideError("the program has ended")
        answer = json.loads(line)
        if "error" in answer:
            raise OutsideError(f"it reports: {answer['error'][:300]}")
        return answer


class SharinganAgent(OutsideAgent):
    """``command`` starts the program that answers line by line (``experiments/outside/sharingan``); all agents of this process
    share it, since it remembers nothing. Or ``url``: a ``sharingan-serve`` on this computer. ``search``: let it solve
    turns and rivers at the table."""

    archetype = "Sharingan"

    programs: dict[tuple[str, ...], Lines] = {}

    def __init__(self, agent_id=None, seed=0, url: str = "http://127.0.0.1:8080", command: list[str] | None = None, cwd: str | None = None,
                 search: bool = False, timeout: float = 60.0, **params) -> None:
        super().__init__(agent_id, seed, **params)
        if urlsplit(url).scheme != "http" or urlsplit(url).hostname not in ("127.0.0.1", "localhost", "::1"):
            raise ValueError("only a server on this computer")
        self.url, self.search, self.timeout = url.rstrip("/"), search, timeout
        self.command, self.cwd = tuple(command or ()), cwd
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))  # never through a proxy

    def request(self, obs: Observation) -> dict:
        """The question as ``POST /v1/act`` wants it: every amount is a street total in chips of 1/100 big blind."""
        k = self.scale(obs)
        seats = sorted(obs.seat_positions)
        done, paid = events(obs.history, posted(obs.seat_positions, obs.game.small_blind, obs.game.big_blind))
        history = []
        for e in done:
            line = {"seat": e.seat, "street": e.street.name.lower(), "type": e.type.value}
            if e.type in RAISES:
                line["to"] = e.to * k
            history.append(line)
        return {
            "hand_id": str(obs.hand_id), "small_blind": UNIT // 2, "big_blind": UNIT, "button_seat": obs.button_seat,
            "hero_seat": obs.seat, "hole_cards": [card_str(c) for c in obs.hole_cards],
            "board": [card_str(c) for c in obs.board],
            "players": [{"seat": s, "stack_start": (obs.stacks[s] + paid[s]) * k} for s in seats],
            "history": history,
            "options": {"seed": self.rng.randrange(2 ** 53), "search": self.search, "include_probs": True},
        }

    def ask(self, body: dict) -> dict:
        if self.command:
            program = self.programs.get(self.command)
            if program is None or program.process.poll() is not None:
                program = self.programs[self.command] = Lines(list(self.command), self.cwd)
            return program.ask(body, self.timeout)
        request = urllib.request.Request(self.url + "/v1/act", data=json.dumps(body).encode(), method="POST",
                                         headers={"Content-Type": "application/json"})
        try:
            with self.opener.open(request, timeout=self.timeout) as answer:
                return json.loads(answer.read().decode())
        except urllib.error.HTTPError as e:
            raise OutsideError(f"it refused the hand ({e.code}): {e.read().decode(errors='replace')[:300]}") from None
        except (OSError, ValueError) as e:
            raise OutsideError(f"no answer: {e}") from None

    def act(self, obs: Observation) -> Action:
        k, answer = self.scale(obs), self.ask(self.request(obs))
        legal, now = answer["legal"], obs.bets[obs.seat]
        self.same("the street", answer["street"], obs.street.name.lower())
        self.same("checking for free", legal["check"], ActionType.CHECK in obs.legal_actions)
        self.same("the price of a call", legal["call"]["added"] if legal["call"] else 0, obs.to_call * k)
        self.same("the smallest raise", legal["raise"] and legal["raise"]["min_to"], obs.min_raise_to and obs.min_raise_to * k)
        self.same("the biggest raise", legal["raise"] and legal["raise"]["max_to"], obs.max_raise_to and obs.max_raise_to * k)
        self.counts["decisions"] += 1
        self.counts[answer["source"]] += 1
        if answer.get("fallback_reason"):  # it did not know the spot and played by a rule of thumb: watch how often
            self.counts["fallback: " + answer["fallback_reason"].split(":")[0]] += 1

        def ours(a: dict) -> Action:
            to = a.get("to")
            return self.fitting(obs, a["type"], None if to is None else max(now, round(to / k)))

        chosen = ours(answer["action"])
        options = [(ours(p), p["p"]) for p in answer.get("probs") or []]
        return with_odds(chosen, options) if any(a == chosen for a, _ in options) else chosen


class G5Agent(OutsideAgent):
    """``command`` starts the bridge program. ``memory``: how many hands it remembers of each opponent (1000 in the competition).

    One program for each agent, so that copies of it at one table learn apart. ``timeout`` covers its start as well."""

    archetype = "G5"

    def __init__(self, agent_id=None, seed=0, command: list[str] | None = None, cwd: str | None = None, memory: int = 1000,
                 timeout: float = 60.0, **params) -> None:
        super().__init__(agent_id, seed, **params)
        if not command:
            raise ValueError("G5 needs the command that starts its bridge")
        self.command, self.cwd, self.memory, self.timeout = list(command), cwd, memory, timeout
        self.program: Lines | None = None
        self.place: int | None = None  # our seat, the big blind and the stacks, for hands we never acted in
        self.big_blind = self.start = 0

    def close(self) -> None:
        if self.program:
            self.program.close()
            self.program = None

    def _hand(self, hand_id: int, button: int, seats: list[int], stacks: dict[int, int], big_blind: int, small_blind: int,
              positions: dict[int, str], actions, board, hole) -> dict:
        """The hand in their terms: players by place at the table, raises as chips put in over the whole hand."""
        done, _ = events(actions, posted(positions, small_blind, big_blind))
        steps, shown = [], 0
        for e in done:
            while shown < e.street:
                shown += 1
                steps.append(["board", *(card_str(c) for c in (board[:3] if shown == 1 else board[1 + shown:2 + shown]))])
            kind = "raise" if e.type in RAISES else "fold" if e.type is ActionType.FOLD else "call"
            steps.append([kind, seats.index(e.seat), e.total])
        for street in range(shown + 1, {0: 0, 3: 1, 4: 2, 5: 3}[len(board)] + 1):
            steps.append(["board", *(card_str(c) for c in (board[:3] if street == 1 else board[1 + street:2 + street]))])
        return {"hand": hand_id, "button": seats.index(button), "stacks": [stacks[s] for s in seats], "steps": steps,
                "hole": [card_str(c) for c in hole] if hole else None}

    def _ask(self, body: dict, players: int, me: int, stack: int, big_blind: int) -> dict:
        if self.program is None:
            self.program = Lines(self.command, self.cwd)
            self.program.ask({"op": "new", "players": players, "hero": me, "stack": stack, "bb": big_blind,
                              "memory": self.memory, "seed": self.rng.randrange(2 ** 31)}, self.timeout)
        return self.program.ask(body, self.timeout)

    def act(self, obs: Observation) -> Action:
        k, seats = self.scale(obs), sorted(obs.seat_positions)
        _, paid = events(obs.history, posted(obs.seat_positions, obs.game.small_blind, obs.game.big_blind))
        stacks = {s: obs.stacks[s] + paid[s] for s in seats}
        if set(stacks.values()) != {obs.game.starting_stack}:
            raise OutsideError("G5's memory needs the same stacks at the start of every hand")
        self.place, self.big_blind, self.start = obs.seat, obs.game.big_blind, obs.game.starting_stack
        body = self._hand(obs.hand_id, obs.button_seat, seats, stacks, obs.game.big_blind, obs.game.small_blind,
                          obs.seat_positions, obs.history, obs.board, obs.hole_cards)
        answer = self._ask(self._scaled({"op": "act", **body}, k), len(seats), seats.index(obs.seat),
                           obs.game.starting_stack * k, UNIT)
        self.same("whose turn it is", answer["turn"], seats.index(obs.seat))
        self.same("the price of a call", answer["to_call"], obs.to_call * k)
        self.same("the pot", answer["pot"], obs.pot * k)
        self.same("our stack", answer["stack"], obs.stack * k)
        self.counts["decisions"] += 1
        self.counts["thinking ms"] += round(answer["ms"])
        if answer["action"] == "raise":
            return self.fitting(obs, "raise", obs.bets[obs.seat] + round(answer["by"] / k))
        return self.fitting(obs, answer["action"])

    @staticmethod
    def _scaled(body: dict, k: int) -> dict:
        steps = [s if s[0] == "board" else [s[0], s[1], s[2] * k] for s in body["steps"]]
        return {**body, "stacks": [x * k for x in body["stacks"]], "steps": steps}

    def observe_hand(self, record: PublicHandRecord) -> None:
        """Its memory gets every finished hand, with what the public record shows and no more."""
        if self.program is None or self.place is None or self.place not in record.seats:
            return  # it has not sat down yet
        seats = sorted(record.seats)
        ring = seats[seats.index(record.button_seat) + 1:] + seats[:seats.index(record.button_seat) + 1]
        positions = dict.fromkeys(seats, "")
        if len(seats) == 2:
            positions[ring[1]], positions[ring[0]] = "BTN", "BB"
        else:
            positions[ring[0]], positions[ring[1]] = "SB", "BB"
        big = self.big_blind
        _, paid = events(record.actions, posted(positions, big // 2, big))
        stacks = dict.fromkeys(seats, self.start)
        body = self._hand(record.hand_id, record.button_seat, seats, stacks, big, big // 2, positions, record.actions,
                          record.board, None)
        won = [max(0, record.net[s] + paid[s]) for s in seats]
        k = UNIT // big
        self.program.ask({**self._scaled({"op": "end", **body}, k), "won": [w * k for w in won]}, self.timeout)
