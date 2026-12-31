"""Do an outside bot and our engine play by the same rules? Before any match counts.

    python -m pokerlab.connectors.outside_check sharingan --hands 2000
    python -m pokerlab.connectors.outside_check g5 --hands 2000 --command '["dotnet", "G5Bridge.dll"]'

Random players play hands with odd sizes, short raises and all-ins. In every spot of one seat the bot is asked as well, and the
adapter (``connectors.outside``) compares whose turn it is, what a call costs, the pot and what may be raised. Its answers are
counted, not played. Prints every kind of difference with an example, and how long it takes to decide."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import Counter
from pathlib import Path

from pokerlab.agents.base import Agent
from pokerlab.connectors.outside import G5Agent, OutsideError, SharinganAgent
from pokerlab.engine.actions import Action, ActionType, validate
from pokerlab.engine.game import play_hand
from pokerlab.engine.observations import GameInfo
from pokerlab.engine.rake import RakeConfig, make_rake_function


class Wild(Agent):
    """Any legal action, any size."""

    def act(self, obs):
        r, legal = self.rng.random(), obs.legal_actions
        if obs.min_raise_to is not None and r < 0.3:
            low, high = obs.min_raise_to, obs.max_raise_to
            pot = obs.pot + obs.to_call
            to = self.rng.choice([low, low + self.rng.randrange(obs.game.big_blind), max(obs.bets) + round(self.rng.choice([0.33, 0.5, 0.75, 1, 1.5]) * pot),
                                  self.rng.randint(low, high), high if self.rng.random() < 0.3 else low])
            return Action(ActionType.RAISE if ActionType.RAISE in legal else ActionType.BET, min(max(to, low), high))
        if ActionType.CHECK in legal:
            return Action.check()
        return Action.fold() if r > 0.85 else Action.call()


class Asked(Wild):
    """Plays wildly, but asks ``bot`` first."""

    def __init__(self, bot, seed) -> None:
        super().__init__("Asked", seed)
        self.bot, self.asked, self.wrong, self.answers, self.examples, self.times = bot, 0, Counter(), Counter(), {}, []

    def new_hand(self, hand_id) -> None:
        super().new_hand(hand_id)
        self.bot.new_hand(hand_id)

    def _try(self, what, where) -> None:
        started = time.perf_counter()
        try:
            answer = what()
            if answer is not None:
                self.answers[answer.type.value] += 1
                self.times.append(time.perf_counter() - started)
        except OutsideError as e:
            kind = str(e).split(" is ")[0][:80]
            self.wrong[kind] += 1
            self.examples.setdefault(kind, f"{e} | {where}"[:900])
            if hasattr(self.bot, "close"):
                self.bot.close()

    def act(self, obs):
        self.asked += 1
        self._try(lambda: validate(self.bot.act(obs), obs.legal_actions, obs.min_raise_to, obs.max_raise_to), obs.history)
        return super().act(obs)

    def observe_hand(self, record) -> None:
        self._try(lambda: self.bot.observe_hand(record), record.actions)


def check(bot, hands: int, players: int = 6, stack_bb: int = 100, seed: int = 1) -> dict:
    game = GameInfo(players, 25, 50, stack_bb * 50, 0.0, None, False, "independent")
    asked = Asked(bot, f"asked-{seed}")
    seats = {0: asked, **{s: Wild(f"Wild{s}", f"{seed}-{s}") for s in range(1, players)}}
    for hand in range(hands):
        for a in seats.values():
            a.new_hand(hand)
        result = play_hand(agents=seats, seats=range(players), button_seat=hand % players, stacks=dict.fromkeys(range(players), stack_bb * 50),
                           game=game, rake_function=make_rake_function(RakeConfig()), deck_rng=random.Random(f"check-{seed}-{hand}"), hand_id=hand, strict=True)
        asked.observe_hand(result.public_record())
    ms = sorted(1000 * t for t in asked.times) or [0.0]
    return {"hands": hands, "decisions": asked.asked, "differences": dict(asked.wrong), "examples": asked.examples, "answers": dict(asked.answers),
            "ms": {"middle": round(ms[len(ms) // 2], 1), "99%": round(ms[int(len(ms) * 0.99)], 1), "worst": round(ms[-1], 1)}, "bot": bot.diagnostics()}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("bot", choices=["sharingan", "g5"])
    p.add_argument("--hands", type=int, default=2000)
    p.add_argument("--stack", type=int, default=100, help="in big blinds")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--url", default="http://127.0.0.1:8080")
    p.add_argument("--command", help="starts the bot's program: a JSON list, or the name of a file with one")
    a = p.parse_args(argv)
    command = a.command and json.loads(a.command if a.command.lstrip().startswith("[") else Path(a.command).read_text(encoding="utf-8"))
    bot = SharinganAgent(seed=a.seed, url=a.url, command=command) if a.bot == "sharingan" else G5Agent(seed=a.seed, command=command)
    out = check(bot, a.hands, stack_bb=a.stack, seed=a.seed)
    print(json.dumps(out, indent=1, default=str))
    print("SAME RULES" if not out["differences"] else "THE RULES DIFFER")
    return bool(out["differences"])


if __name__ == "__main__":
    raise SystemExit(main())
