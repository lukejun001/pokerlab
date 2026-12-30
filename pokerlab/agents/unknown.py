"""Opponents to attack an adaptive strategy with: players nobody has looked at, and players who set a trap.

``UnknownAgent`` is a ``Profile`` player drawn at random from its ``draw``: how many hands it plays and how, how often it
bets, folds and raises on every street, how big, and how much of it is bluffs. An experiment names only the draw, so
whoever builds a strategy can test it against players without knowing them.

``BaiterAgent`` plays like ``bait`` for ``hands`` hands and then like ``trap``, for ``trap_hands`` hands before it starts
over (0: for good). Both see every hand. With ``LBR`` as the trap and the strategy itself as its ``target`` it knows
exactly how its opponent has adjusted to the bait, which is the worst that can happen to a strategy that adjusts.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any

from pokerlab.agents.base import Agent
from pokerlab.agents.profile import STREETS, ProfileAgent
from pokerlab.engine.actions import Action
from pokerlab.engine.observations import Observation, PublicHandRecord

NORMAL = {"bet_frequency": (0.38, 0.34, 0.34), "fold_frequency": (0.42, 0.46, 0.5), "raise_frequency": (0.09, 0.06, 0.07)}


def drawn_profile(draw: int | str) -> dict[str, Any]:
    """Parameters of ``ProfileAgent`` for a random player: usually off balance in several ways at once."""
    rng = random.Random(f"unknown-{draw}")

    def moved(rate: float, distance: float) -> float:
        return 1 / (1 + math.exp(-(math.log(rate / (1 - rate)) + distance)))

    loose, wild = rng.gauss(0, 1), rng.gauss(0, 1)  # plays many hands; raises them
    params: dict[str, Any] = {
        "open_range": {k: moved(v, loose + 0.3 * wild) for k, v in {"early": .15, "middle": .2, "late": .45, "sb": .5}.items()},
        "call_range": moved(0.2, loose - 0.3 * wild), "bb_defense": rng.uniform(0.8, 2.5),
        "threebet_range": moved(0.06, wild), "call_3bet_range": moved(0.1, loose), "fourbet_range": moved(0.03, wild),
        "open_size_bb": rng.uniform(2.0, 4.0), "threebet_multiplier": rng.uniform(2.5, 4.5),
        "open_limp": {k: max(0.0, rng.gauss(0, 0.2)) for k in ("late", "sb")},
        "bluff_share": rng.uniform(0.0, 0.6),
    }
    for name, rates in NORMAL.items():
        habit = rng.gauss(0, 1)
        params[name] = {s: moved(r, habit + rng.gauss(0, 0.4)) for s, r in zip(STREETS, rates)}
    size = rng.uniform(0.3, 1.3)
    params["bet_size"] = {s: size * rng.uniform(0.75, 1.25) for s in STREETS}
    return params


class UnknownAgent(ProfileAgent):
    archetype = "Unknown"

    def __init__(self, agent_id: str | None = None, seed: int | str = 0, draw: int | str = 0) -> None:
        super().__init__(agent_id, seed, **drawn_profile(draw))


class BaiterAgent(Agent):
    archetype = "Baiter"

    def __init__(self, agent_id: str | None = None, seed: int | str = 0, bait: dict[str, Any] | None = None,
                 trap: dict[str, Any] | None = None, hands: int = 60, trap_hands: int = 0) -> None:
        from pokerlab.agents import create_agent

        super().__init__(agent_id, seed, bait=bait, trap=trap, hands=hands, trap_hands=trap_hands)
        self.faces = {name: create_agent(spec["type"], f"{self.agent_id}-{name}", f"{seed}-{name}", spec.get("params"))
                      for name, spec in (("bait", bait or {"type": "Nit"}), ("trap", trap or {"type": "Maniac"}))}
        self.hands, self.trap_hands = hands, trap_hands
        self.seen = 0
        self.stats: Counter = Counter()

    @property
    def face(self) -> str:
        at = self.seen % (self.hands + self.trap_hands) if self.trap_hands else self.seen
        return "bait" if at < self.hands else "trap"

    def new_hand(self, hand_id: int) -> None:
        super().new_hand(hand_id)
        for agent in self.faces.values():
            agent.new_hand(hand_id)

    def act(self, observation: Observation) -> Action:
        self._seat = observation.seat
        return self.faces[self.face].act(observation)

    def observe_hand(self, record: PublicHandRecord) -> None:
        for agent in self.faces.values():
            agent.observe_hand(record)
        self.stats[f"hands:{self.face}"] += 1
        self.stats[f"net:{self.face}"] += record.net.get(getattr(self, "_seat", None), 0)
        self.seen += 1

    def take_correction(self) -> float:  # asked for after the hand was observed; only the face that played has any
        return sum(agent.take_correction() for agent in self.faces.values())

    def diagnostics(self) -> dict[str, float]:
        out = {k: float(v) for k, v in self.stats.items()}
        for name, agent in self.faces.items():
            out.update({f"{name} {k}": v for k, v in agent.diagnostics().items()})
        return out
