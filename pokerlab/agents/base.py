"""The interface every player implements."""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from typing import Any

from pokerlab.engine.actions import Action
from pokerlab.engine.observations import Observation, PublicHandRecord


class Agent(ABC):
    """A poker player.

    The engine calls ``act`` whenever it is this agent's turn and
    ``observe_hand`` with the public record of every finished hand. Agents get
    no other access to the game: ``Observation`` is all they can see.

    ``agent_id`` names this seat's player in reports (e.g. ``TAG_2``);
    ``archetype`` groups agents of the same kind.

    The controller builds a fresh agent, with a chunk-specific seed, at the
    start of every simulation chunk, so per-run state can live in ``__init__``.
    """

    archetype: str = "Agent"

    def __init__(self, agent_id: str | None = None, seed: int | str = 0, **params: Any) -> None:
        self.agent_id = agent_id or self.archetype
        self.params = params
        self.seed = seed
        self.rng = random.Random(seed)

    def new_hand(self, hand_id: int) -> None:
        """Start a hand of a simulation with random numbers of its own, so that what happened in earlier hands
        does not change this one's luck: two versions of a player then meet the same luck in every hand."""
        self.rng.seed(f"{self.seed}-{hand_id}")

    @abstractmethod
    def act(self, observation: Observation) -> Action: ...

    def observe_hand(self, record: PublicHandRecord) -> None:
        """Public summary of a finished hand (shown cards only)."""

    def diagnostics(self) -> dict[str, float]:
        """Counters worth reporting after a run (summed over chunks by the batch runner)."""
        return {}

    def take_correction(self) -> float:
        """Luck of this agent's own randomized choices in the last hand, in chips
        (zero-mean; see ``analysis.luck``). Agents that cannot estimate it return 0."""
        return 0.0
