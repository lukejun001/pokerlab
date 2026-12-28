"""The agent under study. All of its decisions come from a pluggable ``Strategy``."""

from __future__ import annotations

from typing import Any

from pokerlab.agents.base import Agent
from pokerlab.engine.actions import Action
from pokerlab.engine.observations import Observation, PublicHandRecord
from pokerlab.strategies.base import load_strategy


class ExperimentalAgent(Agent):
    archetype = "Experimental"

    def __init__(
        self,
        agent_id: str | None = None,
        seed: int | str = 0,
        strategy: str = "equity",
        strategy_params: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(agent_id, seed, strategy=strategy, strategy_params=strategy_params)
        self.strategy = load_strategy(strategy, seed, **(strategy_params or {}))

    def new_hand(self, hand_id: int) -> None:
        super().new_hand(hand_id)
        self.strategy.new_hand(hand_id)

    def act(self, observation: Observation) -> Action:
        return self.strategy.decide(observation)

    def observe_hand(self, record: PublicHandRecord) -> None:
        self.strategy.observe_hand(record)

    def take_correction(self) -> float:
        return self.strategy.take_correction()

    def diagnostics(self) -> dict[str, float]:
        stats = getattr(self.strategy, "stats", None)
        return {k: float(v) for k, v in stats.items()} if stats else {}
