"""Full tables for measuring how much an attacker wins from a strategy.

``attack_lineup`` seats one attacker with copies of the strategy it attacks. If
the strategy were an equilibrium of the full game, no attacker could win there,
so what an attacker does win (averaged over all seats) is a lower bound on how
exploitable the strategy is at that table. A weak attacker proves nothing.

The copies are ``SparringAgent``s: once the attacker has folded, the rest of the
hand cannot change its result, so from the flop on they finish it with the
stored blueprint instead of solving. That is most of the computing at the table.
"""

from __future__ import annotations

from typing import Any

from pokerlab.agents.experimental import ExperimentalAgent
from pokerlab.engine.actions import Action
from pokerlab.engine.observations import Observation, PublicHandRecord, Street

ATTACKS = ("trained", "lbr", "sizes", "control")


class SparringAgent(ExperimentalAgent):
    """Plays ``strategy``, but hurries through pots the attacker has left.

    ``place``: how many seats to the left of the attacker this agent sits."""

    archetype = "Sparring"

    def __init__(self, agent_id: str | None = None, seed: int | str = 0, strategy: str = "exploit",
                 strategy_params: dict[str, Any] | None = None, place: int = 1) -> None:
        super().__init__(agent_id, seed, strategy, strategy_params)
        from pokerlab.strategies.blueprint import BlueprintStrategy

        self.place = place
        self.quick = BlueprintStrategy(seed=f"{seed}-quick")

    def act(self, observation: Observation) -> Action:
        attacker = (observation.seat - self.place) % len(observation.stacks)
        if observation.street > Street.PREFLOP and not observation.in_hand[attacker]:
            return self.quick.decide(observation)
        return super().act(observation)

    def new_hand(self, hand_id: int) -> None:
        super().new_hand(hand_id)
        self.quick.new_hand(hand_id)

    def observe_hand(self, record: PublicHandRecord) -> None:
        super().observe_hand(record)
        self.quick.observe_hand(record)


def attack_lineup(target: str, attack: str, attacker: str | None = None, players: int = 6) -> list[dict]:
    """One ``Attacker`` and ``players - 1`` copies of ``target``.

    ``trained`` plays the best response stored at ``attacker`` (``solver.blueprint --attack``). ``lbr`` plays it
    too, except in the pots the target solves live, where it plays a local best response (``agents.lbr``).
    ``sizes`` also looks for preflop raises of a size the target answers badly.
    ``control`` is the target itself, which should win nothing."""
    if attack == "trained":
        if not attacker:
            raise ValueError("the trained attack needs the file of a trained attacker")
        first = {"type": "Experimental", "params": {"strategy": "blueprint", "strategy_params": {"path": attacker}}}
    elif attack in ("lbr", "sizes"):
        first = {"type": "LBR", "params": {"target": target, "deep": True, "attacker": attacker,
                                           "preflop": "sizes" if attack == "sizes" else "target"}}
    elif attack == "control":
        first = {"type": "Experimental", "params": {"strategy": target}}
    else:
        raise ValueError(f"unknown attack {attack!r}; choose from {', '.join(ATTACKS)}")
    return [dict(first, id="Attacker")] + [
        {"type": "Sparring", "id": f"Target{k}", "params": {"strategy": target, "place": k}} for k in range(1, players)]
