"""Strategy interface for the experimental agent.

A ``Strategy`` turns an ``Observation`` into an ``Action``. The experimental
agent delegates every decision to one, so a lookup-table, CFR, solver-backed,
search-based or neural strategy plugs in without touching the engine or the
batch controller: implement ``decide`` and name the class in the config::

    experimental:
      strategy: mypackage.cfr:CFRStrategy
      strategy_params: {table_path: tables/cfr_100bb.npz}

Native (C++/Rust) solvers would be wrapped behind a ``Strategy`` subclass
through their Python bindings.
"""

from __future__ import annotations

import importlib
import random
from abc import ABC, abstractmethod
from typing import Any

from pokerlab.engine.actions import Action
from pokerlab.engine.observations import Observation, PublicHandRecord


class Strategy(ABC):
    name = "strategy"

    def __init__(self, seed: int | str = 0, **params: Any) -> None:
        self.params = params
        self.seed = seed
        self.rng = random.Random(seed)

    @abstractmethod
    def decide(self, observation: Observation) -> Action: ...

    def new_hand(self, hand_id: int) -> None:
        """See ``Agent.new_hand``. A strategy made of others passes this on."""
        self.rng.seed(f"{self.seed}-{hand_id}")

    def observe_hand(self, record: PublicHandRecord) -> None:
        """Public result of each finished hand, for opponent modeling."""

    def take_correction(self) -> float:
        """Luck of this strategy's own sampling in the last hand (chips, zero-mean); 0 if unknown."""
        return 0.0


class AgentStrategy(Strategy):
    """Runs any agent as a strategy, e.g. ``archetype:TAG`` as a control group."""

    def __init__(self, agent, seed: int | str = 0) -> None:
        super().__init__(seed)
        self.agent = agent
        self.name = f"archetype:{agent.archetype}"

    def decide(self, observation: Observation) -> Action:
        return self.agent.act(observation)

    def new_hand(self, hand_id: int) -> None:
        self.agent.new_hand(hand_id)

    def observe_hand(self, record: PublicHandRecord) -> None:
        self.agent.observe_hand(record)


def parse_spec(spec: str) -> tuple[str, dict[str, Any]]:
    """Split ``name?key=value&key=value`` into the name and its parameters.

    Values are read as JSON where possible (``true``, ``16``, ``0.5``,
    ``[0.33,0.75]``) and kept as strings otherwise, so variants can be named
    on the command line: ``gto?turn_lookahead=true&river_cards=16``.
    """
    import json

    name, _, query = spec.partition("?")
    params: dict[str, Any] = {}
    for part in filter(None, query.split("&")):
        key, _, value = part.partition("=")
        try:
            params[key] = json.loads(value)
        except ValueError:
            if value[:1] in "[{":
                raise ValueError(f"malformed value for {key!r} in strategy spec {spec!r}") from None
            params[key] = value
    return name, params


def split_specs(text: str) -> list[str]:
    """Split a comma-separated list of specs, keeping commas inside brackets
    (``gto,gto?bets=[0.33,0.75,1.5]`` is two specs)."""
    out, depth, current = [], 0, []
    for ch in text:
        depth += ch in "[{"
        depth -= ch in "]}"
        if ch == "," and depth == 0:
            out.append("".join(current).strip())
            current = []
        else:
            current.append(ch)
    out.append("".join(current).strip())
    return [s for s in out if s]


def load_strategy(spec: str, seed: int | str = 0, **params: Any) -> Strategy:
    """Build a strategy from ``equity`` (built-in default), ``gto`` (heads-up
    solver), ``exploit`` (solver plus opponent modeling), ``adaptive`` (the same within fixed limits,
    optionally playing like a person), ``blueprint`` (six-handed
    self-play solution), ``archetype:<Name>``
    or an import path ``package.module:ClassName``, optionally followed by
    ``?key=value&...`` parameters (see ``parse_spec``)."""
    spec, extra = parse_spec(spec)
    params = {**extra, **params}
    if spec in ("equity", "heuristic", "default"):
        from pokerlab.strategies.heuristic import EquityStrategy

        return EquityStrategy(seed=seed, **params)
    if spec == "gto":
        from pokerlab.strategies.gto import GTOStrategy

        return GTOStrategy(seed=seed, **params)
    if spec == "exploit":
        from pokerlab.strategies.exploit import ExploitStrategy

        return ExploitStrategy(seed=seed, **params)
    if spec == "adaptive":
        from pokerlab.strategies.adaptive import AdaptiveStrategy

        return AdaptiveStrategy(seed=seed, **params)
    if spec == "blueprint":
        from pokerlab.strategies.blueprint import BlueprintStrategy

        return BlueprintStrategy(seed=seed, **params)
    if spec.startswith("archetype:"):
        from pokerlab.agents.opponents import ARCHETYPES

        name = spec.split(":", 1)[1]
        if name not in ARCHETYPES:
            raise ValueError(f"unknown archetype {name!r}; choose from {sorted(ARCHETYPES)}")
        return AgentStrategy(ARCHETYPES[name](agent_id=name, seed=seed, **params), seed)
    module_name, _, class_name = spec.partition(":")
    if not class_name:
        raise ValueError(f"strategy {spec!r} must be 'equity', 'gto', 'exploit', 'blueprint', 'archetype:<Name>' or 'module:Class'")
    cls = getattr(importlib.import_module(module_name), class_name)
    if not (isinstance(cls, type) and issubclass(cls, Strategy)):
        raise TypeError(f"{spec} is not a Strategy subclass")
    return cls(seed=seed, **params)
