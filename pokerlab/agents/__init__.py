"""Agent registry: build any agent from its config name."""

from __future__ import annotations

import importlib
from typing import Any

from pokerlab.agents.base import Agent
from pokerlab.agents.experimental import ExperimentalAgent
from pokerlab.agents.opponents import ARCHETYPES
from pokerlab.agents.profile import ProfileAgent
from pokerlab.agents.unknown import BaiterAgent, UnknownAgent

AGENT_TYPES: dict[str, type[Agent]] = {**ARCHETYPES, "Experimental": ExperimentalAgent, "Profile": ProfileAgent,
                                      "Unknown": UnknownAgent, "Baiter": BaiterAgent}
# Registered by import path: these modules use the solver, which itself imports from this package.
LAZY_TYPES: dict[str, str] = {"LBR": "pokerlab.agents.lbr:LBRAgent",
                              "Sparring": "pokerlab.agents.sparring:SparringAgent"}


def agent_names() -> list[str]:
    return sorted([*AGENT_TYPES, *LAZY_TYPES])


def create_agent(kind: str, agent_id: str, seed: int | str = 0, params: dict[str, Any] | None = None) -> Agent:
    """``kind`` is a registered name (``TAG``, ``Experimental``, ``LBR``...) or ``module:Class``."""
    kind = LAZY_TYPES.get(kind, kind)
    if kind in AGENT_TYPES:
        cls = AGENT_TYPES[kind]
    elif ":" in kind:
        module_name, class_name = kind.split(":", 1)
        cls = getattr(importlib.import_module(module_name), class_name)
    else:
        raise ValueError(f"unknown agent type {kind!r}; choose from {agent_names()} or module:Class")
    return cls(agent_id=agent_id, seed=seed, **(params or {}))


__all__ = ["Agent", "AGENT_TYPES", "LAZY_TYPES", "agent_names", "create_agent", "ExperimentalAgent", "ProfileAgent"]
