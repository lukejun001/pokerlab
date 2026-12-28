"""Agent actions and their validation."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import random


class ActionType(str, Enum):
    FOLD = "fold"
    CHECK = "check"
    CALL = "call"
    BET = "bet"
    RAISE = "raise"


@dataclass(frozen=True, slots=True)
class Action:
    """An agent decision. ``amount`` is the *raise-to* total for this street
    (PokerKit semantics) and is required only for BET and RAISE.

    ``odds`` may say what the action was drawn from: ``((action, probability), ...)``, or a
    function that works it out. Only ``analysis.luck`` uses it; other players never see it."""

    type: ActionType
    amount: int | None = None
    odds: Odds | Callable[[], Odds] | None = field(default=None, compare=False, repr=False)

    @staticmethod
    def fold() -> Action:
        return Action(ActionType.FOLD)

    @staticmethod
    def check() -> Action:
        return Action(ActionType.CHECK)

    @staticmethod
    def call() -> Action:
        return Action(ActionType.CALL)

    @staticmethod
    def bet(amount: int) -> Action:
        return Action(ActionType.BET, int(amount))

    @staticmethod
    def raise_to(amount: int) -> Action:
        return Action(ActionType.RAISE, int(amount))


Odds = tuple[tuple[Action, float], ...]


class InvalidActionError(ValueError):
    pass


def with_odds(action: Action, options: list[tuple[Action, float]]) -> Action:
    """``action`` with the weighted options it was drawn from."""
    total = sum(w for _, w in options)
    return replace(action, odds=tuple((a, w / total) for a, w in options if w > 0)) if total > 0 else action


def resampled(draw: Callable[[], Action], rng: random.Random, seed: str, draws: int = 24) -> Odds:
    """Odds of a decision that only its own code knows: made again ``draws`` times with other random numbers.
    ``rng`` is the one ``draw`` uses; it is left as it was."""
    state = rng.getstate()
    rng.seed(f"odds-{seed}")
    try:
        return tuple((draw(), 1 / draws) for _ in range(draws))
    finally:
        rng.setstate(state)


def validate(action: object, legal: frozenset[ActionType], min_to: int | None, max_to: int | None) -> Action:
    """Return ``action`` if it is legal in the current spot, else raise."""
    if not isinstance(action, Action):
        raise InvalidActionError(f"agent returned {type(action).__name__}, expected Action")
    if action.type not in legal:
        raise InvalidActionError(f"{action.type.value} is not legal here (legal: {sorted(a.value for a in legal)})")
    if action.type in (ActionType.BET, ActionType.RAISE):
        if not isinstance(action.amount, int) or isinstance(action.amount, bool):
            raise InvalidActionError(f"{action.type.value} requires an integer amount")
        if not min_to <= action.amount <= max_to:
            raise InvalidActionError(
                f"{action.type.value} to {action.amount} outside legal range [{min_to}, {max_to}]"
            )
    elif action.amount is not None:
        raise InvalidActionError(f"{action.type.value} must not carry an amount")
    return action
