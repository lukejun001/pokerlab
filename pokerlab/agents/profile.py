"""``ProfileAgent``: an opponent driven by measured frequencies.

Preflop it uses the shared range model (``HeuristicAgent.preflop``) with ranges
and sizes taken from a player's profile, plus ``open_limp``: per position, the
share of hands just below the raising range that limp in an unopened pot
(real players limp mostly from the small blind). Postflop, instead of
hand-written rules, it works from per-street targets:

* ``bet_frequency``   — how often it bets when no bet is faced
* ``fold_frequency``  — how often it folds to a bet
* ``raise_frequency`` — how often it raises a bet
* ``bet_size``        — bet size as a fraction of the pot (raises use the same fraction)
* ``bluff_share``     — part of the bets and raises made with hands from the weak end

Each decision ranks the current hand against random holdings on a board of the
same size (a percentile of ``heuristic_equity``), then bets or raises the top of
that ranking plus a share of bluffs, folds the bottom and calls the rest.
Hands that reach later streets are stronger than random, so the realized
frequencies differ from the parameters; ``pokerlab.history.fitting``
calibrates the parameters until the simulated frequencies match a profile.
"""

from __future__ import annotations

import copy
import random
from bisect import bisect_left, bisect_right
from functools import lru_cache
from typing import Any

from pokerlab.agents.heuristics import (
    HandFeatures,
    analyze_hand,
    bet_pot_fraction,
    check_or_call,
    check_or_fold,
    heuristic_equity,
    open_raise,
    position_bucket,
)
from pokerlab.agents.opponents import HeuristicAgent
from pokerlab.engine.actions import Action
from pokerlab.engine.observations import Observation

STREETS = ("flop", "turn", "river")

PROFILE_DEFAULTS: dict[str, Any] = {
    "open_limp": {"early": 0.0, "middle": 0.0, "late": 0.0, "sb": 0.0},
    "bet_frequency": {"flop": 0.45, "turn": 0.38, "river": 0.3},
    "fold_frequency": {"flop": 0.45, "turn": 0.45, "river": 0.5},
    "raise_frequency": {"flop": 0.1, "turn": 0.08, "river": 0.06},
    "bet_size": {"flop": 0.55, "turn": 0.7, "river": 0.8},
    "bluff_share": 0.3,
}

_CDF_SAMPLES = 4000


@lru_cache(maxsize=None)
def strength_cdf(board_size: int) -> tuple[float, ...]:
    """Sorted ``heuristic_equity`` of random hands on random boards of ``board_size`` cards."""
    rng = random.Random(f"strength-cdf-{board_size}")
    values = []
    for _ in range(_CDF_SAMPLES):
        cards = rng.sample(range(52), 2 + board_size)
        values.append(heuristic_equity(analyze_hand((cards[0], cards[1]), tuple(cards[2:])), 1))
    return tuple(sorted(values))


def strength_percentile(features: HandFeatures, board_size: int, rng: random.Random) -> float:
    """0..1 rank of this hand among random holdings; ties are spread uniformly."""
    cdf = strength_cdf(board_size)
    value = heuristic_equity(features, 1)
    lo, hi = bisect_left(cdf, value), bisect_right(cdf, value)
    return (lo + rng.random() * (hi - lo)) / len(cdf)


class ProfileAgent(HeuristicAgent):
    archetype = "Profile"

    def __init__(self, agent_id: str | None = None, seed: int | str = 0, **params: Any) -> None:
        postflop = copy.deepcopy(PROFILE_DEFAULTS)
        for key in list(params):
            if key in postflop:
                value = params.pop(key)
                postflop[key] = {**postflop[key], **value} if isinstance(postflop[key], dict) else value
        super().__init__(agent_id, seed, **params)
        self.q = postflop
        self.params = {**self.params, **postflop}

    def preflop(self, obs: Observation, spot, pct: float) -> Action:
        bucket = position_bucket(obs)
        if spot.situation in ("unopened", "limped") and bucket != "bb":
            open_width = self.p["open_range"][bucket] * (0.75 if spot.limpers else 1.0)
            if self.in_range(pct, open_width):
                return self.sized(obs, open_raise(obs, spot, self.p["open_size_bb"]))
            if self.in_range(pct, open_width + self.q["open_limp"][bucket]):
                return check_or_call(obs)
            return check_or_fold(obs)
        return super().preflop(obs, spot, pct)

    def postflop(self, obs: Observation, s) -> Action:
        street = STREETS[obs.street - 1]
        q = self.q
        pct = strength_percentile(s.features, len(obs.board), self.rng)
        bluff = q["bluff_share"]
        size = q["bet_size"][street]

        if not s.facing_bet:
            freq = q["bet_frequency"][street]
            value_cut = 1 - freq * (1 - bluff)
            if pct >= value_cut or self.chance(freq * bluff / max(value_cut, 1e-6)):
                return bet_pot_fraction(obs, size)
            return check_or_fold(obs)

        raise_freq = q["raise_frequency"][street]
        if pct >= 1 - raise_freq * (1 - bluff):
            return bet_pot_fraction(obs, size)
        if pct < q["fold_frequency"][street]:
            if self.chance(raise_freq * bluff / max(q["fold_frequency"][street], 1e-6)):
                return bet_pot_fraction(obs, size)
            return check_or_fold(obs)
        return check_or_call(obs)
