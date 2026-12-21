"""Per-player tendencies counted from ``HandRecord``s.

A ``PlayerProfile`` holds raw counts (opportunities and actions), so profiles
merge by addition and every rate has an honest denominator:

* RFI (raise first in) by position bucket: raised when everyone before folded.
  Open-limp: called the big blind instead. Big blind excluded.
* Cold call / 3-bet: first decision facing exactly one raise (big blind
  counted separately as ``bb_call``).
* Versus 3-bet: the opener's first decision facing exactly one re-raise.
* Postflop, per street: ``bet`` = bet when no bet was faced, over decisions
  with no bet to face; ``fold``/``call``/``raise`` over decisions facing a bet.
* WTSD, W$SD (won chips: net > 0) and win rate in bb/100 where nets are known.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

from pokerlab.analysis.statistics import action_flags
from pokerlab.engine.actions import ActionType
from pokerlab.engine.observations import Street, position_group
from pokerlab.history.records import HandRecord

BUCKETS = ("early", "middle", "late", "sb")
STREETS = ("flop", "turn", "river")
PRIOR_OPPORTUNITIES = 20  # shrink sparse rates toward the population


def _buckets() -> dict[str, int]:
    return dict.fromkeys(BUCKETS, 0)


def _streets() -> dict[str, int]:
    return dict.fromkeys(STREETS, 0)


def _streets_f() -> dict[str, float]:
    return dict.fromkeys(STREETS, 0.0)


def bucket_of(position: str) -> str:
    if position in ("SB", "BB"):
        return position.lower()
    return position_group(position)


@dataclass
class PlayerProfile:
    name: str
    hands: int = 0
    net_hands: int = 0  # hands whose result is known
    net_bb: float = 0.0
    vpip: int = 0
    pfr: int = 0
    rfi_opportunities: dict[str, int] = field(default_factory=_buckets)
    rfi: dict[str, int] = field(default_factory=_buckets)
    open_limps: dict[str, int] = field(default_factory=_buckets)
    open_size_bb: float = 0.0  # sum, over ``rfi`` raises
    cold_call_opportunities: int = 0
    cold_calls: int = 0
    bb_vs_open: int = 0
    bb_calls: int = 0
    threebet_opportunities: int = 0
    threebets: int = 0
    threebet_ratio: float = 0.0  # sum of 3-bet size / open size
    vs_3bet: int = 0
    vs_3bet_folds: int = 0
    vs_3bet_calls: int = 0
    vs_3bet_fourbets: int = 0
    checked_to: dict[str, int] = field(default_factory=_streets)
    bets: dict[str, int] = field(default_factory=_streets)
    bet_size_sum: dict[str, float] = field(default_factory=_streets_f)  # bet / pot, where the pot is known
    bet_size_n: dict[str, int] = field(default_factory=_streets)
    facing_bet: dict[str, int] = field(default_factory=_streets)
    folds: dict[str, int] = field(default_factory=_streets)
    calls: dict[str, int] = field(default_factory=_streets)
    raises: dict[str, int] = field(default_factory=_streets)
    saw_flop: int = 0
    showdowns: int = 0
    showdowns_won: int = 0

    def merge(self, other: PlayerProfile) -> None:
        for f in fields(self):
            if f.name == "name":
                continue
            mine, theirs = getattr(self, f.name), getattr(other, f.name)
            if isinstance(mine, dict):
                for key, value in theirs.items():
                    mine[key] = mine.get(key, 0) + value
            else:
                setattr(self, f.name, mine + theirs)

    # --- rates ---------------------------------------------------------------

    def rates(self, prior: PlayerProfile | None = None, k: float = PRIOR_OPPORTUNITIES) -> dict[str, Any]:
        """Frequencies; with ``prior``, each is shrunk toward the prior's rate by ``k`` opportunities."""

        def r(num_attr: str, den_attr: str, key: str | None = None) -> float | None:
            num, den = getattr(self, num_attr), getattr(self, den_attr)
            pnum, pden = (getattr(prior, num_attr), getattr(prior, den_attr)) if prior else (0, 0)
            if key is not None:
                num, den = num[key], den[key]
                pnum, pden = (pnum[key], pden[key]) if prior else (0, 0)
            if pden:
                return (num + k * pnum / pden) / (den + k)
            return num / den if den else None

        rfi_total = sum(self.rfi.values())
        return {
            "hands": self.hands,
            "vpip": r("vpip", "hands"),
            "pfr": r("pfr", "hands"),
            "rfi": {b: r("rfi", "rfi_opportunities", b) for b in BUCKETS},
            "open_limp": {b: r("open_limps", "rfi_opportunities", b) for b in BUCKETS},
            "open_size_bb": self.open_size_bb / rfi_total if rfi_total else None,
            "cold_call": r("cold_calls", "cold_call_opportunities"),
            "bb_call": r("bb_calls", "bb_vs_open"),
            "threebet": r("threebets", "threebet_opportunities"),
            "threebet_ratio": self.threebet_ratio / self.threebets if self.threebets else None,
            "vs3bet_fold": r("vs_3bet_folds", "vs_3bet"),
            "vs3bet_call": r("vs_3bet_calls", "vs_3bet"),
            "vs3bet_fourbet": r("vs_3bet_fourbets", "vs_3bet"),
            "bet": {s: r("bets", "checked_to", s) for s in STREETS},
            "bet_size": {s: self.bet_size_sum[s] / self.bet_size_n[s] if self.bet_size_n[s] else None
                         for s in STREETS},
            "fold": {s: r("folds", "facing_bet", s) for s in STREETS},
            "call": {s: r("calls", "facing_bet", s) for s in STREETS},
            "raise": {s: r("raises", "facing_bet", s) for s in STREETS},
            "wtsd": r("showdowns", "saw_flop"),
            "wsd": r("showdowns_won", "showdowns"),
            "bb100": 100 * self.net_bb / self.net_hands if self.net_hands else None,
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PlayerProfile:
        return cls(**data)


class ProfileSet:
    """Profiles by player name, built hand by hand."""

    def __init__(self) -> None:
        self.players: dict[str, PlayerProfile] = {}
        self.hands = 0

    def get(self, name: str) -> PlayerProfile:
        profile = self.players.get(name)
        if profile is None:
            profile = self.players[name] = PlayerProfile(name)
        return profile

    def add_all(self, hands: Iterable[HandRecord]) -> ProfileSet:
        for hand in hands:
            self.add(hand)
        return self

    def add(self, hand: HandRecord) -> None:
        self.hands += 1
        n = hand.num_players
        profiles = [self.get(name) for name in hand.players]
        buckets = [bucket_of(p) for p in hand.positions]

        flags = action_flags(hand.actions, range(n))
        for seat, prof in enumerate(profiles):
            prof.hands += 1
            prof.vpip += flags[seat].vpip
            prof.pfr += flags[seat].pfr
            if hand.net[seat] is not None:
                prof.net_hands += 1
                prof.net_bb += hand.net[seat] / hand.big_blind
        for seat in hand.flop_seats:
            profiles[seat].saw_flop += 1
        for seat in hand.showdown_seats:
            profiles[seat].showdowns += 1
            net = hand.net[seat]
            profiles[seat].showdowns_won += net is not None and net > 0

        raises = limpers = 0
        opener: int | None = None
        open_to = 0.0
        seen_rfi: set[int] = set()
        seen_open: set[int] = set()
        seen_3bet: set[int] = set()
        for a, pot in zip(hand.actions, hand.pot_before):
            prof = profiles[a.seat]
            if a.street == Street.PREFLOP:
                bucket = buckets[a.seat]
                if raises == 0 and limpers == 0 and bucket != "bb" and a.seat not in seen_rfi:
                    seen_rfi.add(a.seat)
                    prof.rfi_opportunities[bucket] += 1
                    if a.type is ActionType.RAISE:
                        prof.rfi[bucket] += 1
                        prof.open_size_bb += a.amount / hand.big_blind
                    elif a.type is ActionType.CALL:
                        prof.open_limps[bucket] += 1
                if raises == 1 and a.seat != opener and a.seat not in seen_open:
                    seen_open.add(a.seat)
                    prof.threebet_opportunities += 1
                    if a.type is ActionType.RAISE:
                        prof.threebets += 1
                        if open_to:
                            prof.threebet_ratio += a.amount / open_to
                    if bucket == "bb":
                        prof.bb_vs_open += 1
                        prof.bb_calls += a.type is ActionType.CALL
                    else:
                        prof.cold_call_opportunities += 1
                        prof.cold_calls += a.type is ActionType.CALL
                if raises == 2 and a.seat == opener and a.seat not in seen_3bet:
                    seen_3bet.add(a.seat)
                    prof.vs_3bet += 1
                    prof.vs_3bet_folds += a.type is ActionType.FOLD
                    prof.vs_3bet_calls += a.type is ActionType.CALL
                    prof.vs_3bet_fourbets += a.type is ActionType.RAISE
                if a.type is ActionType.RAISE:
                    raises += 1
                    if opener is None:
                        opener, open_to = a.seat, a.amount
                elif a.type is ActionType.CALL and raises == 0:
                    limpers += 1
                continue

            street = STREETS[a.street - 1]
            if a.type in (ActionType.CHECK, ActionType.BET):
                prof.checked_to[street] += 1
                if a.type is ActionType.BET:
                    prof.bets[street] += 1
                    if pot:
                        prof.bet_size_sum[street] += a.amount / pot
                        prof.bet_size_n[street] += 1
            else:
                prof.facing_bet[street] += 1
                if a.type is ActionType.FOLD:
                    prof.folds[street] += 1
                elif a.type is ActionType.CALL:
                    prof.calls[street] += 1
                else:
                    prof.raises[street] += 1

    def merge(self, other: ProfileSet) -> None:
        self.hands += other.hands
        for name, profile in other.players.items():
            self.get(name).merge(profile)

    def population(self, names: Iterable[str] | None = None) -> PlayerProfile:
        """Everyone (or ``names``) pooled into one profile."""
        pooled = PlayerProfile("population")
        for name in names if names is not None else self.players:
            pooled.merge(self.players[name])
        return pooled

    def ranked(self, min_hands: int = 0) -> list[PlayerProfile]:
        return sorted((p for p in self.players.values() if p.hands >= min_hands), key=lambda p: -p.hands)

    # --- persistence ---------------------------------------------------------

    def save(self, path: str | Path, sources: Iterable[str] = ()) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "format": "pokerlab-profiles/1",
            "sources": list(sources),
            "hands": self.hands,
            "players": {name: p.to_dict() for name, p in self.players.items()},
        }
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> ProfileSet:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("format") != "pokerlab-profiles/1":
            raise ValueError(f"{path} is not a pokerlab profiles file")
        profiles = cls()
        profiles.hands = data["hands"]
        profiles.players = {name: PlayerProfile.from_dict(p) for name, p in data["players"].items()}
        return profiles
