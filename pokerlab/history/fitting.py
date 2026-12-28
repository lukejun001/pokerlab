"""Fit ``Profile`` agents to real players' profiles.

1. ``targets``: each player's rates, shrunk toward the pooled population so
   sparse spots (few opportunities) lean on what everyone did.
2. ``initial_params``: a first guess that maps rates straight onto the range
   model and the postflop frequencies; sizes are copied from the data.
3. ``fit_table``: simulate the fitted players together, measure them with the
   same profile code used on the real hands, nudge each parameter toward its
   target, and repeat. A final run on a fresh seed reports how close the fit is.

Only frequencies are fitted. Which hands a player shows down with, and how bet
sizes vary with hand strength, are not modeled yet.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from pokerlab.agents.opponents import BASE_DEFAULTS
from pokerlab.agents.profile import PROFILE_DEFAULTS
from pokerlab.history.profiles import BUCKETS, STREETS, PlayerProfile, ProfileSet
from pokerlab.simulation.batch import run_batch
from pokerlab.simulation.configurations import SimulationConfig

MIN_OPPORTUNITIES = 30  # simulated opportunities needed before a parameter is adjusted
GAIN = 0.8  # damping of each calibration step

# Stats compared in fit reports: (label, key in rates(), sub-key or None)
FIT_STATS: list[tuple[str, str, str | None]] = [
    ("VPIP", "vpip", None),
    ("PFR", "pfr", None),
    *[(f"RFI {b}", "rfi", b) for b in BUCKETS],
    ("limp sb", "open_limp", "sb"),
    ("cold call", "cold_call", None),
    ("BB call", "bb_call", None),
    ("3-bet", "threebet", None),
    ("call 3-bet", "vs3bet_call", None),
    ("4-bet", "vs3bet_fourbet", None),
    *[(f"bet {s}", "bet", s) for s in STREETS],
    *[(f"fold {s}", "fold", s) for s in STREETS],
    *[(f"raise {s}", "raise", s) for s in STREETS],
]


def _clip(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def _get(rates: dict[str, Any], key: str, sub: str | None) -> float | None:
    value = rates.get(key)
    return value.get(sub) if sub is not None and isinstance(value, dict) else value


def targets(profile: PlayerProfile, population: PlayerProfile) -> dict[str, Any]:
    """The rates a fitted agent should reproduce."""
    rates = profile.rates(prior=population)
    own = profile.rates()
    for key in ("open_size_bb", "threebet_ratio", "bet_size"):  # averages, not shrunk
        rates[key] = own[key] if own[key] is not None else population.rates()[key]
        if isinstance(rates[key], dict):
            pop = population.rates()[key]
            rates[key] = {s: v if v is not None else pop[s] for s, v in rates[key].items()}
    return rates


def initial_params(t: dict[str, Any]) -> dict[str, Any]:
    """First-guess ``Profile`` parameters from target rates."""
    base_open = BASE_DEFAULTS["open_range"]
    rfi = dict(t["rfi"])
    if rfi["early"] is None and rfi["middle"] is not None:  # e.g. 6-max data has no early seats
        rfi["early"] = 0.75 * rfi["middle"]
    open_range = {b: _clip(rfi[b] if rfi[b] is not None else base_open[b], 0.005, 0.95) for b in BUCKETS}
    avg_open = sum(open_range.values()) / len(open_range)

    def rate(key: str, default: float) -> float:
        value = t.get(key)
        return default if value is None else value

    call_range = _clip(rate("cold_call", 0.08), 0.005, 0.6)
    fourbet = _clip(rate("vs3bet_fourbet", 0.1) * avg_open, 0.002, 0.3)
    call_3bet = _clip((rate("vs3bet_call", 0.4) * avg_open + fourbet) / 1.2, 0.005, 0.6)
    post = copy.deepcopy(PROFILE_DEFAULTS)
    params: dict[str, Any] = {
        "open_range": open_range,
        "open_limp_frequency": 0.0,
        "limp_range": 0.0,
        "call_range": call_range,
        "threebet_range": _clip(rate("threebet", 0.04), 0.003, 0.5),
        "threebet_bluff_frequency": 0.0,
        "bb_defense": _clip(rate("bb_call", 0.3) / call_range, 0.2, 15.0),
        "call_3bet_range": call_3bet,
        "fourbet_range": fourbet,
        "open_size_bb": _clip(rate("open_size_bb", 2.5), 2.0, 6.0),
        "threebet_multiplier": _clip(rate("threebet_ratio", 3.2), 2.2, 5.0),
        "open_limp": {b: _clip(t["open_limp"][b] or 0.0, 0.0, 0.8) for b in BUCKETS},
        "bet_frequency": {s: _clip(_get(t, "bet", s) or post["bet_frequency"][s], 0.01, 0.95) for s in STREETS},
        "fold_frequency": {s: _clip(_get(t, "fold", s) or post["fold_frequency"][s], 0.01, 0.95) for s in STREETS},
        "raise_frequency": {s: _clip(_get(t, "raise", s) or post["raise_frequency"][s], 0.0, 0.6) for s in STREETS},
        "bet_size": {s: _clip(_get(t, "bet_size", s) or post["bet_size"][s], 0.2, 2.0) for s in STREETS},
        "bluff_share": post["bluff_share"],
    }
    return params


def _opportunities(p: PlayerProfile, key: str, sub: str | None) -> int:
    dens = {
        "rfi": p.rfi_opportunities, "open_limp": p.rfi_opportunities, "cold_call": p.cold_call_opportunities,
        "bb_call": p.bb_vs_open, "threebet": p.threebet_opportunities, "vs3bet_call": p.vs_3bet,
        "vs3bet_fourbet": p.vs_3bet, "bet": p.checked_to, "fold": p.facing_bet, "raise": p.facing_bet,
        "vpip": p.hands, "pfr": p.hands,
    }
    value = dens[key]
    return value[sub] if sub is not None else value


def adjust(params: dict[str, Any], target: dict[str, Any], sim: PlayerProfile) -> dict[str, Any]:
    """One calibration step: move each parameter so the simulated rate approaches the target."""
    new = copy.deepcopy(params)
    got = sim.rates()

    def ready(key: str, sub: str | None = None) -> tuple[float, float] | None:
        want, have = _get(target, key, sub), _get(got, key, sub)
        if want is None or have is None or _opportunities(sim, key, sub) < MIN_OPPORTUNITIES:
            return None
        return want, have

    def scale(value: float, key: str, sub: str | None, lo: float, hi: float) -> float:
        pair = ready(key, sub)
        if pair is None:
            return value
        want, have = pair
        ratio = (want + 0.005) / (have + 0.005)
        return _clip(value * ratio**GAIN, lo, hi)

    def shift(value: float, key: str, sub: str | None, lo: float, hi: float) -> float:
        pair = ready(key, sub)
        if pair is None:
            return value
        want, have = pair
        return _clip(value + GAIN * (want - have), lo, hi)

    for b in BUCKETS:
        new["open_range"][b] = scale(new["open_range"][b], "rfi", b, 0.005, 0.95)
        new["open_limp"][b] = shift(new["open_limp"][b], "open_limp", b, 0.0, 0.8)
    new["call_range"] = scale(new["call_range"], "cold_call", None, 0.005, 0.6)
    new["bb_defense"] = scale(new["bb_defense"], "bb_call", None, 0.2, 15.0)
    new["threebet_range"] = scale(new["threebet_range"], "threebet", None, 0.003, 0.5)
    new["call_3bet_range"] = scale(new["call_3bet_range"], "vs3bet_call", None, 0.005, 0.6)
    new["fourbet_range"] = scale(new["fourbet_range"], "vs3bet_fourbet", None, 0.002, 0.3)
    for s in STREETS:
        new["bet_frequency"][s] = shift(new["bet_frequency"][s], "bet", s, 0.0, 0.98)
        new["fold_frequency"][s] = shift(new["fold_frequency"][s], "fold", s, 0.0, 0.98)
        new["raise_frequency"][s] = shift(new["raise_frequency"][s], "raise", s, 0.0, 0.6)
    return new


def fit_error(target: dict[str, Any], sim: PlayerProfile) -> float:
    """Mean absolute difference over ``FIT_STATS`` (in rate units, 0.01 = 1 point)."""
    got = sim.rates()
    diffs = [
        abs(_get(target, key, sub) - _get(got, key, sub))
        for _, key, sub in FIT_STATS
        if _get(target, key, sub) is not None and _get(got, key, sub) is not None
    ]
    return sum(diffs) / len(diffs) if diffs else 0.0


@dataclass
class FitResult:
    players: list[str]
    params: dict[str, dict[str, Any]]
    targets: dict[str, dict[str, Any]]
    achieved: dict[str, PlayerProfile]  # final evaluation run
    errors: dict[str, float]  # final mean absolute error per player
    history: list[float] = field(default_factory=list)  # baseline, every proposal, independent check
    hero: bool = False
    hands_per_run: int = 0


def lineup(players: Sequence[str], params: dict[str, dict[str, Any]], hero: bool) -> list[dict[str, Any]]:
    entries = [{"type": "Experimental", "id": "Hero"}] if hero else []
    entries += [{"type": "Profile", "id": name, "params": params[name]} for name in players]
    return entries


def fit_table(
    profiles: ProfileSet,
    players: Sequence[str],
    *,
    hero: bool = False,
    hands: int = 4000,
    iterations: int = 5,
    seed: int = 7,
    workers: int = 0,
    stack_bb: float = 100,
    progress: Callable[[str], None] | None = None,
) -> FitResult:
    """Calibrate one ``Profile`` agent per player, seated together (plus Hero if asked)."""
    players = list(players)
    if not players:
        raise ValueError("no players to fit")
    seats = len(players) + hero
    if not 2 <= seats <= 9:
        raise ValueError(f"a table needs 2-9 seats; got {seats}")
    missing = [p for p in players if p not in profiles.players]
    if missing:
        raise ValueError(f"no profile for {missing}")

    population = profiles.population()
    goal = {name: targets(profiles.players[name], population) for name in players}
    params = {name: initial_params(goal[name]) for name in players}
    history: list[float] = []

    def run(run_seed: int, run_hands: int, settings: dict[str, dict[str, Any]]) -> ProfileSet:
        config = SimulationConfig(
            name="fit",
            hands=run_hands,
            seed=run_seed,
            players=seats,
            small_blind=50,
            big_blind=100,
            starting_stack_bb=stack_bb,
            rake={"percentage": 0.0, "cap": None},
            chunk_size=max(200, run_hands // 8),
            workers=workers,
            collect_profiles=True,
            lineup=lineup(players, settings, hero),
        )
        return run_batch(config, progress=False).profiles

    def measure(settings: dict[str, dict[str, Any]]) -> tuple[ProfileSet, float]:
        observed = run(seed, hands, settings)
        error = sum(fit_error(goal[n], observed.players[n]) for n in players) / len(players)
        history.append(error)  # Keep rejected scores visible, too.
        return observed, error

    if iterations > 0:
        sim, best = measure(params)
        if progress:
            progress(f"  baseline: mean error {100 * best:.1f} points")
    # Changing who reaches the flop changes the postflop sample. If a joint step
    # regresses, try the two groups separately from the same incumbent.
    postflop = {"bet_frequency", "raise_frequency", "fold_frequency"}
    phase = 0
    for step in range(iterations):
        candidate = {n: adjust(params[n], goal[n], sim.players[n]) for n in players}
        if phase:
            for n in players:
                for key in candidate[n]:
                    if (key in postflop) != (phase == 2):
                        candidate[n][key] = params[n][key]
        observed, error = measure(candidate)
        accepted = error < best
        if progress:
            group = ("joint", "preflop", "postflop")[phase]
            progress(f"  run {step + 1}/{iterations} ({group}): mean error {100 * error:.1f} points"
                     + (" (kept)" if accepted else " (rejected)"))
        if accepted:
            params, sim, best = candidate, observed, error
            phase = 0
        elif phase == 2:
            break  # All three proposals would now repeat identically.
        else:
            phase += 1

    final = run(seed + 1_000_003, hands * 2, params)  # fresh cards, twice the hands
    errors = {n: fit_error(goal[n], final.players[n]) for n in players}
    history.append(sum(errors.values()) / len(errors))
    if progress:
        progress(f"  check run: mean error {100 * history[-1]:.1f} points")
    return FitResult(
        players=players,
        params=params,
        targets=goal,
        achieved={n: final.players[n] for n in players},
        errors=errors,
        history=history,
        hero=hero,
        hands_per_run=hands,
    )


def _round(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 4)
    if isinstance(value, dict):
        return {k: _round(v) for k, v in value.items()}
    return value


def table_config(fit: FitResult, name: str = "fitted_table", hands: int = 10_000, seed: int = 42) -> dict[str, Any]:
    """A ``SimulationConfig`` dict (for YAML) that seats the fitted players."""
    return {
        "name": name,
        "hands": hands,
        "seed": seed,
        "small_blind": 50,
        "big_blind": 100,
        "starting_stack_bb": 100,
        "mode": "independent",
        "rake": {"percentage": 0.0, "cap": None, "no_flop_no_drop": True},
        "seat_assignment": "rotate",
        "chunk_size": 1000,
        "workers": 0,
        "lineup": lineup(fit.players, {n: _round(p) for n, p in fit.params.items()}, fit.hero),
    }
