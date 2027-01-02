"""Runs a contiguous block ("chunk") of hands at one table.

Each chunk is self-contained and seeded only from ``(seed, chunk index)``
and the global hand number, so a run gives identical results whether its
chunks execute on one worker or many.

* Cards for global hand ``h`` come from ``Random(f"{seed}-deck-{h}")``, so two
  configs with the same seed see the same cards hand for hand (matched
  comparisons, e.g. with and without rake).
* The button sits on seat ``h % players`` (advancing to the next occupied seat
  in continuous mode if that seat is sitting out).
* Agents are rebuilt at the start of every chunk with chunk-specific seeds.
* Duplicate mode replays each chunk's deals once per seat rotation, so every
  agent holds every seat's cards; luck largely cancels between rotations.
* In continuous mode, stacks, rebuys and public opponent stats also start
  fresh at every chunk, so a session lasts at most ``chunk_size`` hands.
"""

from __future__ import annotations

import json
import random
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

from pokerlab.agents import create_agent
from pokerlab.analysis.choices import choice_luck
from pokerlab.analysis.luck import luck_adjustments
from pokerlab.analysis.statistics import StatsCollector, action_flags
from pokerlab.engine.cards import cards_str
from pokerlab.engine.game import ChipConservationError, HandResult, StalledHandError, play_hand
from pokerlab.engine.observations import PlayerPublicStats
from pokerlab.engine.rake import make_rake_function
from pokerlab.history.profiles import ProfileSet
from pokerlab.history.records import HandRecord
from pokerlab.simulation.configurations import SimulationConfig


@dataclass
class ChunkResult:
    chunk_index: int
    hands: int
    stats: StatsCollector
    elapsed: float = 0.0
    seat_agents: dict[int, str] = field(default_factory=dict)
    profiles: ProfileSet | None = None
    diagnostics: dict[str, dict[str, float]] = field(default_factory=dict)  # agent id -> counters


class PublicStatsTracker:
    """Opponent tendencies built from public actions only."""

    def __init__(self) -> None:
        self.counts: dict[int, dict[str, int]] = {}
        self.snapshot: MappingProxyType = MappingProxyType({})

    def update(self, result: HandResult) -> None:
        flags = action_flags(result.actions, result.seats)
        flop = set(result.flop_seats)
        showdown = set(result.showdown_seats)
        for seat in result.seats:
            c = self.counts.setdefault(seat, dict.fromkeys(PlayerPublicStats.__dataclass_fields__, 0))
            f = flags[seat]
            c["hands"] += 1
            c["vpip_hands"] += f.vpip
            c["pfr_hands"] += f.pfr
            c["postflop_aggressive"] += f.postflop_aggressive
            c["postflop_calls"] += f.postflop_calls
            c["postflop_folds"] += f.postflop_folds
            c["postflop_checks"] += f.postflop_checks
            c["saw_flop"] += seat in flop
            c["showdowns"] += seat in showdown
        self.snapshot = MappingProxyType({s: PlayerPublicStats(**c) for s, c in self.counts.items()})


def seat_lineup(config: SimulationConfig, chunk_index: int, rotation: int | None = None) -> list[dict]:
    """Agent spec for each seat in this chunk (or in one duplicate rotation of it)."""
    specs = config.agent_specs()
    n = len(specs)
    if rotation is not None:
        return [specs[(seat - rotation) % n] for seat in range(n)]
    if config.seat_assignment == "rotate":
        shift = chunk_index % n
        return [specs[(seat - shift) % n] for seat in range(n)]
    if config.seat_assignment == "shuffle":
        order = list(range(n))
        random.Random(f"{config.seed}-seats-{chunk_index}").shuffle(order)
        return [specs[i] for i in order]
    return specs


def _hand_log_entry(result: HandResult, names: dict[int, str]) -> dict:
    return {
        "hand": result.hand_id,
        "button": result.button_seat,
        "players": {str(s): names[s] for s in result.seats},
        "positions": {str(s): p for s, p in result.positions.items()},
        "stacks": {str(s): v for s, v in result.starting_stacks.items()},
        "hole_cards": {str(s): cards_str(c) for s, c in result.hole_cards.items()},
        "board": cards_str(result.board),
        "actions": [[a.seat, int(a.street), a.type.value, a.amount] for a in result.actions],
        "net": {str(s): v for s, v in result.net.items()},
        "rake": result.rake,
        "shown": {str(s): cards_str(c) for s, c in result.shown_cards.items()},
    }


def run_chunk(config: SimulationConfig, chunk_index: int, hand_start: int, hand_count: int,
              log_dir: str | None = None, tick: Callable[[int], None] | None = None) -> ChunkResult:
    """Play one chunk; in duplicate mode, play its deals once per seat rotation. Before every hand ``tick`` hears
    how many of the chunk's hands are done."""
    started = time.perf_counter()
    bb = config.big_blind
    stats = StatsCollector(big_blind=bb)
    profiles = ProfileSet() if config.collect_profiles else None
    diagnostics: dict[str, dict[str, float]] = {}
    if not config.duplicate:
        names = _play_lineup(config, chunk_index, hand_start, hand_count, seat_lineup(config, chunk_index),
                             stats, profiles, log_dir, f"{chunk_index:05d}", None, diagnostics, tick)
    else:
        # Every agent plays every seat of every deal; a deal's per-agent result,
        # averaged over its rotations, is the unit for the standard error.
        n = config.players
        deal_nets: dict[int, dict[str, list[tuple[float, float]]]] = {}
        names = {}
        for rotation in range(n):
            played = _play_lineup(config, chunk_index, hand_start, hand_count,
                                  seat_lineup(config, chunk_index, rotation), stats, profiles, log_dir,
                                  f"{chunk_index:05d}_r{rotation}", deal_nets, diagnostics, tick)
            names = names or played
        for nets in deal_nets.values():
            for agent_id, results in nets.items():
                if len(results) == n:  # skip deals where a hand stalled in some rotation
                    stats.record_duplicate_deal(agent_id, sum(r[0] for r in results) / n / bb)
                    if config.luck_adjust:
                        stats.record_adjusted_deal(agent_id, sum(r[1] for r in results) / n / bb)
    return ChunkResult(
        chunk_index=chunk_index,
        hands=stats.table.hands,
        stats=stats,
        elapsed=time.perf_counter() - started,
        seat_agents=names,
        profiles=profiles,
        diagnostics=diagnostics,
    )


def _play_lineup(config: SimulationConfig, chunk_index: int, hand_start: int, hand_count: int,
                 lineup: list[dict], stats: StatsCollector, profiles: ProfileSet | None,
                 log_dir: str | None, tag: str, deal_nets: dict | None,
                 diagnostics: dict[str, dict[str, float]] | None = None,
                 tick: Callable[[int], None] | None = None) -> dict[int, str]:
    """Play hands ``hand_start..`` with one seating; returns seat -> agent id."""
    game = config.game_info()
    rake_function = make_rake_function(config.rake_config())
    n = config.players
    bb = config.big_blind
    starting_stack = config.starting_stack

    agents = {}
    seat_agents: dict[int, tuple[str, str]] = {}
    for seat, spec in enumerate(lineup):
        agent = create_agent(spec["type"], spec["id"], f"{config.seed}-{chunk_index}-{spec['id']}", spec["params"])
        agents[seat] = agent
        seat_agents[seat] = (agent.agent_id, agent.archetype)

    for agent_id, archetype in seat_agents.values():
        stats.ensure(agent_id, archetype)
    tracker = PublicStatsTracker()
    history: deque = deque(maxlen=config.history_window)

    continuous = config.mode == "continuous"
    stacks = dict.fromkeys(range(n), starting_stack)
    table_chips = starting_stack * n  # chips on the table, for the session conservation check
    rebuy_below = int(config.rebuy_below_bb * bb)
    rebuy_to = int(config.rebuy_to_bb * bb)

    log_file = None
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_file = open(Path(log_dir) / f"hands_chunk_{tag}.jsonl", "w", encoding="utf-8")
    names = {seat: aid for seat, (aid, _) in seat_agents.items()}

    try:
        for hand_id in range(hand_start, hand_start + hand_count):
            if tick:
                tick(stats.table.hands)
            if continuous:
                if config.rebuy_enabled:
                    for seat in range(n):
                        if stacks[seat] < rebuy_below:
                            added = rebuy_to - stacks[seat]
                            stacks[seat] += added
                            table_chips += added
                            stats.record_rebuy(*seat_agents[seat], added)
                active = [s for s in range(n) if stacks[s] > 0]
                if len(active) < 2:  # session over: everyone restarts
                    stacks = dict.fromkeys(range(n), starting_stack)
                    table_chips = starting_stack * n
                    stats.table.session_resets += 1
                    active = list(range(n))
            else:
                stacks = config.deal_stacks(hand_id)
                active = list(range(n))

            button = hand_id % n
            while button not in active:
                button = (button + 1) % n

            for agent in agents.values():
                agent.new_hand(hand_id)
            odds = [] if config.luck_adjust == "choices" else None
            try:
                result = play_hand(
                    agents=agents,
                    seats=active,
                    button_seat=button,
                    stacks=stacks,
                    game=game,
                    rake_function=rake_function,
                    deck_rng=random.Random(f"{config.seed}-deck-{hand_id}"),
                    hand_id=hand_id,
                    previous_hands=tuple(history),
                    player_stats=tracker.snapshot,
                    max_actions=config.max_actions_per_hand,
                    strict=config.strict,
                    odds=odds,
                )
            except StalledHandError as exc:
                if config.strict:
                    raise
                stats.table.stalled_hands += 1
                if len(stats.table.error_samples) < 10:
                    stats.table.error_samples.append(str(exc))
                continue
            except ChipConservationError:
                raise  # accounting bug: never continue silently
            except Exception as exc:  # unexpected engine failure: record, skip the hand
                if config.strict:
                    raise
                stats.table.engine_errors += 1
                if len(stats.table.error_samples) < 10:
                    stats.table.error_samples.append(f"hand {hand_id}: {type(exc).__name__}: {exc}")
                continue

            stats.record(result, seat_agents)
            adjusted = dict(result.net)
            if config.luck_adjust:
                own = {seat: agents[seat].take_correction() for seat in result.seats}
                if odds is not None:
                    luck, own = choice_luck(result, odds, config.small_blind, config.big_blind), dict.fromkeys(own, 0.0)
                else:
                    luck = luck_adjustments(result, config.small_blind, config.big_blind)
                for seat in result.seats:
                    adjusted[seat] = result.net[seat] - luck[seat] - own[seat]
                    if deal_nets is None:
                        stats.record_adjusted(names[seat], adjusted[seat] / bb)
            if deal_nets is not None:
                per_deal = deal_nets.setdefault(hand_id, {})
                for seat in result.seats:
                    per_deal.setdefault(names[seat], []).append((result.net[seat], adjusted[seat]))
            if profiles is not None:
                profiles.add(HandRecord.from_result(result, names, bb))
            tracker.update(result)
            record = result.public_record()
            history.append(record)
            for agent in agents.values():
                agent.observe_hand(record)

            if continuous:
                stacks.update(result.final_stacks)
                table_chips -= result.rake
                if sum(stacks.values()) != table_chips:
                    raise ChipConservationError(
                        f"session chips {sum(stacks.values())} != expected {table_chips} after hand {hand_id}"
                    )
            if log_file:
                log_file.write(json.dumps(_hand_log_entry(result, names)) + "\n")
    finally:
        if log_file:
            log_file.close()
    if diagnostics is not None:
        for agent in agents.values():
            totals = diagnostics.setdefault(agent.agent_id, {})
            for key, value in agent.diagnostics().items():
                totals[key] = totals.get(key, 0.0) + value
    return names
