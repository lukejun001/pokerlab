import random

import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.history.records import HandRecord
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.strategies.gto import pseudo_harmonic


def heads_up(hero_strategy: str, villain: str, deals: int, seed: int = 3, **params):
    """Duplicate heads-up hands in-process, so the strategy's counters can be inspected."""
    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": villain}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    hero = create_agent("Experimental", "Hero", seed, {"strategy": hero_strategy, "strategy_params": params})
    other = create_agent(villain, villain, seed + 1)
    net = 0
    for deal in range(deals):
        for swap in (0, 1):
            agents = {0: hero, 1: other} if swap == 0 else {0: other, 1: hero}
            result = play_hand(agents=agents, seats=[0, 1], button_seat=deal % 2, stacks={0: 5000, 1: 5000},
                               game=game, rake_function=rake, deck_rng=random.Random(f"{seed}-{deal}"),
                               hand_id=2 * deal + swap, strict=True)
            net += result.net[swap]
            record = result.public_record()
            hero.observe_hand(record)
            other.observe_hand(record)
    return hero.strategy, net


def test_pseudo_harmonic_mapping():
    assert pseudo_harmonic(0.5, 0.5, 1.0) == pytest.approx(1.0)
    assert pseudo_harmonic(1.0, 0.5, 1.0) == pytest.approx(0.0)
    assert 0 < pseudo_harmonic(0.75, 0.5, 1.0) < 1


def test_gto_strategy_plays_whole_hands_without_fallbacks():
    strategy, _ = heads_up("gto", "CallingStation", 6, postflop_iterations=40, flop_samples=12)
    assert strategy.stats["decisions"] > 10
    assert strategy.stats["solves"] > 0
    assert strategy.stats["fallback_hands"] == 0, strategy.last_error


def test_exploit_strategy_locks_the_opponent_once_it_has_data():
    strategy, _ = heads_up("exploit", "CallingStation", 8, postflop_iterations=30, flop_samples=10)
    assert strategy.stats["fallback_hands"] == 0, strategy.last_error
    assert strategy.stats["locked_solves"] > 0
    profile = strategy.model.players[f"seat{strategy.villain}"]
    assert profile.hands == 16


def test_public_records_become_hand_records():
    strategy, _ = heads_up("gto", "Nit", 1, postflop_iterations=20, flop_samples=8)
    config = SimulationConfig(players=2, lineup=[{"type": "Nit"}, {"type": "TAG"}])
    agents = {0: create_agent("Nit", "a", 1), 1: create_agent("TAG", "b", 2)}
    result = play_hand(agents=agents, seats=[0, 1], button_seat=0, stacks={0: 5000, 1: 5000},
                       game=config.game_info(), rake_function=make_rake_function(config.rake_config()),
                       deck_rng=random.Random(5))
    record = HandRecord.from_public(result.public_record(), 50)
    assert record.players == tuple(f"seat{s}" for s in result.seats)
    assert sum(record.net) == -result.rake


def test_gto_with_turn_lookahead_plays_whole_hands():
    strategy, _ = heads_up("gto", "CallingStation", 4, postflop_iterations=25, flop_samples=8,
                           turn_lookahead=True, river_cards=8)
    assert strategy.stats["fallback_hands"] == 0, strategy.last_error
    assert strategy.stats["solves"] > 0


def test_strategy_specs_carry_parameters():
    from pokerlab.strategies.base import load_strategy, parse_spec

    assert parse_spec("gto?turn_lookahead=true&river_cards=16&bets=[0.5,1.0]&x=abc") == (
        "gto", {"turn_lookahead": True, "river_cards": 16, "bets": [0.5, 1.0], "x": "abc"})
    strategy = load_strategy("gto?turn_lookahead=true&postflop_iterations=7", seed=1)
    assert strategy.turn_lookahead and strategy.postflop_iterations == 7


def test_spec_lists_keep_bracketed_commas():
    import pytest as _pytest

    from pokerlab.strategies.base import parse_spec, split_specs

    assert split_specs("gto, gto?bets=[0.33,0.75,1.5],strategy:gto") == [
        "gto", "gto?bets=[0.33,0.75,1.5]", "strategy:gto"]
    with _pytest.raises(ValueError):
        parse_spec("gto?bets=[0.33")
