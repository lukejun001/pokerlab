import copy
import random

import numpy as np
import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.configurations import SimulationConfig

FAST = {"postflop_iterations": 30, "flop_samples": 10}


def play(hero, villain, deals, seed="lbr", on_villain_act=None):
    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    if on_villain_act:
        original = villain.act

        def act(obs):
            action = original(obs)
            on_villain_act(obs)
            return action

        villain.act = act
    net = 0
    for deal in range(deals):
        for swap in (0, 1):
            agents = {0: hero, 1: villain} if swap == 0 else {0: villain, 1: hero}
            result = play_hand(agents=agents, seats=[0, 1], button_seat=deal % 2, stacks={0: 10000, 1: 10000},
                               game=game, rake_function=rake, deck_rng=random.Random(f"{seed}-{deal}"),
                               hand_id=2 * deal + swap, strict=True)
            net += result.net[1 - swap]
            record = result.public_record()
            hero.observe_hand(record)
            villain.observe_hand(record)
    return net


def test_lbr_needs_a_solver_target():
    with pytest.raises(TypeError):
        create_agent("LBR", "LBR", 1, {"target": "equity"})


def test_lbr_shadow_reproduces_the_targets_ranges():
    """With only solved bet sizes, the shadow's range for the target equals the target's own."""
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": FAST})
    lbr = create_agent("LBR", "LBR", 6, {"target": "gto", "target_params": FAST, "extra_sizes": ()})
    diffs = []

    def check(obs):
        s = hero.strategy
        if obs.street > 0 and s._hand_id == obs.hand_id and lbr.shadow.ranges is not None:
            mirror = copy.deepcopy(s)
            mirror._process(obs)
            mirror._enter_street(obs.street, obs.board)
            t = mirror.post_player[mirror.me]
            x, y = mirror.ranges[t], lbr.shadow.ranges[t]
            diffs.append(float(np.abs(x / x.sum() - y / y.sum()).sum()))

    play(hero, lbr, 4, on_villain_act=check)
    assert diffs, "no postflop decisions were checked"
    assert max(diffs) < 1e-9
    assert lbr.stats["broken_hands"] == 0, lbr.last_error


def test_lbr_plays_against_exploit_and_with_preflop_calls():
    for target, preflop in (("exploit", "target"), ("gto", "call")):
        hero = create_agent("Experimental", "Hero", 5, {"strategy": target, "strategy_params": FAST})
        lbr = create_agent("LBR", "LBR", 6, {"target": target, "target_params": FAST, "preflop": preflop})
        play(hero, lbr, 3)
        assert lbr.stats["broken_hands"] == 0, lbr.last_error
        assert hero.strategy.stats["fallback_hands"] == 0, hero.strategy.last_error
        assert any(k.startswith("decisions:") for k in lbr.stats)
        assert lbr.stats["hands:all"] == 6


def test_deep_lbr_values_its_actions_with_a_full_best_response():
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": FAST})
    lbr = create_agent("LBR", "LBR", 6, {"target": "gto", "target_params": FAST, "deep": True, "deep_iterations": 8})
    seen = []
    original = lbr._deep_values

    def record(spot, node, me, combo):
        values = original(spot, node, me, combo)
        seen.append((len(spot.board), values))
        return values

    lbr._deep_values = record
    play(hero, lbr, 4)
    assert lbr.stats["broken_hands"] == 0, lbr.last_error
    assert {4, 5} & {n for n, v in seen if v}
    assert all(np.isfinite(list(v.values())).all() for _, v in seen)


def test_shadow_models_lbr_as_the_targets_opponent():
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "exploit", "strategy_params": FAST})
    lbr = create_agent("LBR", "LBR", 6, {"target": "exploit", "target_params": FAST})
    play(hero, lbr, 1)
    assert lbr.shadow.me == hero.strategy.me
    assert lbr.shadow.villain == hero.strategy.villain
