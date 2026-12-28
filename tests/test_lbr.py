import copy
import random
from types import SimpleNamespace

import numpy as np
import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.simulation.controller import PublicStatsTracker

FAST = {"deep_flop": None, "postflop_iterations": 30, "flop_samples": 10}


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


@pytest.mark.parametrize("sizes", [(), (0.5, 1.25, 2.0)])
def test_lbr_shadow_reproduces_the_targets_ranges(sizes):
    """The shadow's range for the target equals the target's own, whatever sizes LBR bets."""
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": FAST})
    lbr = create_agent("LBR", "LBR", 6, {"target": "gto", "target_params": FAST, "extra_sizes": sizes})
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


def test_odd_bets_are_solved_with_their_real_size():
    """Against bets of twice the pot the target puts that very size into the tree it reads the bettor's range from."""
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": dict(FAST, exact_sizes=True)})
    lbr = create_agent("LBR", "LBR", 6, {"target": "gto", "target_params": FAST, "extra_sizes": (2.0,)})
    seen, apply = [], hero.strategy._apply

    def record(spot, node, idx, actor):
        if actor != hero.strategy.post_player[hero.strategy.me]:
            seen.append((spot.tree.nodes[node].amounts[idx], spot.tree.nodes[node].actions[idx]))
        apply(spot, node, idx, actor)

    hero.strategy._apply = record
    play(hero, lbr, 6)
    assert hero.strategy.stats["exact_sizes"] > 0 and hero.strategy.stats["fallback_hands"] == 0, hero.strategy.last_error
    assert hero.strategy.stats["translated"] == 0
    assert seen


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
    """With solved bet sizes only: after others the target may rule our hand out, and then there is nothing to value."""
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": FAST})
    lbr = create_agent("LBR", "LBR", 6, {"target": "gto", "target_params": FAST, "deep": True, "deep_iterations": 8,
                                         "extra_sizes": ()})
    seen = []
    original = lbr._deep_values

    def record(spot, node, me, combo):
        values = original(spot, node, me, combo)
        seen.append((len(spot.board), values))
        return values

    lbr._deep_values = record
    play(hero, lbr, 8)
    assert lbr.stats["broken_hands"] == 0, lbr.last_error
    assert {4, 5} & {n for n, v in seen if v}
    assert all(np.isfinite(list(v.values())).all() for _, v in seen)


def test_shadow_models_lbr_as_the_targets_opponent():
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "exploit", "strategy_params": FAST})
    lbr = create_agent("LBR", "LBR", 6, {"target": "exploit", "target_params": FAST})
    play(hero, lbr, 1)
    assert lbr.shadow.me == hero.strategy.me
    assert lbr.shadow.villain == hero.strategy.villain


@pytest.mark.parametrize("target", ["exploit", "blueprint?search=true"])
def test_lbr_attacks_the_pots_a_full_table_bot_solves(target):
    """Three-handed: in heads-up pots the shadow holds the same ranges as the player it attacks."""
    fast = dict(FAST, turn_lookahead=False)
    params = {**fast, "multiway": 0} if target == "exploit" else {"solver": fast}
    heroes = [create_agent("Experimental", f"Hero{k}", 5 + k, {"strategy": target, "strategy_params": params}) for k in (0, 1)]
    lbr = create_agent("LBR", "LBR", 7, {"target": target, "target_params": params, "extra_sizes": ()})
    config = SimulationConfig(players=3, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    diffs, act, tracker = [], lbr.act, PublicStatsTracker()

    def checked(obs):
        action = act(obs)
        if lbr.shadow._hand_id == obs.hand_id and lbr._target_seat(obs) != obs.seat:
            whole = heroes[lbr._target_seat(obs) - 1].strategy
            s = (whole._table if target == "exploit" else whole).search
            if s._hand_id == obs.hand_id:
                mirror = copy.deepcopy(s)
                mirror._process(obs)
                mirror._enter_street(obs.street, obs.board)
                t = mirror.post_player[mirror.me]
                x, y = mirror.ranges[t], lbr.shadow.ranges[t]
                diffs.append(float(np.abs(x / x.sum() - y / y.sum()).sum()))
        return action

    lbr.act = checked
    agents = {0: lbr, 1: heroes[0], 2: heroes[1]}
    for hand in range(24):
        result = play_hand(agents=agents, seats=[0, 1, 2], button_seat=hand % 3, stacks=dict.fromkeys(range(3), 5000),
                           game=game, rake_function=rake, deck_rng=random.Random(f"table-{hand}"), hand_id=hand,
                           player_stats=tracker.snapshot, strict=True)
        record = result.public_record()
        tracker.update(result)
        for agent in agents.values():
            agent.observe_hand(record)
    assert lbr.stats["broken_hands"] == 0, lbr.last_error
    assert any(k.startswith("decisions:") for k in lbr.stats)
    assert diffs and max(diffs) < 1e-9
    assert lbr.stats["hands:all"] > 0


def test_lbr_at_a_full_table_needs_a_target_that_solves():
    lbr = create_agent("LBR", "LBR", 1, {"target": "gto"})
    with pytest.raises(TypeError, match="three to six players"):
        lbr._attackable(SimpleNamespace(num_players=6))


def test_attack_table_counts_what_the_attacker_wins(capsys, tmp_path):
    """The shortcut for pots the attacker has left must not change the attacker's own result."""
    from pokerlab.agents.sparring import attack_lineup
    from pokerlab.cli import main
    from pokerlab.simulation.batch import run_batch

    def won(lineup):
        config = SimulationConfig(name="t", hands=60, seed=4, players=3, starting_stack_bb=100, duplicate=True,
                                  rake={"percentage": 0.0, "cap": None}, chunk_size=1, workers=1, lineup=lineup)  # new players every deal
        return run_batch(config, progress=False).stats.agents["Attacker"].by_position

    from pokerlab.strategies.blueprint import DEFAULT

    quick = attack_lineup("blueprint", "trained", str(DEFAULT), players=3)
    full = [quick[0]] + [dict(x, type="Experimental", params={"strategy": "blueprint"}) for x in quick[1:]]
    a, b = won(quick), won(full)
    assert {k: (v.hands, v.net) for k, v in a.items()} == {k: (v.hands, v.net) for k, v in b.items()}
    assert any(v.net for v in a.values())

    out = tmp_path / "attack.json"
    assert main(["attack", "--target", "blueprint", "--attacker", str(DEFAULT), "--attacks", "trained,control",
                 "--players", "3", "--deals", "20", "--chunk-size", "20", "--workers", "1", "--out", str(out)]) == 0
    assert "trained" in capsys.readouterr().out and out.exists()
    with pytest.raises(ValueError, match="trained attacker"):
        attack_lineup("exploit", "trained")
