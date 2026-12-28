import random

import numpy as np

import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.history.records import HandRecord
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.strategies.gto import pseudo_harmonic


def heads_up(hero_strategy: str, villain: str, deals: int, seed: int = 3, **params):
    """Duplicate heads-up hands in-process, so the strategy's counters can be inspected. Flops are quick unless asked."""
    params = {"deep_flop": None, **params}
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


def test_flops_can_be_played_out(monkeypatch):
    from pokerlab.solver import deepflop

    seen, build = [], deepflop.DeepFlopSolver.__init__
    monkeypatch.setattr(deepflop.DeepFlopSolver, "__init__",
                        lambda self, *a, **k: (build(self, *a, **k), seen.append(len(self.turns)))[0])
    strategy, _ = heads_up("gto", "CallingStation", 6, deep_flop=[4, 2, 6], turn_lookahead=False, postflop_iterations=20)
    assert len(seen) > 2 and set(seen) == {4}
    assert strategy.stats["fallback_hands"] == 0, strategy.last_error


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


def test_tilt_matches_target_frequencies():
    from pokerlab.strategies.exploit import tilt

    rng = np.random.default_rng(0)
    sigma = rng.dirichlet(np.ones(4), 50).T
    weights = rng.random(50)
    out = tilt(sigma, weights, [[0], [1], [2, 3]], [0.6, 0.3, 0.1])
    totals = out @ weights / weights.sum()
    assert np.allclose(out.sum(axis=0), 1)
    assert np.allclose([totals[0], totals[1], totals[2] + totals[3]], [0.6, 0.3, 0.1], atol=0.01)


def test_preflop_exploitation_opens_wider_against_a_folding_big_blind():
    from pokerlab.history.profiles import PlayerProfile
    from pokerlab.solver.preflop import CLASSES, class_combos, solve_preflop
    from pokerlab.strategies.exploit import ExploitStrategy

    strategy = ExploitStrategy(seed=1)
    base = solve_preflop(100, iterations=400)
    folder = PlayerProfile("x", hands=400, bb_vs_open=200, bb_calls=16, threebets=4)
    locks = strategy._preflop_locks(base, folder, side=1)
    exploit = solve_preflop(100, iterations=400, locks=locks)
    combos = np.array([len(class_combos()[c]) for c in CLASSES])
    opens = [i for i, a in enumerate(base.tree.nodes[0].actions) if a.startswith("raise")]

    def open_rate(solution):
        return float((solution.solver.average_strategy(0)[opens] @ combos).sum() / combos.sum())

    assert open_rate(exploit) > open_rate(base) + 0.1


def test_gto_solves_heads_up_pots_at_a_full_table():
    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    hero = create_agent("Experimental", "Hero", 3, {"strategy": "gto", "strategy_params": {"multiway_pots": True, "ring": True, "deep_flop": None, 
        "postflop_iterations": 15, "flop_samples": 8}})
    s = hero.strategy
    checked = []
    original = s._street_state

    def state(history, upto, obs):
        out = original(history, upto, obs)
        if upto == len(history):
            checked.append(abs(out["pot"] + sum(out["bets"]) - obs.pot))
            me = s.post_player[obs.seat]
            checked.append(abs(out["behind"][me] - obs.stack))
        return out

    s._street_state = state
    agents = {0: hero, **{k: create_agent("CallingStation" if k % 2 else "TAG", f"v{k}", k) for k in range(1, 6)}}
    for hand in range(60):
        play_hand(agents=agents, seats=list(range(6)), button_seat=hand % 6, stacks=dict.fromkeys(range(6), 5000),
                  game=game, rake_function=rake, deck_rng=random.Random(f"multi-{hand}"), hand_id=hand, strict=True)
    assert s.stats["fallback_hands"] == 0, s.last_error
    assert s.stats["multiway_solved_hands"] > 0
    assert checked and max(checked) < 1e-6  # the rebuilt pot and stacks match the table


def test_gto_plays_the_six_handed_solution_preflop():
    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    params = {"strategy": "gto", "strategy_params": {"multiway_pots": True, "ring": True, "deep_flop": None, "postflop_iterations": 10, "flop_samples": 6}}
    agents = {k: create_agent("Experimental", f"h{k}", k, params) for k in range(6)}
    for hand in range(30):
        play_hand(agents=agents, seats=list(range(6)), button_seat=hand % 6, stacks=dict.fromkeys(range(6), 5000),
                  game=game, rake_function=rake, deck_rng=random.Random(f"ring-{hand}"), hand_id=hand, strict=True)
    stats = [a.strategy.stats for a in agents.values()]
    assert all(s["fallback_hands"] == 0 for s in stats), [a.strategy.last_error for a in agents.values()]
    ring, other = sum(s["ring_decisions"] for s in stats), sum(s["multiway_fallback"] for s in stats)
    assert ring > 5 * other  # among players of the solution, hands stay in its tree
    assert sum(s["ring_ranges"] for s in stats) > 0


def test_exploit_learns_and_locks_at_a_full_table():
    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    hero = create_agent("Experimental", "Hero", 3, {"strategy": "exploit", "strategy_params": {"multiway_pots": True, "ring": True, "deep_flop": None, 
        "postflop_iterations": 10, "flop_samples": 6}})
    agents = {0: hero, **{k: create_agent("CallingStation", f"v{k}", k) for k in range(1, 6)}}
    for hand in range(60):
        result = play_hand(agents=agents, seats=list(range(6)), button_seat=hand % 6,
                           stacks=dict.fromkeys(range(6), 5000), game=game, rake_function=rake,
                           deck_rng=random.Random(f"ex-{hand}"), hand_id=hand, strict=True)
        hero.observe_hand(result.public_record())
    s = hero.strategy
    assert s.stats["fallback_hands"] == 0, s.last_error
    assert s.model.players["seat1"].hands == 60
    assert s.stats["multiway_solved_hands"] > 0 and s.stats["locked_solves"] > 0


@pytest.mark.parametrize("stack, solved", [(100, True), (10, True), (400, False)])
def test_exploit_plays_the_blueprint_at_six_handed_tables(stack, solved):
    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    hero = create_agent("Experimental", "Hero", 3, {"strategy": "exploit", "strategy_params": {
        "postflop_iterations": 10, "turn_lookahead": False, "flop_model": False, "deep_flop": None, "multiway": 0}})
    agents = {0: hero, **{k: create_agent("CallingStation", f"v{k}", k) for k in range(1, 6)}}
    for hand in range(40):
        result = play_hand(agents=agents, seats=list(range(6)), button_seat=hand % 6,
                           stacks=dict.fromkeys(range(6), stack * game.big_blind), game=game, rake_function=rake,
                           deck_rng=random.Random(f"bp-{hand}"), hand_id=hand, strict=True)
        hero.observe_hand(result.public_record())
    s = hero.strategy.stats
    assert s["fallback_hands"] == 0
    assert (s["blueprint preflop"] > 30) == solved and (s["locked_solves"] > 0) == solved
    assert (s["fallback: stack depth"] > 30) == (not solved)
    assert hero.strategy._table.search.model.players["seat1"].hands == 40


@pytest.mark.parametrize("spec, street", [("exploit", 1), ("exploit?multiway=0", 0), ("exploit?multiway=3", 3), ("blueprint?exploit=true", 0)])
def test_only_exploit_solves_pots_with_three_or_four_players_unasked(spec, street):
    strategy = create_agent("Experimental", "Hero", 3, {"strategy": spec}).strategy
    table = strategy._blueprint(6) if spec.startswith("exploit") else strategy
    assert table.multiway == street and (table.live is not None) == bool(street)
    assert not street or table.live.ahead


@pytest.mark.parametrize("stacks, solved", [
    ([100] * 6, 100), ([25] * 6, 20), ([45] * 6, 45), ([33] * 6, 45), ([65] * 6, 45), ([180] * 6, 200), ([9] * 6, 10), ([4] * 6, 10), ([400] * 6, None),
    ([9, 100, 100, 100, 100, 100], 10),  # we are short
    ([100, 9, 100, 100, 100, 100], 100),  # one short player among deep ones still to act
    ([100, 9, 9, 9, 9, 9], 10),  # we cover everyone
])
def test_blueprint_is_chosen_by_the_effective_stack(stacks, solved):
    strategy = create_agent("Experimental", "Hero", 3, {"strategy": "blueprint"}).strategy
    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, seen = config.game_info(), []
    original = strategy.decide
    strategy.decide = lambda obs: seen.append((strategy._near_solved_depth(obs), strategy.blueprint.spec["stack"])) or original(obs)
    hero = create_agent("Experimental", "Hero", 3, {"strategy": "blueprint"})
    hero.strategy = strategy
    agents = {0: hero, **{k: create_agent("CallingStation", f"v{k}", k) for k in range(1, 6)}}
    play_hand(agents=agents, seats=list(range(6)), button_seat=3, stacks={s: x * game.big_blind for s, x in enumerate(stacks)},
              game=game, rake_function=make_rake_function(config.rake_config()), deck_rng=random.Random("depth"), hand_id=1, strict=True)
    near, depth = seen[0]  # under the gun, first to act
    assert (depth if near else None) == solved
