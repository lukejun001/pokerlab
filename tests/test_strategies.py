import random

import numpy as np

import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.history.records import HandRecord
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.strategies.gto import _SIZE_CACHE, SIZES_KEPT, pseudo_harmonic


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
    strategy, _ = heads_up("gto", "CallingStation", 9, deep_flop=[4, 2, 6], turn_lookahead=False, postflop_iterations=20)
    assert len(seen) > 2 and set(seen) == {4}
    assert strategy.stats["fallback_hands"] == 0, strategy.last_error


def test_gto_with_turn_lookahead_plays_whole_hands():
    strategy, _ = heads_up("gto", "CallingStation", 4, postflop_iterations=25, flop_samples=8,
                           turn_lookahead=True, river_cards=8)
    assert strategy.stats["fallback_hands"] == 0, strategy.last_error
    assert strategy.stats["solves"] > 0


@pytest.mark.parametrize("spec, seats", [("gto", 2), ("exploit", 2), ("adaptive", 6)])
def test_thorough_turns_expect_the_whole_river_menu(spec, seats, monkeypatch):
    from pokerlab.simulation.batch import run_batch
    from pokerlab.solver.street import Sizing
    from pokerlab.strategies import gto

    asked, solve = {}, gto.solve_spot

    def quick(board, *args, iterations, **more):
        asked[len(board)] = iterations, more["river_sizing"]
        return solve(board, *args, iterations=3, **{**more, "river_cards": 2})

    monkeypatch.setattr(gto, "solve_spot", quick)
    for thorough in (True, False):
        asked.clear()
        lineup = [{"type": "Experimental", "id": "Hero", "params": {"strategy": f"{spec}?thorough={str(thorough).lower()}&deep_flop=null&flop_model=false{'&multiway=0' if seats > 2 else ''}"}},
                  *({"type": "CallingStation" if seats == 2 else "TAG", "id": f"V{i}"} for i in range(seats - 1))]
        result = run_batch(SimulationConfig(name="t", hands=12 if seats == 2 else 60, seed=5, players=seats, strict=True, lineup=lineup), progress=False)
        assert not result.diagnostics["Hero"].get("fallback_hands")
        assert asked[4] == ((300, Sizing()) if thorough else (100, None)) and asked[5] == ((1000 if thorough else 300), None)


def test_thorough_flops_see_every_turn_card(monkeypatch):
    from pokerlab.strategies import gto

    asked, solve = [], gto.solve_spot

    def quick(board, *args, iterations, deep, planned, **more):
        if len(board) == 3:
            asked.append((*deep, iterations, planned))
        return solve(board, *args, iterations=3, deep=deep and (2, 1), planned=planned, **more)

    monkeypatch.setattr(gto, "solve_spot", quick)
    long = {"thorough": True}
    for spec, want in ((long, (49, 2, 150, True)), ({**long, "turn_gate": False}, (16, 2, 60, False)), ({**long, "gate": 0.0}, (16, 2, 60, False)),
                       ({}, (16, 2, 60, False)), ({**long, "deep_flop": [49, 3, 200]}, (49, 3, 200, True))):
        asked.clear()
        heads_up("gto", "CallingStation", 4, **{"deep_flop": [16, 2, 60], "turn_lookahead": False, "postflop_iterations": 5, **spec})
        assert asked and set(asked) == {want}


def test_turns_are_solved_with_the_hands_that_should_not_be_there(monkeypatch):
    """With ``thorough`` the gate comes from the flop solution, after an unusual bet from the turn solution before it, and the river
    lets in what came through it."""
    from pokerlab.engine.actions import Action, ActionType
    from pokerlab.solver import gate
    from pokerlab.strategies import gto

    class Bettor:
        """Checks and calls up to the turn, then often bets a size of its own."""

        def __init__(self, seed):
            self.rng = random.Random(seed)

        def new_hand(self, hand_id):
            pass

        def observe_hand(self, record):
            pass

        def act(self, obs):
            kind = ActionType.RAISE if obs.can(ActionType.RAISE) else ActionType.BET
            if obs.street == 2 and obs.can(kind) and self.rng.random() < 0.6:
                to = obs.current_bet + int((obs.pot + obs.to_call) * 0.5)
                return Action(kind, max(obs.min_raise_to, min(obs.max_raise_to, to)))
            return Action.check() if obs.can(ActionType.CHECK) else Action.call()

    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "Nit"}])
    game, rake, solve, made, rivers = config.game_info(), make_rake_function(config.rake_config()), gto.solve_spot, [], []

    def quick(board, *args, iterations, deep, **more):
        return solve(board, *args, iterations=2, deep=deep and (49, 1), **{**more, "river_cards": 48, "river_sizing": None})

    def turns(spot, node, player, extra, card=None, even=True):
        made.append((card is None, gate.turn_gate(spot, node, player, extra, card, even), extra))
        return made[-1][1]

    def later(spot, node, player, extra, card=None):
        rivers.append((spot.extra, extra))
        return gate.river_gate(spot, node, player, extra, card)

    monkeypatch.setattr(gto, "solve_spot", quick)
    monkeypatch.setattr(gto, "turn_gate", turns)
    monkeypatch.setattr(gto, "river_gate", later)
    for use in (True, False):
        made.clear(), rivers.clear()
        hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": {"thorough": True, "turn_gate": use, "preflop_iterations": 200}})
        for hand in range(6 if use else 2):
            play_hand(agents={0: hero, 1: Bettor(hand)}, seats=[0, 1], button_seat=hand % 2, stacks={0: 5000, 1: 5000},
                      game=game, rake_function=rake, deck_rng=random.Random(f"turn-gate-{hand}"), hand_id=hand, strict=True)
        assert hero.strategy.stats["fallback_hands"] == 0, hero.strategy.last_error
        assert all((came is not None) == use for came, _ in rivers) and rivers
        if use:
            assert all(g is not None for _, g, _ in made) and {again for again, _, _ in made} == {True, False}
            assert all((extra >= came).all() for came, extra in rivers)
        else:
            assert not made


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


def reading(folds, raises, bets, n=400, players=2):
    """Our river play against somebody seen to fold, raise and bet this often: (solution, solution without reading)."""
    from pokerlab.engine.cards import parse_cards
    from pokerlab.history.profiles import PlayerProfile
    from pokerlab.solver.ranges import card_mask
    from pokerlab.strategies.exploit import ExploitStrategy

    board = tuple(parse_cards("Kd8h4c2s9s"))
    profile = PlayerProfile("v")
    profile.facing_bet["river"] = profile.checked_to["river"] = n
    profile.folds["river"], profile.raises["river"], profile.bets["river"] = (round(n * x) for x in (folds, raises, bets))
    strategy = ExploitStrategy(0, blueprint=False)
    strategy.villain, strategy.me, strategy.post_player, strategy.big_blind = 1, 0, {0: 0, 1: 1}, 100.0
    strategy.start_stack = dict.fromkeys(range(players), 10_000.0)
    strategy._villain_profile = lambda: profile
    strategy.ranges = [card_mask(board).astype(float) * (np.random.default_rng(s).random(1326) < 0.4) for s in (1, 2)]
    state = {"pot": 1000.0, "bets": (0.0, 0.0), "behind": (3000.0, 3000.0), "acted": (False, False), "raises": 0, "last_raise": 0.0}
    read = strategy._solve(board, state, 0)
    return read, strategy._solve(board, state, 0, locks={})


def frequency(spot, node, kinds):
    """How often a decision ends in one of these kinds of action, over the whole range."""
    n = spot.tree.nodes[node]
    reach = spot.solver.average_reach(n.player)[node]
    sigma = spot.solver.average_strategy(node)
    return float(sum(sigma[k] @ reach for k, a in enumerate(n.actions) if a.startswith(kinds)) / reach.sum())


def test_a_balanced_player_is_not_exploited():
    from pokerlab.strategies.exploit import NORMAL

    normal = NORMAL["short"]["river"]
    read, plain = reading(normal["fold"], normal["raise"], normal["bet"])
    assert not read.solver.locks
    assert np.allclose(read.solver.average_strategy(0), plain.solver.average_strategy(0))
    few, _ = reading(0.0, 0.0, 0.0, n=1)  # one hand says little
    assert all(weight < 0.1 for weight, _ in few.solver.locks.values())


def test_the_record_decides_between_a_balanced_and_an_unusual_player():
    from pokerlab.strategies.exploit import GRID, belief

    assert belief([(0, 0, 0.4)])[0] == 0
    for n in (5, 50, 500):  # as often as balanced players
        assert belief([(0.4 * n, n, 0.4)])[0] == 0
    sure = [belief([(0, n, 0.4)])[0] for n in (2, 5, 10, 20)]  # never does it
    assert sure == sorted(sure) and sure[0] < 0.1 and sure[2] > 0.6 and sure[3] > 0.95
    both = belief([(0, 5, 0.4), (0, 5, 0.5)])[0]  # streets add up
    assert both > belief([(0, 5, 0.5)])[0]
    sure, chances = belief([(150, 1000, 0.4)])
    assert sure > 0.99 and chances.sum() == pytest.approx(1)
    assert float(chances @ GRID) == pytest.approx(np.log(0.15 / 0.85) - np.log(0.4 / 0.6), abs=0.05)
    rng = np.random.default_rng(1)  # balanced players are seldom taken for unusual ones
    assert np.mean([belief([(rng.binomial(20, 0.4), 20, 0.4)])[0] for _ in range(500)]) < 0.06


def test_players_who_never_fold_are_not_bluffed():
    station, plain = reading(0.15, 0.02, 0.1)
    facing = next(i for i, n in enumerate(plain.tree.nodes) if n.kind == "decision" and n.player == 1 and "fold" in n.actions)
    assert frequency(station, facing, "fold") < frequency(plain, facing, "fold") - 0.1
    share = station.solver.payoffs.equity(0, station.solver.ranges[1]) / station.solver.payoffs.mass(0, station.solver.ranges[1])

    def bluffs(spot):
        sigma = spot.solver.average_strategy(0)
        return float((1 - sigma[spot.tree.nodes[0].actions.index("check")])[share < 0.2].mean())

    assert bluffs(plain) > 0.05 and bluffs(station) < 0.5 * bluffs(plain)


def test_ranges_lean_only_toward_unusually_loose_or_tight_players():
    from types import SimpleNamespace

    from pokerlab.engine.observations import PlayerPublicStats
    from pokerlab.strategies.exploit import ExploitStrategy

    def lean(played, hands=300):
        stats = {1: PlayerPublicStats(hands=hands, vpip_hands=round(played * hands))}
        return ExploitStrategy(0).range_lean(SimpleNamespace(player_stats=stats, num_players=6), 1)

    assert lean(0.26) == 0 and lean(0.29) < 0.01
    assert lean(0.55) == pytest.approx(0.5, abs=0.01) and lean(0.08) == pytest.approx(0.5, abs=0.01)
    assert lean(0.55, hands=3) < 0.05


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
    original = s._to_action

    def to_action(obs, label, amount, preflop, **more):
        if not preflop:
            out = s._street_state(obs.history, len(obs.history), obs)
            checked.append(abs(out["pot"] + sum(out["bets"]) - obs.pot))
            me = s.post_player[obs.seat]
            checked.append(abs(out["behind"][me] - obs.stack))
        return original(obs, label, amount, preflop, **more)

    s._to_action = to_action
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


@pytest.mark.parametrize("stack, solved", [(100, True), (10, True), (400, True), (900, True)])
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
    ([100] * 6, 100), ([25] * 6, 20), ([45] * 6, 45), ([33] * 6, 45), ([65] * 6, 45), ([180] * 6, 200), ([9] * 6, 10), ([4] * 6, 10), ([400] * 6, 200), ([1000] * 6, 200),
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


@pytest.mark.parametrize("depth", [200, 800])
def test_very_deep_stacks_never_go_in_because_a_shallower_strategy_would(depth):
    """Against raise after raise the stored strategy ends all-in at 200bb; 800bb deep it raises by a normal amount instead."""
    from pokerlab.agents.heuristics import check_or_call, raise_to
    from pokerlab.engine.actions import ActionType

    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None}, lineup=[{"type": "TAG"}] * 2)
    game, seen = config.game_info(), []
    strategy = create_agent("Experimental", "Hero", 3, {"strategy": "blueprint"}).strategy

    class Raiser(type(create_agent("CallingStation", "x", 0))):
        def act(self, obs):
            level = max(obs.bets)
            strategy._near_solved_depth(obs)
            assert strategy.deeper == (depth > 340) and strategy.blueprint.spec["stack"] == 200
            stored = strategy.stats["blueprint preflop"]
            action = strategy._blueprint_action(obs)
            if strategy.stats["blueprint preflop"] > stored and action.type is ActionType.RAISE:  # not solved at the table
                seen.append((action.amount, level, obs.max_raise_to))
            return raise_to(obs, 3 * level) if obs.can(ActionType.RAISE) and len(obs.history) < 4 else check_or_call(obs)

    for hand in range(25):
        play_hand(agents={s: Raiser(f"r{s}", s) for s in range(6)}, seats=list(range(6)), button_seat=hand % 6, stacks=dict.fromkeys(range(6), depth * game.big_blind),
                  game=game, rake_function=make_rake_function(config.rake_config()), deck_rng=random.Random(f"deep-{hand}"), hand_id=hand, strict=True)
    shoved = [a for a in seen if a[0] >= a[2]]
    assert seen and (depth == 200 or not shoved)


def test_raked_tables_use_a_blueprint_trained_with_rake(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from pokerlab.strategies import blueprint as bp

    for name in ("blueprint_45", "blueprint_100", "blueprint_100_rake"):
        (tmp_path / f"{name}.npz").touch()
    monkeypatch.setattr(bp, "DATA", tmp_path)
    bp.library.cache_clear()
    try:
        stems = lambda raked: {d: p.replace("\\", "/").split("/")[-1] for d, p in bp.library(raked).items()}
        assert stems(False) == {45.0: "blueprint_45.npz", 100.0: "blueprint_100.npz"}
        assert stems(True) == {45.0: "blueprint_45.npz", 100.0: "blueprint_100_rake.npz"}
    finally:
        monkeypatch.undo()
        bp.library.cache_clear()
    table = lambda share, cap: SimpleNamespace(big_blind=50, game=SimpleNamespace(rake_percentage=share, rake_cap=cap))
    assert [bp.takes_rake(table(*x)) for x in ((0.05, 150), (0.05, 20), (0.0, None), (0.01, None), (0.03, None))] == [True, False, False, False, True]


def answer(strategy: str, action: str, hand: str, hand_id: int = 1) -> dict[str, float]:
    """How a strategy answers a preflop line at 200 big blinds: the odds of its actions."""
    from pokerlab.connectors.slumbot import observation, parse_action
    from pokerlab.engine.cards import card_id

    state = parse_action(action)
    agent = create_agent("Experimental", "Hero", hand_id, {"strategy": strategy, "strategy_params": {"preflop_iterations": 400}})
    odds = agent.act(observation(state, state.to_act, (card_id(hand[:2]), card_id(hand[2:])), (), hand_id)).odds
    assert agent.strategy.stats["fallback_hands"] == 0, agent.strategy.last_error
    out: dict[str, float] = {}
    for a, p in odds() if callable(odds) else odds:
        out[a.type.value] = out.get(a.type.value, 0.0) + p
    return out


@pytest.mark.parametrize("strategy", ["gto", "exploit"])
def test_raises_are_answered_at_their_own_size(strategy):
    for size in (200, 250, 260, 300, 350, 450):  # none of them is ever taken for an all-in
        for hand_id in range(12):
            assert answer(strategy, f"b{size}", "KhQh", hand_id).get("fold", 0) < 0.05, size
    folds = [answer(strategy, f"b{size}", "Jc6d").get("fold", 0) for size in (200, 600)]
    assert folds[0] < 0.2 and folds[1] > 0.9  # a cheap raise is called much wider
    assert answer(strategy, "b20000", "Jc6d")["fold"] > 0.99  # and a real all-in is one


def test_hands_with_odd_raise_sizes_stay_on_the_tree():
    from pokerlab.engine.actions import Action, ActionType

    class Raiser:
        """Raises to odd sizes before the flop, then checks and calls."""

        def __init__(self, seed):
            self.rng = random.Random(seed)

        def new_hand(self, hand_id):
            pass

        def observe_hand(self, record):
            pass

        def act(self, obs):
            if obs.street == 0 and obs.can(ActionType.RAISE) and self.rng.random() < 0.7:
                to = int(obs.current_bet * self.rng.uniform(2, 5))
                return Action(ActionType.RAISE, max(obs.min_raise_to, min(obs.max_raise_to, to)))
            return Action.check() if obs.can(ActionType.CHECK) else Action.call()

    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "Nit"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    for name in ("gto", "exploit"):
        hero = create_agent("Experimental", "Hero", 5, {"strategy": name, "strategy_params": {
            "deep_flop": None, "preflop_iterations": 200, "postflop_iterations": 10, "flop_samples": 6,
            "turn_lookahead": False, "river_iterations": 20}})
        for hand in range(16):
            result = play_hand(agents={0: hero, 1: Raiser(hand)}, seats=[0, 1], button_seat=hand % 2, stacks={0: 5000, 1: 5000},
                               game=game, rake_function=rake, deck_rng=random.Random(f"odd-{hand}"), hand_id=hand, strict=True)
            hero.observe_hand(result.public_record())
        stats = hero.strategy.stats
        assert stats["fallback_hands"] == 0, hero.strategy.last_error
        assert stats["preflop_sizes"] > 5 and len(_SIZE_CACHE) <= SIZES_KEPT
        if name == "exploit":
            assert stats["preflop_exploit_solves"] > 0


def test_odd_bets_after_the_flop_are_read_at_their_own_size():
    from pokerlab.engine.actions import Action, ActionType

    class Bettor:
        """Calls before the flop, then bets and raises odd shares of the pot."""

        def __init__(self, seed):
            self.rng = random.Random(seed)

        def new_hand(self, hand_id):
            pass

        def observe_hand(self, record):
            pass

        def act(self, obs):
            kind = ActionType.RAISE if obs.can(ActionType.RAISE) else ActionType.BET
            if obs.street > 0 and obs.can(kind) and self.rng.random() < 0.6:
                to = obs.current_bet + int((obs.pot + obs.to_call) * self.rng.choice((0.2, 0.5, 1.0, 1.5, 2.2)))
                return Action(kind, max(obs.min_raise_to, min(obs.max_raise_to, to)))
            return Action.check() if obs.can(ActionType.CHECK) else Action.call()

    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "Nit"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": {
        "deep_flop": None, "preflop_iterations": 200, "postflop_iterations": 10, "flop_samples": 6,
        "turn_lookahead": False, "river_iterations": 20}})
    read, mapped = [], hero.strategy._map_action

    def record(tree, node, a, amount):
        i = mapped(tree, node, a, amount)
        if a.street > 0 and a.type in (ActionType.BET, ActionType.RAISE) and a.seat != hero.strategy.me:
            level = max(tree.nodes[node].bets)
            read.append((tree.nodes[node].amounts[i] - level) / (a.amount - level))
        return i

    hero.strategy._map_action = record
    for hand in range(30):
        play_hand(agents={0: hero, 1: Bettor(hand)}, seats=[0, 1], button_seat=hand % 2, stacks={0: 5000, 1: 5000},
                  game=game, rake_function=rake, deck_rng=random.Random(f"bets-{hand}"), hand_id=hand, strict=True)
    stats = hero.strategy.stats
    assert stats["fallback_hands"] == 0, hero.strategy.last_error
    assert stats["exact_sizes"] > 5 and stats["translated"] == 0
    assert len(read) > 15 and 1 / 1.15 < min(read) and max(read) < 1.4  # above 1.15: nearly all-in
    assert stats["answered"] > 5  # and answered from the same solution


def test_a_bettor_who_bluffs_more_gains_nothing_against_our_answers():
    """Solved again after a bet, for the hands that bet, folding too much looks free; the bettor then bets more hands."""
    from pokerlab.engine.cards import parse_cards
    from pokerlab.solver.postflop import solve_spot
    from pokerlab.solver.preflop import CLASSES, solve_preflop
    from pokerlab.solver.ranges import expand_classes
    from pokerlab.solver.street import DECISION, Sizing

    board = parse_cards("Ks8d5h2cJd")
    ranges = tuple(expand_classes(dict(zip(CLASSES, solve_preflop(100, iterations=200).range_after([], p)))) for p in (0, 1))
    street = solve_spot(board, ranges, 1000.0, (0.0, 0.0), (4000.0, 4000.0), 0, Sizing(), 100.0, iterations=300)
    solver, tree = street.solver, street.tree
    settled = solver.best_response_values()[0]
    again = {}
    for label, node in zip(tree.nodes[0].actions, tree.nodes[0].children):
        if label.startswith("bet"):
            size = max(tree.nodes[node].bets)
            bettors = ranges[0] * street.full_strategy(0)[tree.nodes[0].actions.index(label)]
            fixed = solve_spot(board, (bettors, ranges[1]), 1000.0, (size, 0.0), (4000.0 - size, 4000.0), 1, Sizing(), 100.0,
                               raises=1, last_raise=size, iterations=300)
            assert tree.nodes[node].kind == DECISION and fixed.tree.nodes[0].actions == tree.nodes[node].actions
            again[node] = (1.0, fixed.full_strategy(0)[:, street.combos[1]])
    assert solver.exploitability() < 10  # one percent of the pot: the answers we give now
    solver.locks.update(again)
    assert solver.best_response_values()[0] - settled > 50


def test_rivers_are_solved_with_the_hands_that_should_not_be_there(monkeypatch):
    """The gate comes from the turn solution, and after an unusual bet from the river solution before it."""
    from pokerlab.engine.actions import Action, ActionType
    from pokerlab.solver.gate import river_gate
    from pokerlab.strategies import gto

    class Bettor:
        """Checks and calls up to the river, then often bets half the pot."""

        def __init__(self, seed):
            self.rng = random.Random(seed)

        def new_hand(self, hand_id):
            pass

        def observe_hand(self, record):
            pass

        def act(self, obs):
            kind = ActionType.RAISE if obs.can(ActionType.RAISE) else ActionType.BET
            if obs.street == 3 and obs.can(kind) and self.rng.random() < 0.7:
                to = obs.current_bet + int((obs.pot + obs.to_call) * 0.5)
                return Action(kind, max(obs.min_raise_to, min(obs.max_raise_to, to)))
            return Action.check() if obs.can(ActionType.CHECK) else Action.call()

    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "Nit"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    quick = {"deep_flop": None, "preflop_iterations": 200, "postflop_iterations": 10, "flop_samples": 6,
             "lookahead_iterations": 4, "river_cards": 48, "river_iterations": 20}
    made = {}
    for weight in (1.0, 0.0):
        gates = made[weight] = []

        def noted(spot, node, player, extra, card=None):
            gates.append((card is None, river_gate(spot, node, player, extra, card)))
            return gates[-1][1]

        monkeypatch.setattr(gto, "river_gate", noted)
        hero = create_agent("Experimental", "Hero", 5, {"strategy": "gto", "strategy_params": {**quick, "gate": weight}})
        for hand in range(8):
            play_hand(agents={0: hero, 1: Bettor(hand)}, seats=[0, 1], button_seat=hand % 2, stacks={0: 5000, 1: 5000},
                      game=game, rake_function=rake, deck_rng=random.Random(f"gate-{hand}"), hand_id=hand, strict=True)
        stats = hero.strategy.stats
        assert stats["fallback_hands"] == 0, hero.strategy.last_error
        assert (stats["gated"] > 0) == (weight > 0)
    assert not made[0.0] and all(g is not None for _, g in made[1.0])
    assert any(again for again, _ in made[1.0]) and not all(again for again, _ in made[1.0])
