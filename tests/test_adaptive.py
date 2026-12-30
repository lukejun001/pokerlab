"""The adaptive strategy's promises: GTO until convinced, a fixed limit on what a read may cost, fundamentals, style."""

import random

import numpy as np
import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.cards import parse_cards
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.solver.postflop import solve_spot
from pokerlab.solver.ranges import _strengths, card_mask
from pokerlab.solver.safe import against_balanced, lean, worst
from pokerlab.solver.street import DECISION, Sizing
from pokerlab.strategies.adaptive import SKILL, human_style, pointless

QUICK = {"deep_flop": None, "preflop_iterations": 200, "postflop_iterations": 30, "flop_samples": 8, "lookahead_iterations": 12,
         "river_cards": 6, "river_iterations": 60}


def spot(cards, seed=1, hands=250, iterations=150, **options):
    board = tuple(parse_cards(cards))
    rng = np.random.default_rng(seed)
    ranges = [np.where(rng.permutation(1326) < hands, 1.0, 0.0) * card_mask(board) for _ in range(2)]
    return solve_spot(board, ranges, 1000.0, (0.0, 0.0), (3000.0, 3000.0), 0, Sizing(), 100.0, iterations=iterations, **options)


def folds_too_much(solution, them, share=1.0):
    """Locks for a player who folds nearly everything but its best hands."""
    locks = {}
    for i, node in enumerate(solution.tree.nodes):
        if node.kind == DECISION and node.player == them and "fold" in node.actions:
            fixed = solution.solver.average_strategy(i) * 0.2
            fixed[node.actions.index("fold")] += 0.8
            locks[i] = (share, fixed)
    return locks


@pytest.mark.parametrize("cards, options", [("Kd8h4c2s9s", {}), ("Kd8h4c2s", {"lookahead": True, "river_cards": 4}),
                                            ("Kd8h4c", {"deep": (3, 1)})])
def test_a_read_never_costs_more_than_the_limit(cards, options):
    """However convinced we are, an opponent who knows our adjustment wins at most the limit more than from balanced play."""
    trusted = []
    for limit in (5.0, 20.0, 1e9):
        solution = spot(cards, iterations=60, hands=150, **options)
        before = worst(solution.solver, 0)
        trusted.append(lean(solution.solver, 0, folds_too_much(solution, 1), 60, limit))
        with against_balanced(solution.solver, 0):
            assert worst(solution.solver, 0) - before <= limit + 0.5
    (little, _), (more, _), (all_of_it, whole) = trusted
    assert 0 < little < more < all_of_it == 0.9 and whole == 1


def test_a_right_read_earns_more_than_balanced_play():
    plain, leaning = spot("Kd8h4c2s9s"), spot("Kd8h4c2s9s")
    locks = folds_too_much(plain, 1)
    lean(leaning.solver, 0, locks, 150, 20.0)
    plain.solver.locks.update(locks)
    assert leaning.solver.expected_values()[0] > plain.solver.expected_values()[0] + 15


def test_the_balanced_opponent_comes_back_and_goes_again():
    solution = spot("Kd8h4c2s9s")
    facing = next(i for i, n in enumerate(solution.tree.nodes) if n.kind == DECISION and n.player == 1 and "fold" in n.actions)
    balanced = solution.solver.average_strategy(facing).copy()
    lean(solution.solver, 0, folds_too_much(solution, 1), 50, 1e9)
    read = solution.solver.average_strategy(facing).copy()
    with against_balanced(solution.solver, 0):
        np.testing.assert_allclose(solution.solver.average_strategy(facing), balanced, atol=1e-9)
    np.testing.assert_allclose(solution.solver.average_strategy(facing), read)
    assert np.abs(read - balanced).max() > 0.3


def test_no_river_bet_that_only_better_hands_call():
    solution = spot("Kd8h4c2s9s")
    tree, solver = solution.tree, solution.solver
    rank = _strengths(solution.combos[1], solution.board)
    ours = _strengths(solution.combos[0], solution.board)
    middle = int(np.argsort(ours)[len(ours) // 2])
    combo, mine = int(solution.combos[0][middle]), ours[middle]
    assert not pointless(solution, 0, int(solution.combos[0][int(np.argmax(ours))]))  # the best hand gets called by worse ones
    bets = [a for a in tree.nodes[0].actions if a != "check"]
    for action in bets:  # everything better calls, everything worse folds
        child = tree.child(0, action)
        fixed = np.zeros((len(tree.nodes[child].actions), len(rank)))
        fixed[tree.nodes[child].actions.index("call")] = rank >= mine
        fixed[tree.nodes[child].actions.index("fold")] = rank < mine
        solver.locks[child] = (1.0, fixed)
    assert pointless(solution, 0, combo) == bets
    child = tree.child(0, bets[0])
    solver.locks[child] = (1.0, solver.locks[child][1][::1] * 0 + (np.array(tree.nodes[child].actions) == "call")[:, None])
    assert pointless(solution, 0, combo) == bets[1:]  # a bet that worse hands call is fine again


def refined(probs, values, at=0, style=None):
    """The rules applied to made-up odds and values at a flop decision with a pot of 1000."""
    from types import SimpleNamespace

    strategy = create_agent("Experimental", "Hero", 5, {"strategy": "adaptive", "strategy_params": {"style": style}}).strategy
    strategy.big_blind = 100.0
    solution = spot("Kd8h4c", iterations=2, deep=(2, 1))
    return strategy._refine(SimpleNamespace(street=1, hole_cards=(0, 1)), solution, at, probs, values)


def test_leftovers_are_dropped_but_never_because_of_an_action_nobody_plays():
    # Betting is 50 chips worse than checking, which the solution prefers: a leftover.
    assert refined({"check": 0.94, "bet:330": 0.06}, {"check": 300.0, "bet:330": 250.0}) == {"check": 1.0, "bet:330": 0.0}
    # The same gap the other way round: the bet looks better, but the solution hardly ever makes it.
    odds = {"check": 0.97, "bet:330": 0.03}
    assert refined(odds, {"check": 300.0, "bet:330": 900.0}) == pytest.approx(odds)
    close = {"check": 0.6, "bet:330": 0.4}  # a real mix is left alone
    assert refined(close, {"check": 300.0, "bet:330": 296.0}) == pytest.approx(close)


def test_a_style_is_not_drawn_to_actions_the_solution_does_not_play():
    odds = {"check": 0.97, "bet:330": 0.03}
    style = human_style("casual", 3)
    style.habits = {}
    assert style.adjust(odds, {"check": 300.0, "bet:330": 900.0}, 1000.0, {})["bet:330"] < 0.15


def test_a_read_on_the_hands_does_not_become_the_truth():
    """What we think the opponent holds is used for leaning; the balanced picture and the limit keep the hands it should hold."""
    from pokerlab.solver.safe import plans, twin

    copied = twin(spot("Kd8h4c2s9s", iterations=20).solver)
    assert all(a is copied._sums[0] for a in plans(copied, 0)) and copied.strategy_sum[0].base is copied._sums[0]
    solution, limit = spot("Kd8h4c2s9s"), 20.0
    before, held = worst(solution.solver, 0), solution.solver.ranges[1].copy()
    strong = held * (np.argsort(np.argsort(_strengths(solution.combos[1], solution.board))) > 0.7 * len(held))
    lean(solution.solver, 0, {}, 100, limit, theirs=strong)
    assert (solution.solver.ranges[1][strong == 0] == 0).all() and solution.solver.ranges[1].sum() == pytest.approx(held.sum())
    with against_balanced(solution.solver, 0):
        np.testing.assert_allclose(solution.solver.ranges[1], held)
        assert worst(solution.solver, 0) - before <= limit + 0.5


def test_a_style_stays_within_its_budget_and_has_habits():
    rng = random.Random(4)
    for skill, (budget, *_) in SKILL.items():
        style, spent = human_style(skill, "someone"), 0.0
        for _ in range(300):
            odds = [rng.random() for _ in range(3)]
            probs = {a: x / sum(odds) for a, x in zip(("fold", "call", "raise"), odds)}
            values = {a: rng.uniform(-60, 60) for a in probs}
            out = style.adjust(probs, values, 100.0, {"fold": ["big_fold"], "call": [], "raise": ["raise", "river_bluff"]})
            top = max(v for a, v in values.items() if probs[a] >= 0.1)
            cost = sum((probs[a] - out[a]) * min(values[a], top) for a in probs)
            assert sum(out.values()) == pytest.approx(1) and min(out.values()) >= 0 and cost <= budget * 100 + 1e-9
            spent += abs(out["raise"] - probs["raise"])
        assert spent > 0
    assert human_style("casual", 1).habits != human_style("casual", 2).habits
    assert human_style("casual", 1).habits == human_style("casual", 1).habits
    always = human_style("casual", 1)
    always.routine = 1.0
    even = {"check": 0.5, "bet:300": 0.5}
    first = always.pick(even, (3, "medium"), rng)
    assert len(first) == 1 and all(always.pick(even, (3, "medium"), rng) == first for _ in range(20))
    assert {tuple(always.pick(even, (3, k), rng)) for k in range(30)} == {("check",), ("bet:300",)}
    assert [always.round_chips(x, 100) for x in (237, 1130, 2260, 15260)] == [250, 1150, 2300, 15500]


def one_hand(agents, hand, name="adaptive"):
    """A hand as the simulator plays it: everybody hears that it starts and how it ended."""
    config = SimulationConfig(players=len(agents), rake={"percentage": 0, "cap": None}, lineup=[{"type": "TAG"}] * len(agents))
    for agent in agents.values():
        agent.new_hand(hand)
    result = play_hand(agents=agents, seats=sorted(agents), button_seat=hand % len(agents), stacks=dict.fromkeys(agents, 5000),
                       game=config.game_info(), rake_function=make_rake_function(config.rake_config()),
                       deck_rng=random.Random(f"{name}-{hand}"), hand_id=hand, strict=True)
    for agent in agents.values():
        agent.observe_hand(result.public_record())
    return result


def play(strategy, villain, hands, players=2, params=None, seed=5):
    hero = create_agent("Experimental", "Hero", seed, {"strategy": strategy, "strategy_params": {**QUICK, **(params or {})}})
    agents = {0: hero, **{k: create_agent(villain, f"V{k}", seed + k) for k in range(1, players)}}
    results = [tuple(one_hand(agents, hand).net.values()) for hand in range(hands)]
    assert hero.strategy.stats["fallback_hands"] == 0, hero.strategy.last_error
    return hero.strategy, results


def test_without_a_convincing_read_it_is_the_gto_strategy():
    adaptive, a = play("adaptive", "TAG", 6, params={"slack": 1e9, "convinced": 1.1})
    _, b = play("gto", "TAG", 6)
    assert a == b and adaptive.stats["leaned"] == 0


@pytest.mark.parametrize("style", [None, "casual"])
def test_it_leans_against_a_calling_station(style):
    strategy, _ = play("adaptive", "CallingStation", 40, params={"style": style})
    stats = strategy.stats
    assert stats["leaned"] > 0 and 0 < stats["leaned_trust"] < stats["leaned"] and stats["preflop_leaned"] > 0
    assert ("style_cost_bb" in stats) == (style is not None)


def test_it_plays_a_table_of_three():
    strategy, _ = play("adaptive", "CallingStation", 3, players=3, params={"style": "regular", "multiway": 0})
    assert strategy._table.search.name == "adaptive" and strategy._table.search.style.budget == SKILL["regular"][0]
    assert strategy._table.style.habits == human_style("regular", f"{strategy._table_options['seed']}").habits


def test_unknown_players_are_drawn_from_their_name_only():
    from pokerlab.agents.unknown import drawn_profile

    assert drawn_profile("a-1") == drawn_profile("a-1") != drawn_profile("a-2")
    folds = [drawn_profile(k)["fold_frequency"]["turn"] for k in range(200)]
    assert min(folds) < 0.2 and max(folds) > 0.8 and 0.4 < sum(folds) / 200 < 0.52
    for draw in range(5):
        agents = {0: create_agent("Unknown", "U", 1, {"draw": draw}), 1: create_agent("TAG", "T", 2)}
        for hand in range(30):
            one_hand(agents, hand)


def test_a_baiter_changes_its_face():
    agent = create_agent("Baiter", "B", 1, {"bait": {"type": "Nit"}, "trap": {"type": "Maniac"}, "hands": 4, "trap_hands": 2})
    faces, other = [], create_agent("TAG", "T", 2)
    for hand in range(12):
        faces.append(agent.face)
        one_hand({0: agent, 1: other}, hand)
    assert faces == (["bait"] * 4 + ["trap"] * 2) * 2
    assert agent.diagnostics()["hands:bait"] == 8 and agent.diagnostics()["hands:trap"] == 4


def test_the_insider_knows_how_we_adjusted():
    """An attacker that is told the strategy, and sees the same hands, follows the adjusted play without breaking down."""
    params = {**QUICK, "convinced": 0.05}
    hero = create_agent("Experimental", "Hero", 5, {"strategy": "adaptive", "strategy_params": params})
    lbr = {"type": "LBR", "params": {"target": "adaptive", "target_params": params, "equity_samples": 6}}
    other = create_agent("Baiter", "B", 6, {"bait": {"type": "CallingStation"}, "trap": lbr, "hands": 30})
    for hand in range(36):
        one_hand({0: hero, 1: other}, hand)
    trap = other.faces["trap"]
    assert trap.stats["broken_hands"] == 0, trap.last_error
    assert hero.strategy.stats["leaned"] > 0 and trap.shadow.stats["leaned"] > 0
