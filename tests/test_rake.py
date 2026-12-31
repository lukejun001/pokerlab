import random

import numpy as np
import pytest
from conftest import Scripted, folder, jammer, passive, random_policy, rigged

from pokerlab.engine.actions import Action, ActionType
from pokerlab.engine.rake import RakeConfig

RAKE = RakeConfig(percentage=0.04, cap=150, no_flop_no_drop=True)


def test_hand_rake_rules():
    assert RakeConfig().hand_rake(10_000, 9, True) == 0
    assert RAKE.hand_rake(1000, 9, True) == 40
    assert RAKE.hand_rake(1010, 9, True) == 40  # rounds down
    assert RAKE.hand_rake(10_000, 9, True) == 150  # capped
    assert RAKE.hand_rake(10_000, 9, False) == 0  # no flop, no drop
    assert RakeConfig(percentage=0.04, no_flop_no_drop=False).hand_rake(1000, 9, False) == 40
    assert RakeConfig(percentage=0.04).hand_rake(1_000_000, 9, True) == 40_000  # uncapped


def test_cap_by_players():
    rake = RakeConfig(percentage=0.05, cap=999, cap_by_players={2: 50, 3: 100, 5: 150})
    assert rake.cap_for(2) == 50
    assert rake.cap_for(4) == 100
    assert rake.cap_for(9) == 150
    assert rake.hand_rake(10_000, 2, True) == 50
    assert RakeConfig(percentage=0.05, cap=999, cap_by_players={3: 100}).cap_for(2) == 999


def test_config_validation_and_parsing():
    with pytest.raises(ValueError):
        RakeConfig(percentage=1.5)
    parsed = RakeConfig.from_dict({"percentage": 0.04, "cap": 150, "cap_by_players": {"2": 50}})
    assert parsed.cap_by_players == {2: 50} and parsed.cap == 150


def test_single_pot_rake_comes_out_of_winner(run_hand):
    # Heads-up limp/check to showdown: pot 100 -> rake 4, winner nets +46.
    deck = rigged(["AsAh", "7c2d"], board="Kd8c9dJh3s")
    agents = {0: Scripted(passive), 1: Scripted(passive)}
    r = run_hand(agents, button=1, deck=deck, rake=RAKE)
    assert r.rake == 4
    assert r.net == {0: 46, 1: -50}
    assert r.rake_attributed == {0: 4.0}


def test_no_flop_no_drop(run_hand):
    agents = {s: Scripted(folder) for s in range(9)}
    r = run_hand(agents, rake=RAKE)
    assert r.rake == 0 and sum(r.net.values()) == 0


def test_preflop_all_in_with_board_is_raked(run_hand):
    # All-in preflop still deals a flop, so the pot is raked.
    agents = {0: Scripted(jammer), 1: Scripted(jammer)}
    r = run_hand(agents, button=1, rake=RAKE)
    assert len(r.board) == 5
    assert r.rake == 150


def test_cap_applies_to_whole_hand_with_side_pots(run_hand):
    """PokerKit's own rake caps each pot separately; ours caps the hand."""
    deck = rigged(["AsAh", "KsKh", "7c2d"], board="Ad8c9dJh3s")
    agents = {s: Scripted(jammer) for s in range(3)}
    r = run_hand(agents, button=2, stacks={0: 1000, 1: 3000, 2: 5000}, deck=deck, rake=RAKE)
    # Pots: main 3000 (all three), side 4000 (seats 1, 2). Nominal hand rake = min(280, 150) = 150.
    assert 149 <= r.rake <= 150
    assert sum(r.final_stacks.values()) + r.rake == 9000
    # Rake split pro rata across the pots won: main pot -> seat 0, side pot -> seat 1.
    assert set(r.rake_attributed) == {0, 1}
    assert sum(r.rake_attributed.values()) == pytest.approx(r.rake)
    assert r.net[2] == -3000  # the loser pays no rake


def test_split_pot_rake_attribution(run_hand):
    deck = rigged(["2c3d", "4h5d"], board="AsKsQsJsTs")
    agents = {0: Scripted(passive), 1: Scripted(passive)}
    r = run_hand(agents, button=1, deck=deck, rake=RAKE)
    assert r.rake == 4
    assert r.rake_attributed == {0: 2.0, 1: 2.0}
    assert r.net == {0: -2, 1: -2}


def test_uncalled_bet_is_not_raked(run_hand):
    def bet_flop(obs):
        if obs.street > 0 and obs.can(ActionType.BET):
            return Action.bet(1000)
        return passive(obs) if obs.street == 0 else Action.fold()

    agents = {0: Scripted(bet_flop), 1: Scripted(bet_flop)}
    r = run_hand(agents, button=1, rake=RAKE)
    # Pot was 100 when the flop bet went uncalled: rake 4 on 100, not on 1100.
    assert r.rake == 4
    assert sorted(r.net.values()) == [-50, 46]


@pytest.mark.parametrize("players", [2, 3, 6, 9])
def test_randomized_conservation_and_cap(run_hand, players):
    rng = random.Random(players)
    rake = RakeConfig(percentage=0.05, cap=120, no_flop_no_drop=True)
    for hand in range(150):
        agents = {s: Scripted(random_policy(rng)) for s in range(players)}
        stacks = {s: rng.choice([60, 400, 1500, 5000, 12000]) for s in range(players)}
        r = run_hand(agents, button=hand % players, stacks=stacks, deck=random.Random(hand), rake=rake)
        assert sum(stacks.values()) == sum(r.final_stacks.values()) + r.rake
        assert sum(r.net.values()) == -r.rake
        assert 0 <= r.rake <= 120
        if not r.board:
            assert r.rake == 0
        total_pot = sum(r.winnings.values()) + r.rake
        nominal = rake.hand_rake(total_pot, players, bool(r.board))
        assert nominal - players <= r.rake <= nominal
        assert sum(r.rake_attributed.values()) == pytest.approx(r.rake)


# --- rake in the solvers ---------------------------------------------------------------------

BOARD = (2, 21, 24, 39, 46)


def some_ranges(board, hands=120):
    from pokerlab.solver.ranges import card_mask

    rng = np.random.default_rng(5)
    return [np.where(rng.permutation(1326) < hands, 1.0, 0.0) * card_mask(board) for _ in range(2)]


@pytest.mark.parametrize("street, options", [
    (5, {}), (4, {"lookahead": True, "river_cards": 48}), (4, {}), (3, {"deep": (49, 1)}),
])
def test_a_rake_that_is_always_at_its_cap_leaves_the_pot_minus_the_cap(street, options):
    """Every pot is at least 1000, so half of it, but at most 40, is always 40: what both players win together is known."""
    from pokerlab.solver.postflop import solve_spot
    from pokerlab.solver.street import Rake, Sizing

    board = BOARD[:street]
    ranges, args = some_ranges(board), (1000.0, (0.0, 0.0), (900.0, 900.0), 0, Sizing(bets=(0.5,), max_raises=2), 100.0)
    together = [sum(solve_spot(board, ranges, *args, iterations=8, rake=rake, **options).solver.expected_values())
                for rake in (Rake(), Rake(0.5, 40.0))]
    assert together[0] - together[1] == pytest.approx(40, abs=1.5)
    assert together[1] == pytest.approx(960, abs=0.01 if street == 5 else 15)


def test_uncalled_chips_are_not_raked_in_the_solvers():
    from pokerlab.solver.multiway import MultiNode, MultiSizing, MultiwaySolver
    from pokerlab.solver.street import Rake, Sizing, build_street

    rake, config = Rake(0.05, 30.0), RakeConfig(0.05, 30)
    tree = build_street(100.0, (0.0, 0.0), (400.0, 400.0), 0, Sizing(bets=(1.0,)), 10.0, rake=rake)
    bet = tree.child(0, next(a for a in tree.nodes[0].actions if a.startswith("bet")))
    folded, called = (tree.nodes[tree.child(bet, a)] for a in ("fold", "call"))
    assert tree.won(folded) == 200 - config.hand_rake(100, 2, True) and tree.won(called) == 300 - config.hand_rake(300, 2, True)

    # 30 each and 10 from a player who left; then one is all-in for 30, one for 80, and the third bet 200.
    solver = MultiwaySolver(BOARD, [r for r in (*some_ranges(BOARD), some_ranges(BOARD)[0])], (30, 30, 30), (30, 80, 200), 10, 1,
                            MultiSizing(), 1.0, rake=rake)
    _, _, (_, amounts, masks) = solver._settle([MultiNode(-1, (30, 80, 200), (False,) * 3)], [0], 10)
    share = 1 - config.hand_rake(200, 3, True) / 200  # 120 of the 320 chips were never called
    assert amounts.tolist() == pytest.approx([100 * share, 100 * share, 120]) and masks.tolist() == [7, 6, 4]
    won, _, _ = solver._settle([MultiNode(-1, (30, 80, 200), (True, True, False))], [0], 10)
    assert won[2, 0] == pytest.approx(30 - 200 + 320 - 10)


def test_a_raked_pot_is_called_less():
    from pokerlab.solver.postflop import solve_spot
    from pokerlab.solver.street import Rake, Sizing

    ranges = some_ranges(BOARD, 300)
    calls = []
    for rake in (Rake(), Rake(0.10)):
        spot = solve_spot(BOARD, ranges, 1000.0, (0.0, 0.0), (1000.0, 1000.0), 0, Sizing(bets=(1.0,), max_raises=1), 100.0,
                          iterations=400, rake=rake)
        facing = spot.tree.child(0, "allin")
        node = spot.tree.nodes[facing]
        calls.append(float(spot.solver.average_strategy(facing)[node.actions.index("call")].mean()))
        assert spot.solver.exploitability() < 10  # a player who keeps to it loses less than 1% of the pot
    assert calls[1] < calls[0] - 0.01


def test_before_the_flop_only_pots_that_see_one_are_raked():
    """Ten big blinds, all-in or fold: a tenth of a called pot is two of them, but the cap leaves it at one."""
    from pokerlab.solver.preflop import CLASSES, PUSH_FOLD_SIZING, class_combos, solve_preflop
    from pokerlab.solver.resolve import Hand, LineSolver, resolve
    from pokerlab.solver.street import FOLD, LEAF, NO_RAKE, Rake

    rake = Rake(0.1, 1.0)
    combos = np.array([len(class_combos()[c]) for c in CLASSES])
    share = lambda row: float(combos @ row / 1326)
    solved = [solve_preflop(10, PUSH_FOLD_SIZING, iterations=1500, rake=r) for r in (NO_RAKE, rake)]
    tree = solved[1].tree
    assert {tree.won(n) for n in tree.nodes if n.kind == LEAF} == {1900.0}  # chips, 100 a big blind
    assert all(tree.won(n) == sum(n.bets) for n in tree.nodes if n.kind == FOLD)
    calls = [share(s.solver.average_strategy(s.tree.child(0, "allin"))[1]) for s in solved]
    assert calls[1] < calls[0] - 0.02

    # The same game in the solver for raises of unusual sizes.
    jam = lambda r: Hand((0, 0, 0, 0, 10.0, 10.0), ((4, "raise", 10.0),), 0, rake=r)
    any_two = np.ones((6, 169))
    line = LineSolver(jam(rake), any_two)
    assert sorted(line.won[line.player < 0].tolist()) == pytest.approx([1.5, 11.0, 19.0])
    again = [share(resolve(jam(r), any_two, iterations=400).strategy[1]) for r in (NO_RAKE, rake)]
    assert again == pytest.approx(calls, abs=0.03)


@pytest.mark.parametrize("players", [2, 3])
def test_the_bot_counts_the_rake_of_its_table(players, monkeypatch):
    from pokerlab.agents import create_agent
    from pokerlab.engine.game import play_hand
    from pokerlab.engine.rake import make_rake_function
    from pokerlab.simulation.configurations import SimulationConfig
    from pokerlab.solver.street import Rake
    from pokerlab.strategies import gto, multiway

    seen, solve = [], gto.solve_spot

    def heads_up(*args, **kwargs):
        seen.append(kwargs["rake"])
        return solve(*args, **kwargs)

    def three_way(*args, **kwargs):  # noted, but not solved: the stored strategy plays on
        seen.append(kwargs["rake"])
        raise ValueError("only looking")

    monkeypatch.setattr(gto, "solve_spot", heads_up)
    monkeypatch.setattr(multiway, "AheadSolver", three_way)
    monkeypatch.setattr(multiway, "MultiwaySolver", three_way)
    config = SimulationConfig(players=players, rake={"percentage": 0.05, "cap_by_players": {2: 100, 3: 300}},
                              lineup=[{"type": "Experimental", "id": "Hero"}] + [{"type": "CallingStation"}] * (players - 1))
    quick = {"deep_flop": None, "preflop_iterations": 100, "postflop_iterations": 4, "flop_samples": 4, "lookahead_iterations": 2,
             "river_cards": 6, "river_iterations": 10}
    for count in (True, False):
        seen.clear()
        hero = create_agent("Experimental", "Hero", 5, {"strategy": "exploit", "strategy_params": {**quick, "count_rake": count}})
        agents = {0: hero, **{k: create_agent("CallingStation", f"S{k}", k, {}) for k in range(1, players)}}
        for hand in range(4):
            play_hand(agents=agents, seats=list(range(players)), button_seat=hand % players, stacks=dict.fromkeys(range(players), 10000),
                      game=config.game_info(), rake_function=make_rake_function(config.rake_config()),
                      deck_rng=random.Random(f"raked-{hand}"), hand_id=hand, strict=True)
        assert hero.strategy.stats["fallback_hands"] == 0 and seen
        assert set(seen) == {Rake(0.05, {2: 100, 3: 300}[players]) if count else Rake()}
        if players == 2:  # before the flop the cap is counted in big blinds
            assert hero.strategy.preflop.rake == (Rake(0.05, 100 / config.big_blind) if count else Rake())
