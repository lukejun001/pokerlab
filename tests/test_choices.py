"""Odds reported by the bots, and results without the luck of everybody's choices."""

import math
import random
from collections import Counter, defaultdict

import numpy as np
import pytest

from pokerlab.agents import create_agent
from pokerlab.analysis.choices import _deal_values, _Hand, choice_luck, deal_luck, luck_terms
from pokerlab.analysis.luck import luck_adjustments
from pokerlab.engine.actions import Action, ActionType, resampled, with_odds
from pokerlab.engine.cards import parse_cards
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.batch import run_batch
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.solver.abstraction import preflop_buckets
from pokerlab.solver.ranges import combo_index

BB = 50


def deal(kinds, hands, seed="odds", **params):
    """Hands between bots of these kinds, each with everybody's odds."""
    n = len(kinds)
    config = SimulationConfig(players=n, rake={"percentage": 0, "cap": None})
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    agents = {s: create_agent(*(("Experimental", f"b{s}", s, {"strategy": k, "strategy_params": params}) if k.islower()
                                else (k, f"b{s}", s))) for s, k in enumerate(kinds)}
    out = []
    for h in range(hands):
        for a in agents.values():
            a.new_hand(h)
        odds = []
        result = play_hand(agents=agents, seats=range(n), button_seat=h % n, stacks=dict.fromkeys(range(n), 100 * BB),
                           game=game, rake_function=rake, deck_rng=random.Random(f"{seed}-{h}"), hand_id=h, strict=True,
                           odds=odds)
        assert len(odds) == len(result.actions)
        out.append((result, odds))
    return out


@pytest.fixture(scope="module")
def stored():
    return deal(["blueprint"] * 6, 260)


def simple(kind):
    return "raise" if kind in (ActionType.BET, ActionType.RAISE) else kind.value


def check_odds(hands):
    """What the bots did against what they said they might do."""
    did, expected, spread = Counter(), defaultdict(float), defaultdict(float)
    for result, odds in hands:
        for a, options in zip(result.actions, odds):
            assert options and sum(p for _, p in options) == pytest.approx(1)
            chance = Counter()
            for option, p in options:
                chance[simple(option.type)] += p
            did[a.street, simple(a.type)] += 1
            for kind, p in chance.items():
                expected[a.street, kind] += p
                spread[a.street, kind] += p * (1 - p)
    for key, variance in spread.items():
        if variance > 3:
            assert abs(did[key] - expected[key]) < 4 * math.sqrt(variance), key


def put_in(hand, history):
    """Chips each player has paid after ``history``."""
    paid, bets, street = [0.0] * len(hand.seats), list(hand.blinds), 0
    for a in history:
        if a.street != street:
            paid, bets, street = [p + b for p, b in zip(paid, bets)], [0.0] * len(paid), a.street
        i = hand.seats.index(a.seat)
        bets[i] = bets[i] + a.amount if a.type is ActionType.CALL else (a.amount or bets[i])
    return [p + b for p, b in zip(paid, bets)]


def test_actions_carry_their_odds():
    fold, call = Action.fold(), Action.call()
    action = with_odds(call, [(fold, 1.0), (call, 3.0), (Action.raise_to(200), 0.0)])
    assert action == call and hash(action) == hash(call)  # the odds are a note, not part of the action
    assert action.odds == ((fold, 0.25), (call, 0.75))
    rng = random.Random(5)
    before = rng.getstate()
    odds = resampled(lambda: fold if rng.random() < 0.5 else call, rng, "x", draws=400)
    assert rng.getstate() == before and 0.4 < sum(p for a, p in odds if a == fold) < 0.6


def test_reported_odds_are_what_the_bots_do(stored):
    check_odds(stored)
    check_odds(deal(["TAG", "LAG", "CallingStation", "Balanced", "Maniac", "equity"], 200))


def test_solvers_report_their_odds():
    check_odds(deal(["gto", "gto"], 25, postflop_iterations=20, flop_samples=6, turn_lookahead=False, flop_model=False,
                    deep_flop=None))


def test_choice_luck_is_zero_sum_and_unbiased(stored):
    for hands in (stored, deal(["TAG", "LAG", "CallingStation", "Balanced", "Maniac"], 150)):
        luck = np.array([luck_terms(r, o, 25, BB) / BB for r, o in hands])
        assert abs(luck.sum(axis=3)).max() < 1e-6
        for part in (luck[:, 0].sum(axis=1), luck[:, 1].sum(axis=1)):
            assert (abs(part.mean(axis=0)) < 4 * part.std(axis=0) / len(part) ** 0.5 + 1e-9).all()


def test_two_players_are_the_button_and_the_big_blind():
    hands = deal(["LAG", "Balanced"], 200)
    luck = np.array([luck_terms(r, o, 25, BB) / BB for r, o in hands])
    dealt = np.array([[deal_luck(r, BB)[s] / BB for s in r.seats] for r, _ in hands])
    assert abs(luck.sum(axis=3)).max() < 1e-6 and abs(dealt.sum(axis=1)).max() < 1e-9
    for part in (dealt, luck[:, 0].sum(axis=1), luck[:, 1].sum(axis=1)):
        assert (abs(part.mean(axis=0)) < 4 * part.std(axis=0) / len(part) ** 0.5).all()
    net = np.array([[r.net[s] / BB for s in r.seats] for r, _ in hands])
    assert np.std(net - luck[:, 0].sum(axis=1) - dealt) < 0.95 * np.std(net)  # the cards alone
    # The tree was followed, not only the fallback: somebody has folded, so the other one owns the pot.
    result = next(r for r, _ in hands if len(r.board) == 3 and r.actions[-1].type is ActionType.FOLD)
    hand = _Hand(result, 25, BB)
    paid = put_in(hand, result.actions)
    loser = result.seats.index(result.actions[-1].seat)
    assert hand.followed(1, result.actions, paid).tolist() == pytest.approx(
        [-paid[i] if i == loser else paid[loser] for i in (0, 1)])


def test_the_luck_of_the_deal():
    values = _deal_values(100.0)
    aces, kings, trash = (preflop_buckets()[combo_index(parse_cards(c))] for c in ("AsAh", "KsKh", "7d2c"))
    assert values[aces, kings] > values[kings, aces] and values[aces, trash] > 0
    assert values[trash, aces] == pytest.approx(-0.5, abs=0.1)  # the button folds, which costs the small blind


def test_values_explain_the_river_exactly(stored):
    """With every card out, the stored strategy's value and the choices made must add up to the result."""
    checked = 0
    for result, odds in stored:
        first = next((k for k, a in enumerate(result.actions) if a.street == 3), None)
        if first is None:
            continue
        hand, history = _Hand(result, 25, BB), result.actions
        value = hand.followed(3, history[:first], put_in(hand, history[:first]))
        if value is None:
            continue
        net = np.array([result.net[s] for s in hand.seats])
        pot = sum(result.winnings.values())
        # Chips are whole and the tree's pots are not quite the real ones.
        assert abs(value + luck_terms(result, odds, 25, BB)[1, 3] - net).max() < 0.02 * pot + 1
        checked += 1
    assert checked > 20


def test_results_get_much_less_noisy(stored):
    raw, board, choices = [], [], []
    for result, odds in stored:
        net = np.array([result.net[s] for s in result.seats]) / BB
        old, new = luck_adjustments(result, 25, BB), choice_luck(result, odds, 25, BB)
        raw.append(net)
        board.append(net - [old[s] / BB for s in result.seats])
        choices.append(net - [new[s] / BB for s in result.seats])
    noise = [float(np.mean(np.square(x)) ** 0.5) for x in (raw, board, choices)]
    assert noise[2] < 0.7 * noise[1] < 0.7 * noise[0]


def test_simulations_can_take_out_choice_luck():
    lineup = [{"type": "Experimental", "id": f"b{k}", "params": {"strategy": "blueprint"}} for k in range(4)]
    config = dict(hands=8, chunk_size=4, players=4, rake={"percentage": 0, "cap": None}, duplicate=True, lineup=lineup)
    agents = run_batch(SimulationConfig(**config, luck_adjust="choices"), progress=False).stats.agents
    assert all(a.adjusted_deals == 8 for a in agents.values())
    assert sum(a.adjusted_deal_sum_bb for a in agents.values()) == pytest.approx(0, abs=1e-6)
    with pytest.raises(ValueError, match="luck_adjust"):
        SimulationConfig(luck_adjust="some")


def test_two_versions_meet_the_same_luck():
    """A different decision in one hand does not change the random numbers of the next."""
    a, b = (create_agent("Experimental", "x", 7, {"strategy": "exploit"}) for _ in range(2))
    b.strategy.rng.random()
    a.new_hand(3), b.new_hand(3)
    assert a.strategy.rng.random() == b.strategy.rng.random()
    assert a.strategy.fallback.rng.random() == b.strategy.fallback.rng.random()
