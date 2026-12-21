import random
import statistics

import pytest

from pokerlab.agents import create_agent
from pokerlab.agents.base import Agent
from pokerlab.analysis.luck import equity_shares, luck_adjustments
from pokerlab.engine.actions import Action
from pokerlab.engine.cards import parse_cards
from pokerlab.engine.game import play_hand
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.batch import run_batch
from pokerlab.simulation.configurations import SimulationConfig


class CheckDown(Agent):
    archetype = "CheckDown"

    def act(self, obs):
        return Action.call() if obs.to_call else Action.check()


def hands(agents, n, seed="luck"):
    config = SimulationConfig(players=2, rake={"percentage": 0, "cap": None})
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    for h in range(n):
        yield play_hand(agents=agents, seats=[0, 1], button_seat=h % 2, stacks={0: 5000, 1: 5000}, game=game,
                        rake_function=rake, deck_rng=random.Random(f"{seed}-{h}"), hand_id=h)


def test_equity_shares():
    aces, kings = parse_cards("AsAh"), parse_cards("KsKh")
    pre = equity_shares([aces, kings], (), set(), random.Random(1), samples=3000)
    assert pre[0] == pytest.approx(0.82, abs=0.03) and sum(pre) == pytest.approx(1.0)
    river = equity_shares([aces, kings], parse_cards("2c7d9hJsQc"), set())
    assert river == [1.0, 0.0]
    chop = equity_shares([parse_cards("2c3d"), parse_cards("2h3s")], parse_cards("AhKdQsJcTh"), set())
    assert chop == [0.5, 0.5]
    turn = equity_shares([aces, kings], parse_cards("2c7d9hJs"), set())
    assert turn[1] == pytest.approx(2 / 44)  # two kings left among 44 rivers


def test_corrections_are_zero_sum_and_unbiased():
    agents = {0: create_agent("CallingStation", "a", 1), 1: create_agent("LAG", "b", 2)}
    corrections = []
    for result in hands(agents, 300):
        luck = luck_adjustments(result, 25, 50)
        assert sum(luck.values()) == pytest.approx(0, abs=1e-6)
        corrections.append(luck[0] / 50)
    mean = statistics.mean(corrections)
    se = statistics.stdev(corrections) / len(corrections) ** 0.5
    assert abs(mean) < 3 * se


def test_check_down_luck_is_almost_all_removed():
    raw, adjusted = [], []
    for result in hands({0: CheckDown("a"), 1: CheckDown("b")}, 200):
        luck = luck_adjustments(result, 25, 50)
        raw.append(result.net[0])
        adjusted.append(result.net[0] - luck[0])
    # With no betting after the blinds only preflop equity is left (pot 100, so +-50 at most).
    assert statistics.stdev(adjusted) < 0.4 * statistics.stdev(raw)
    assert max(abs(a) for a in adjusted) <= 50 + 1e-6


def test_luck_adjusted_results_in_simulations():
    base = dict(hands=60, chunk_size=30, players=2, workers=1, rake={"percentage": 0, "cap": None},
                luck_adjust=True, lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    plain = run_batch(SimulationConfig(**base), progress=False)
    hero = plain.stats.agents["Hero"].summary(50)
    assert hero["adjusted_bb100"] is not None and hero["adjusted_bb100_std_error"] > 0
    dup = run_batch(SimulationConfig(**{**base, "duplicate": True}), progress=False)
    many = run_batch(SimulationConfig(**{**base, "duplicate": True, "workers": 2}), progress=False)
    a, b = dup.stats.agents["Hero"].summary(50), many.stats.agents["Hero"].summary(50)
    assert dup.stats.agents["Hero"].adjusted_deals == 60
    assert a["adjusted_bb100"] == pytest.approx(b["adjusted_bb100"])


def test_gto_reports_its_own_sampling_luck():
    from tests.test_strategies import heads_up

    strategy, _ = heads_up("gto", "TAG", 3, postflop_iterations=30, flop_samples=8)
    first = strategy.take_correction()
    assert isinstance(first, float)
    assert strategy.take_correction() == 0.0  # taking it resets it
