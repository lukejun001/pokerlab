import numpy as np
import pytest

from pokerlab.solver.preflop import CLASSES, class_combos
from pokerlab.solver.resolve import Hand, LineSolver, build_line, realization, resolve

COMBOS = np.array([len(class_combos()[c]) for c in CLASSES], float)
ANY = np.ones((6, 169))
UTG, HJ, CO, BTN, SB, BB = range(6)


def folds(*places):
    return tuple((p, "fold", 0.0) for p in places)


def share(row):
    return float(COMBOS @ row / COMBOS.sum())


def facing_open(size, stacks=(100.0,) * 6):
    """The big blind's plan after a first raise to ``size`` and folds."""
    return resolve(Hand(stacks, ((UTG, "raise", size), *folds(HJ, CO, BTN, SB)), 0), ANY)


def test_push_or_fold_matches_the_known_equilibrium():
    plan = resolve(Hand((0, 0, 0, 0, 10.0, 10.0), ((SB, "raise", 10.0),), 0), ANY, iterations=400)
    assert plan.actions == ["fold", "call"]
    assert share(plan.ranges[SB]) == pytest.approx(0.583, abs=0.03)
    assert share(plan.strategy[1]) == pytest.approx(0.374, abs=0.03)


def test_bigger_raises_are_played_against_tighter():
    plans = [facing_open(x) for x in (2.5, 6.0, 20.0, 100.0)]
    plays = [1 - share(p.strategy[0]) for p in plans]
    assert plays == sorted(plays, reverse=True) and plays[0] > 0.3 and plays[-1] < 0.03
    shove = plans[-1].strategy[plans[-1].actions.index("call")]
    assert shove[CLASSES.index("AA")] > 0.99 and shove[CLASSES.index("AJs")] < 0.05


def test_a_short_stacks_shove_is_called_wider():
    short = facing_open(12.0, (12.0,) + (100.0,) * 5)
    call = short.strategy[short.actions.index("call")]
    assert share(call) > 3 * share(facing_open(100.0).strategy[1])
    assert call[CLASSES.index("99")] > 0.9
    assert short.actions == ["fold", "call"]  # nothing left to raise against


def test_tree_follows_the_hand_with_real_amounts():
    hand = Hand((100, 100, 40, 100, 100, 100), ((UTG, "raise", 6.0), (HJ, "call", 6.0), (CO, "raise", 40.0), *folds(BTN, SB, BB)), 0)
    nodes, path, taken = build_line(hand)
    here = nodes[path[-1]]
    assert here.player == UTG and here.bets == (6.0, 6.0, 40.0, 0, 0.5, 1.0)
    assert [nodes[i].actions[a] for i, a in zip(path, taken)] == ["raise", "call", "raise", "fold", "fold", "fold"]
    for n in nodes:
        assert len(n.actions) == len(n.children) and all(b <= s for b, s in zip(n.bets, hand.stacks))
        if n.player < 0 and sum(n.live) == 2:
            assert len({round(b, 6) for b, alive in zip(n.bets, n.live) if alive}) == 1
    with pytest.raises(ValueError, match="turn"):
        build_line(Hand((100.0,) * 6, ((UTG, "raise", 6.0), (CO, "call", 6.0)), 0))


def test_solution_is_close_to_a_best_response():
    solver = LineSolver(Hand((0, 0, 100.0, 100.0, 100.0, 100.0), ((CO, "raise", 7.0), *folds(BTN)), 0), ANY)
    solver.iterate(200)
    _, gain = solver.check()
    assert gain.max() < 0.05  # big blinds a hand


def test_equity_is_realized_fully_without_money_behind():
    oop, ip = realization(1e-3)
    assert np.allclose(oop, 1, atol=0.01) and np.allclose(ip, 1, atol=0.01)
    assert not np.allclose(realization(15.0)[0], 1, atol=0.1)
