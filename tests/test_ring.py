import numpy as np
import pytest

from pokerlab.engine.actions import ActionType
from pokerlab.engine.observations import ActionRecord, Street
from pokerlab.solver.preflop import CLASSES
from pokerlab.solver.ring import POSITIONS, RingSolver, build_ring, follow

F, C, R = ActionType.FOLD, ActionType.CALL, ActionType.RAISE


@pytest.fixture(scope="module")
def solver():
    s = RingSolver(100, max_callers=1)
    s.iterate(25)
    return s


def history(*steps):
    return tuple(ActionRecord(seat, Street.PREFLOP, kind, amount, False) for seat, kind, amount in steps)


def test_ring_tree_is_consistent():
    nodes = build_ring(100)
    for i, n in enumerate(nodes):
        assert all(c > i for c in n.children)
        assert max(n.bets) <= 100
        if n.player < 0 and sum(n.live) > 1:  # everyone still in has matched the bet
            assert len({b for b, alive in zip(n.bets, n.live) if alive}) == 1


def test_ring_solution_is_nearly_unexploitable_and_positional(solver):
    value, gain = solver.check()
    assert gain.max() < 0.1  # big blinds per hand a best response could add
    assert abs(value.sum()) < 0.1  # chips are conserved (up to joint card removal)
    solution = solver.solution()
    weights = solver.prior / solver.prior.sum()
    node, opens = 0, []
    for _ in range(4):  # UTG, HJ, CO, BTN when folded to
        opens.append(float(solution.strategy(node)[1] @ weights))
        node = solution.nodes[node].children[0]
    assert opens == sorted(opens)
    assert solution.strategy(0)[1][CLASSES.index("AA")] > 0.99
    assert solution.strategy(0)[0][CLASSES.index("72o")] > 0.99


def test_follow_maps_real_hands_to_the_tree(solver):
    solution = solver.solution()
    seats = [1, 2, 3, 4, 5, 0]  # small blind first, button (seat 0) last
    line = follow(solution, history((3, F, 0), (4, F, 0), (5, F, 0), (0, R, 125), (1, F, 0)), seats, 50)
    node = solution.nodes[line.node]
    assert not line.broken and POSITIONS[node.player] == "BB" and node.raises == 1
    assert 0 < line.range(0).mean() < 1
    three = follow(solution, history((0, R, 125), (1, F, 0)), [1, 2, 0], 50)  # three-handed: same spot
    assert three.node == line.node
    assert follow(solution, history((3, F, 0), (4, R, 1000)), seats, 50).broken == "oversized raise"
    limped = follow(solution, history((3, C, 50), (4, F, 0)), seats, 50)
    assert limped.limpers == {3} and limped.range(3) is None and not limped.broken
