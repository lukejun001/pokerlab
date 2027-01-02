import pytest

from pokerlab.solver.best_response import best_response_value, expected_value, exploitability
from pokerlab.solver.cfr import CFRSolver
from pokerlab.solver.games import KuhnPoker, LeducPoker
from pokerlab.solver.tree import CHANCE, TERMINAL, GameTree

KUHN_VALUE = -1 / 18
LEDUC_VALUE = -0.0856  # published equilibrium value for the first player


@pytest.fixture(scope="module")
def kuhn():
    return GameTree.build(KuhnPoker())


@pytest.fixture(scope="module")
def leduc():
    return GameTree.build(LeducPoker())


def kuhn_equilibrium(alpha: float) -> dict:
    """The known one-parameter family of Kuhn equilibria; actions are (pass, bet)."""
    return {
        (0, ("J", "")): (1 - alpha, alpha), (0, ("Q", "")): (1, 0), (0, ("K", "")): (1 - 3 * alpha, 3 * alpha),
        (0, ("J", "pb")): (1, 0), (0, ("Q", "pb")): (2 / 3 - alpha, alpha + 1 / 3), (0, ("K", "pb")): (0, 1),
        (1, ("J", "p")): (2 / 3, 1 / 3), (1, ("Q", "p")): (1, 0), (1, ("K", "p")): (0, 1),
        (1, ("J", "b")): (1, 0), (1, ("Q", "b")): (2 / 3, 1 / 3), (1, ("K", "b")): (0, 1),
    }


def test_kuhn_tree_shape(kuhn):
    assert len(kuhn.infosets) == 12
    assert kuhn.kind[kuhn.root] == CHANCE
    assert sum(1 for k in kuhn.kind if k == TERMINAL) == 30  # 6 deals x 5 betting sequences


@pytest.mark.parametrize("alpha", [0.0, 0.2, 1 / 3])
def test_best_response_is_exact_on_known_equilibria(kuhn, alpha):
    sigma = kuhn_equilibrium(alpha)
    assert exploitability(kuhn, sigma) == pytest.approx(0, abs=1e-12)
    assert expected_value(kuhn, sigma) == pytest.approx(KUHN_VALUE)
    assert best_response_value(kuhn, sigma, 0) == pytest.approx(KUHN_VALUE)


def test_best_response_punishes_a_bad_strategy(kuhn):
    sigma = kuhn_equilibrium(0.0)
    sigma[(1, ("J", "p"))] = (0.0, 1.0)  # always bluff the jack
    assert exploitability(kuhn, sigma) > 0.01


@pytest.mark.parametrize("variant, iterations, bound", [("cfr+", 1000, 3e-4), ("cfr", 1000, 2e-3)])
def test_cfr_solves_kuhn(kuhn, variant, iterations, bound):
    solver = CFRSolver(kuhn, variant)
    solver.iterate(iterations)
    sigma = solver.average_strategy()
    assert exploitability(kuhn, sigma) < bound
    assert expected_value(kuhn, sigma) == pytest.approx(KUHN_VALUE, abs=2e-3)


def test_cfr_plus_solves_leduc(leduc):
    solver = CFRSolver(leduc, "cfr+")
    solver.iterate(50)
    early = exploitability(leduc, solver.average_strategy())
    solver.iterate(150)
    sigma = solver.average_strategy()
    late = exploitability(leduc, sigma)
    assert late < early
    assert late < 0.015  # chips per hand, against antes of 1
    assert expected_value(leduc, sigma) == pytest.approx(LEDUC_VALUE, abs=0.003)


def test_inconsistent_infosets_are_rejected():
    class Broken(KuhnPoker):
        def actions(self, state):
            return ("p", "b") if state[0][0] != 2 else ("b", "p")  # same infoset key, different order

        def infoset(self, state):
            return state[1]

    with pytest.raises(ValueError):
        GameTree.build(Broken())


# --- hold'em street solver -------------------------------------------------------

import numpy as np

from pokerlab.engine.cards import parse_cards
from pokerlab.solver import compiled as ck
from pokerlab.solver.postflop import ComboPayoffs, solve_spot
from pokerlab.solver.preflop import CLASSES, PUSH_FOLD_SIZING, solve_preflop
from pokerlab.solver.ranges import NUM_COMBOS, card_mask, combo_index, equity_matrices
from pokerlab.solver.street import LEAF, MatrixPayoffs, Sizing, StreetSolver, build_street

COMBO_COUNTS = np.array([6 if len(c) == 2 else 4 if c[2] == "s" else 12 for c in CLASSES])


def test_street_tree_closing_rules():
    tree = build_street(100, (0, 0), (1000, 1000), 0, Sizing(bets=(0.5,), raises=(), max_raises=1, all_in=False), 10)
    check_check = tree.child(tree.child(0, "check"), "check")
    assert tree.nodes[check_check].kind == LEAF
    bet_call = tree.child(tree.child(0, "bet:50"), "call")
    assert tree.nodes[bet_call].kind == LEAF and tree.nodes[bet_call].bets == (50, 50)
    preflop = build_street(0, (50, 100), (9950, 9900), 0, Sizing(preflop=True), 100)
    limp = preflop.child(0, "call")
    assert preflop.nodes[limp].kind != LEAF  # the big blind still has the option
    assert preflop.nodes[preflop.child(limp, "check")].kind == LEAF


def test_river_solver_matches_the_textbook_bluffing_spot():
    # Out of position holds only bluff-catchers and has checked; in position holds
    # half nuts, half air and may bet the pot. Theory: bet all nuts, bluff half the
    # air (one bluff per two value bets) and call half the time.
    tree = build_street(10, (0, 0), (100, 100), 1, Sizing(bets=(1.0,), raises=(), max_raises=1, all_in=False), 1,
                        acted=(True, False))
    solver = StreetSolver(tree, (np.array([1.0]), np.array([0.5, 0.5])),
                          MatrixPayoffs(np.array([[0.0, 1.0]]), np.ones((1, 2))))
    solver.iterate(2000)
    bet = tree.nodes[0].actions.index("bet:10")
    nuts, air = solver.average_strategy(0)[bet]
    call = solver.average_strategy(tree.child(0, "bet:10"))[1][0]
    assert nuts == pytest.approx(1.0, abs=0.01)
    assert air == pytest.approx(0.5, abs=0.01)
    assert call == pytest.approx(0.5, abs=0.01)
    assert solver.exploitability() < 0.01


def test_combo_payoffs_match_explicit_matrices():
    board = parse_cards("Ks8d2h5cJh")
    idx = np.flatnonzero(card_mask(board))
    rows, cols = idx[::2], idx[1::3]
    rng = np.random.default_rng(1)
    reference = MatrixPayoffs(*equity_matrices(rows, cols, board))
    fast = ComboPayoffs(rows, cols, board)
    for p, n in ((0, len(cols)), (1, len(rows))):
        reach = rng.random(n)
        assert np.allclose(fast.mass(p, reach), reference.mass(p, reach))
        assert np.allclose(fast.equity(p, reach), reference.equity(p, reach))


def test_river_spot_converges():
    board = parse_cards("Ks8d2h5cJh")
    rng = np.random.default_rng(2)
    ranges = (rng.random(NUM_COMBOS) * (rng.random(NUM_COMBOS) < 0.3),
              rng.random(NUM_COMBOS) * (rng.random(NUM_COMBOS) < 0.3))
    solution = solve_spot(board, ranges, 100, (0, 0), (1000, 1000), 0, Sizing(), 10, iterations=20)
    early = solution.solver.exploitability_pct()
    solution.solver.iterate(130)
    late = solution.solver.exploitability_pct()
    assert late < early and late < 1.5  # percent of the pot
    probs = solution.strategy(0, int(solution.combos[0][0]))
    assert sum(probs.values()) == pytest.approx(1.0)


def test_push_fold_matches_known_equilibrium():
    # Heads-up push/fold at 10 big blinds: the small blind shoves about 58% and the
    # big blind calls about 37% (published Nash charts).
    solution = solve_preflop(10, PUSH_FOLD_SIZING, iterations=3000)
    solver = solution.solver
    root = solution.tree.nodes[0]
    shove = solver.average_strategy(0)[root.actions.index("allin")]
    call = solver.average_strategy(solution.tree.child(0, "allin"))[1]
    assert 100 * (shove * COMBO_COUNTS).sum() / 1326 == pytest.approx(58, abs=2.5)
    assert 100 * (call * COMBO_COUNTS).sum() / 1326 == pytest.approx(37, abs=2.5)
    assert solution.strategy(0, "AA")["allin"] > 0.99 and solution.strategy(0, "72o")["fold"] > 0.99
    assert solver.exploitability() / solution.big_blind < 0.001  # < 1 milli-big-blind per hand


def test_deep_preflop_solves_within_its_model():
    solution = solve_preflop(100, iterations=1000)
    assert solution.solver.exploitability() / solution.big_blind < 0.002
    reach = solution.range_after([(0, solution.tree.nodes[0].actions.index("raise:250"))], 0)
    assert reach.shape == (169,) and 0 < reach.mean() < 1


# --- turn lookahead -------------------------------------------------------------

def _turn_spot(seed=4, size=120):
    from pokerlab.solver.postflop import ComboPayoffs
    from pokerlab.solver.ranges import card_mask

    rng = np.random.default_rng(seed)
    board = (48, 33, 6, 21)
    live = np.flatnonzero(card_mask(board))
    combos = (np.sort(rng.choice(live, size, replace=False)), np.sort(rng.choice(live, size, replace=False)))
    reach = (rng.random(size) + 0.1, rng.random(size) + 0.1)
    behind = (1500.0, 1500.0)
    tree = build_street(400.0, (0.0, 0.0), behind, 0, Sizing(bets=(0.75,), raises=(), max_raises=1), 100)
    return tree, reach, ComboPayoffs(combos[0], combos[1], board), combos, board, behind


def test_lookahead_with_a_check_only_river_equals_the_equity_leaf():
    from pokerlab.solver.lookahead import LookaheadSolver

    tree, reach, payoffs, combos, board, behind = _turn_spot()
    base = StreetSolver(tree, reach, payoffs)
    base.iterate(60)
    deep = LookaheadSolver(tree, reach, payoffs, combos, board, behind,
                           river_sizing=Sizing(bets=(), raises=(), all_in=False))
    deep.iterate(60)
    for node in base.regrets:
        assert np.allclose(base.average_strategy(node), deep.average_strategy(node), atol=1e-3)
    assert np.allclose(base.expected_values(), deep.expected_values(), rtol=1e-5)


def test_lookahead_action_values_average_to_the_node_value():
    from pokerlab.solver.lookahead import LookaheadSolver

    tree, reach, payoffs, combos, board, behind = _turn_spot()
    deep = LookaheadSolver(tree, reach, payoffs, combos, board, behind)
    deep.iterate(20)
    parts = np.stack([deep._values(child, 0, reach[1], False) for child in tree.nodes[0].children])
    whole = deep._values(0, 0, reach[1], False)
    assert np.allclose((deep.average_strategy(0) * parts).sum(axis=0), whole, rtol=1e-4, atol=1e-2)


def test_lookahead_converges_and_changes_values():
    from pokerlab.solver.lookahead import LookaheadSolver

    tree, reach, payoffs, combos, board, behind = _turn_spot()
    deep = LookaheadSolver(tree, reach, payoffs, combos, board, behind)
    deep.iterate(30)
    early = deep.exploitability_pct()
    deep.iterate(120)
    assert deep.exploitability_pct() < min(early, 1.5)
    base = StreetSolver(tree, reach, payoffs)
    base.iterate(150)
    assert abs(sum(deep.expected_values()) - sum(base.expected_values())) < 1e-3 * 400  # zero-sum pot split
    assert abs(deep.expected_values()[0] - base.expected_values()[0]) > 0.5  # river play matters


# --- preflop realization per line ---------------------------------------------------

def test_per_line_realization_reduces_to_the_constant_model():
    from pokerlab.solver.preflop import leaf_paths, leaf_signature, solve_preflop

    plain = solve_preflop(40, iterations=200)
    lines = {leaf_signature(plain.tree, path): 0.9 for _, path in leaf_paths(plain.tree)}
    assert "raise:250,call" in lines
    same = solve_preflop(40, iterations=200, lines=lines)
    for node in plain.solver.regrets:
        assert np.allclose(plain.solver.average_strategy(node), same.solver.average_strategy(node))
    shifted = solve_preflop(40, iterations=200, lines={"raise:250,call": 0.6})
    open_node = plain.tree.nodes[0]
    raise_idx = open_node.actions.index("raise:250")
    # a worse deal for the big blind after open-call makes the small blind open more often
    assert shifted.solver.average_strategy(0)[raise_idx].mean() > plain.solver.average_strategy(0)[raise_idx].mean()


def test_realization_is_measured_for_every_flop_line():
    from pokerlab.solver.preflop import leaf_paths, solve_preflop
    from pokerlab.solver.realization import measure

    solution = solve_preflop(30, iterations=150)
    measured = measure(solution, flops=1, iterations=15, samples=6)
    assert len(measured) >= len(leaf_paths(solution.tree)) - 2  # lines nobody plays may be skipped
    for r, weight in measured.values():
        assert 0.3 < r < 2.0 and weight > 0


def test_per_class_realization_model_and_calibration():
    from pokerlab.solver.preflop import CLASSES, solve_preflop
    from pokerlab.solver.realization import consistent_class_realization, model_shares

    ones = np.ones(len(CLASSES))
    share_sb, share_bb, eq_sb, eq_bb = model_shares(ones, ones, ones, ones)
    assert np.allclose(share_sb, eq_sb) and np.allclose(share_bb, eq_bb)  # factors of 1 = raw equity
    result = consistent_class_realization(30, rounds=2, flops=1, preflop_iterations=150, log=lambda *_: None)
    assert result["classes"] and len(result["class_errors"]) == 2
    line, model = next(iter(result["classes"].items()))
    assert len(model["sb"]) == len(model["bb"]) == len(CLASSES)
    solution = solve_preflop(30, iterations=150, lines=result["classes"])  # the factors plug back in
    assert np.isfinite(solution.solver.exploitability())


# --- compiled kernels --------------------------------------------------------------

def test_compiled_strengths_order_hands_like_the_engine_evaluator():
    from pokerlab.engine.cards import evaluate
    from pokerlab.solver.ranges import COMBOS, _strengths

    rng = np.random.default_rng(3)
    for _ in range(40):
        board = tuple(int(c) for c in rng.choice(52, 5, replace=False))
        fast = _strengths(np.arange(len(COMBOS)), board)
        live = np.flatnonzero(fast >= 0)
        assert all(fast[i] == -1 for i, c in enumerate(COMBOS) if set(c) & set(board))
        slow = np.array([evaluate((*COMBOS[i], *board)) for i in live])
        assert np.array_equal(np.unique(fast[live], return_inverse=True)[1], np.unique(slow, return_inverse=True)[1])


def test_compiled_traversal_matches_the_recursive_reference():
    tree, reach, payoffs, *_ = _turn_spot(size=60)
    fast, slow = StreetSolver(tree, reach, payoffs), StreetSolver(tree, reach, payoffs)
    lock = np.zeros((2, 60))
    lock[1] = 1.0
    node = next(i for i, n in enumerate(tree.nodes) if n.kind == "decision" and n.player == 1 and len(n.actions) == 2)
    for s in (fast, slow):
        s.locks[node] = (0.4, lock)
    slow._traverse = lambda p: slow._cfr(0, p, slow.ranges[p], slow.ranges[1 - p])
    fast.iterate(5)
    slow.iterate(5)
    for i in fast.regrets:
        assert np.allclose(fast.regrets[i], slow.regrets[i], atol=1e-2)
        assert np.allclose(fast.average_strategy(i), slow.average_strategy(i), atol=1e-3)


# --- learned flop leaf values --------------------------------------------------------

def _random_leaf_model(scale=0.3):
    from pokerlab.solver.leafmodel import FEATURES, LeafModel

    rng, h = np.random.default_rng(0), 6
    return LeafModel([scale * rng.normal(size=s) for s in ((len(FEATURES), h), (h,), (h, h), (h,), (h,), (1,))])


def test_compiled_leaf_network_matches_the_plain_model():
    from pokerlab.solver.leafmodel import _spread, leaf_features

    rng, model = np.random.default_rng(1), _random_leaf_model()
    equity = [rng.random((30, 4)), rng.random((20, 4))]
    weight = [rng.random((30, 4)), rng.random((20, 4))]
    static, spr = rng.random((3, 30)), np.array([0.5, 1.0, 4.0, 13.0])
    plain = model(leaf_features(equity, weight, static, 0, spr))
    mean, spread = _spread(equity[0], weight[0])
    fast = model.gains(equity[0], model.static_part(static, 0), mean, spread, _spread(equity[1], weight[1])[1], spr)
    assert np.allclose(plain, fast, atol=1e-5)


def test_flop_solve_with_a_leaf_model_splits_the_pot_and_converges():
    from pokerlab.solver.postflop import solve_spot

    rng = np.random.default_rng(2)
    ranges = tuple(np.where(rng.random(1326) < 0.2, rng.random(1326), 0.0) for _ in range(2))
    args = ((3, 17, 30), ranges, 600.0, (0.0, 0.0), (3000.0, 3000.0), 0, Sizing(), 100.0)
    plain = solve_spot(*args, iterations=60, samples=10).solver
    solver = solve_spot(*args, iterations=60, samples=10, leaf_model=_random_leaf_model()).solver
    assert np.isclose(sum(solver.expected_values()), 600.0, rtol=1e-6)
    assert solver.exploitability_pct() < 5
    assert abs(solver.expected_values()[0] - plain.expected_values()[0]) > 0.5


def test_realization_with_flops_played_out():
    from pokerlab.solver.realization import measure_ranges
    import random

    everyone = np.ones(169)
    m = measure_ranges(everyone, everyone, 6.0, 97.0, 1.0, random.Random(3), flops=2, deep=(4, 1, 12))
    oop, ip = (np.average(np.nan_to_num(m[k], nan=1.0), weights=m[k + "_weight"]) for k in ("oop", "ip"))
    assert 0.6 < oop < ip < 1.6  # acting last is worth something


def test_realization_interpolates_between_measured_depths():
    from pokerlab.solver.preflop import measured_realization

    low, mid, high = (measured_realization(s) for s in (100, 140, 200))
    line = "raise:250,call"
    a, m, b = (np.array(x[line]["bb"]) for x in (low, mid, high))
    assert np.all(m >= np.minimum(a, b) - 1e-9) and np.all(m <= np.maximum(a, b) + 1e-9)
    assert measured_realization(1000) is None
    assert measured_realization(8) is None and set(measured_realization(12)) >= {"call,check", line}
    assert measured_realization(10, alike=6) == measured_realization(15)  # at 10bb no raise was measured


def test_tiny_sums_count_as_nothing():
    """Products of small chances can end near 1e-40: more than zero, but dividing by it may fail."""
    source = np.array([[1e-41, 3.0, 0.0], [2e-41, 1.0, -1.0]], np.float32)
    sigma = np.empty_like(source)
    ck._normalize(source, 0, 2, 3, sigma)
    assert sigma.T.tolist() == [[0.5, 0.5], [0.75, 0.25], [0.5, 0.5]]


# --- deep flop solving -------------------------------------------------------------

def _flop_spot(size=40, seed=5):
    rng = np.random.default_rng(seed)
    board = (48, 33, 6)
    live = np.flatnonzero(card_mask(board))
    combos = tuple(np.sort(rng.choice(live, size, replace=False)) for _ in range(2))
    reach = tuple(rng.random(size) + 0.1 for _ in range(2))
    tree = build_street(600.0, (0.0, 0.0), (2400.0, 2400.0), 0, Sizing(bets=(0.65,), raises=(1.0,), max_raises=2), 100)
    return tree, reach, combos, board, (2400.0, 2400.0)


def test_a_deep_flop_that_checks_down_equals_equity():
    from pokerlab.solver.deepflop import DeepFlopSolver

    tree, reach, combos, board, stacks = _flop_spot(24)
    exact = StreetSolver(tree, reach, ComboPayoffs(combos[0], combos[1], board, 2000))
    exact.iterate(40)
    checks = Sizing(bets=(), raises=(), all_in=False)
    deep = DeepFlopSolver(tree, reach, ComboPayoffs(combos[0], combos[1], board, 2000), combos, board, stacks,
                          turns=49, rivers=48, turn_sizing=checks, river_sizing=checks)
    deep.iterate(40)
    assert len(deep.turns) == 49
    for node in exact.regrets:
        assert np.allclose(exact.average_strategy(node), deep.average_strategy(node), atol=0.02)
    assert np.allclose(exact.expected_values(), deep.expected_values(), atol=0.5)


def test_deep_flops_split_the_pot_and_converge():
    from pokerlab.solver.deepflop import DeepFlopSolver

    tree, reach, combos, board, stacks = _flop_spot()
    deep = DeepFlopSolver(tree, reach, ComboPayoffs(combos[0], combos[1], board, 200), combos, board, stacks, 8, 3)
    deep.iterate(25)
    early = deep.exploitability_pct()
    deep.iterate(75)
    assert 0 <= deep.exploitability_pct() < min(early, 2.0)
    assert sum(deep.expected_values()) == pytest.approx(600, rel=0.03)  # sampled cards treat the two hands a bit apart
    parts = np.stack([deep._values(child, 0, reach[1], False) for child in tree.nodes[0].children])
    assert np.allclose((deep.average_strategy(0) * parts).sum(axis=0), deep._values(0, 0, reach[1], False), rtol=1e-3, atol=0.1)


def test_a_flop_expects_a_shove_on_the_turn_and_a_raise_on_the_river():
    from pokerlab.solver.deepflop import DeepFlopSolver

    _, reach, combos, board, _ = _flop_spot()
    for behind, shoves in ((1500.0, True), (2400.0, False)):  # the pot is 600: 2.5 and 4 pots behind
        tree = build_street(600.0, (0.0, 0.0), (behind, behind), 0, Sizing(bets=(0.65,), raises=(), max_raises=1, all_in=False), 100)
        deep = DeepFlopSolver(tree, reach, ComboPayoffs(combos[0], combos[1], board, 50), combos, board, (behind, behind), 2, 1)
        turn = deep.after[0]
        checked = next(i for i, leaf in enumerate(deep.leaves) if not any(tree.nodes[leaf].bets))
        root = turn.flat.roots[checked]
        most = max(turn.flat.bets[c, 0] for c in turn.flat.children[turn.flat.start[root]:][:turn.flat.n_act[root]])
        assert (most == pytest.approx(behind)) == shoves
        assert turn.sub.n_act.max() == 3  # a river bet is folded, called or raised


@pytest.mark.parametrize("turns, rivers", [(49, 2), (49, 5)])
def test_a_few_rivers_put_right_check_down_to_exact_equity(turns, rivers):
    from pokerlab.solver.deepflop import DeepFlopSolver
    from pokerlab.solver.lookahead import LookaheadSolver

    checks = Sizing(bets=(), raises=(), all_in=False)
    tree, reach, combos, board, stacks = _flop_spot(24)
    pays = ComboPayoffs(combos[0], combos[1], board, 2000)
    every, few, plain = (DeepFlopSolver(tree, reach, pays, combos, board, stacks, turns, n, checks, checks, even=even)
                         for n, even in ((48, False), (rivers, True), (rivers, False)))
    for solver in (every, few, plain):
        solver.iterate(20)
    assert np.allclose(every.expected_values(), few.expected_values(), atol=0.1)
    assert not np.allclose(every.expected_values(), plain.expected_values(), atol=0.5)
    tree, reach, payoffs, combos, board, behind = _turn_spot()
    every, few = (LookaheadSolver(tree, reach, payoffs, combos, board, behind, checks, n, even=True) for n in (None, rivers))
    for solver in (every, few):
        solver.iterate(20)
    assert every.adjust is None and np.allclose(every.expected_values(), few.expected_values(), atol=0.05)


@pytest.mark.parametrize("planned", [None, 60])
def test_the_average_is_weighted_as_the_schedule_says(planned):
    from pokerlab.solver.safe import _weight

    tree, reach, payoffs, *_ = _turn_spot()
    solver = StreetSolver(tree, reach, payoffs)
    solver.planned = planned
    solver.iterate(60)
    assert np.allclose(solver.strategy_sum[0].sum(axis=0), reach[0] * _weight(solver, 0, 60))
    early = solver.exploitability_pct()
    solver.iterate(60)  # going on past the plan, as ``safe.lean`` does
    assert solver.exploitability_pct() < early < 1.0


def test_a_planned_flop_solve_ends_closer_to_settled():
    board = tuple(parse_cards("Kd8h4c"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.15, 1.0, 0.0) * card_mask(board) for s in (1, 2))
    left = [solve_spot(board, ranges, 1000.0, (0.0, 0.0), (4000.0, 4000.0), 0, Sizing(), 100.0, iterations=60, samples=100, deep=(6, 2),
                       planned=planned).solver.exploitability_pct() for planned in (False, True)]
    assert left[1] < left[0]


def test_threads_do_not_change_a_deep_flop():
    from pokerlab.solver.cores import use_threads
    from pokerlab.solver.deepflop import DeepFlopSolver

    tree, reach, combos, board, stacks = _flop_spot()
    solvers = []
    try:
        for threads in (3, 1):
            use_threads(threads)
            payoffs = ComboPayoffs(combos[0], combos[1], board, 200)
            solvers.append(DeepFlopSolver(tree, reach, payoffs, combos, board, stacks, 6, 2))
            solvers[-1].iterate(8)
    finally:
        use_threads(1)
    for node in solvers[0].regrets:
        assert np.array_equal(solvers[0].regrets[node], solvers[1].regrets[node])


def test_river_trees_give_the_same_numbers_in_any_groups(monkeypatch):
    from pokerlab.solver import cores, lookahead
    from pokerlab.solver.deepflop import DeepFlopSolver

    tree, reach, combos, board, stacks = _flop_spot()
    turn, turn_reach, payoffs, turn_combos, turn_board, behind = _turn_spot()
    flops, turns = [], []
    for group in (1000, 8, 3, 1):
        monkeypatch.setattr(lookahead, "GROUP", group)
        cores.scratch(1)[:] = np.nan  # nothing may depend on what the work memory held before
        flops.append(DeepFlopSolver(tree, reach, ComboPayoffs(combos[0], combos[1], board, 200), combos, board, stacks, 3, 2))
        turns.append(lookahead.LookaheadSolver(turn, turn_reach, payoffs, turn_combos, turn_board, behind, river_cards=5))
        for solver in (flops[-1], turns[-1]):
            solver.iterate(5)
    for solvers in (flops, turns):
        worth = [s.best_response_values() for s in solvers]
        for s, w in zip(solvers[1:], worth[1:]):
            assert np.array_equal(w, worth[0])
            assert all(np.array_equal(s.regrets[node], solvers[0].regrets[node]) for node in s.regrets)


def test_threads_do_not_change_a_turn():
    from pokerlab.solver.cores import use_threads
    from pokerlab.solver.lookahead import LookaheadSolver

    tree, reach, payoffs, combos, board, behind = _turn_spot()
    solvers = []
    try:
        for threads in (2, 3, 1):
            use_threads(threads)
            solvers.append(LookaheadSolver(tree, reach, payoffs, combos, board, behind))
            solvers[-1].iterate(6)
            assert solvers[-1].best_response_values() is not None
    finally:
        use_threads(1)
    two, three, one = solvers
    for node in one.regrets:
        assert np.array_equal(two.regrets[node], three.regrets[node])  # the number of cores never matters
        assert np.allclose(two.regrets[node], one.regrets[node], rtol=1e-4, atol=1e-2)  # adding up in parts: last digits
    assert np.allclose(two.best_response_values(), one.best_response_values(), rtol=1e-6)


def test_sampled_turns_look_like_the_deck():
    from pokerlab.solver.deepflop import turn_sample

    board = tuple(parse_cards("AhKh2c"))
    cards = turn_sample(board, 12)
    assert cards == turn_sample(board, 12) and len(set(cards)) == 12 and not set(cards) & set(board)
    assert abs(np.bincount(np.array(cards) & 3, minlength=4) - 3).max() <= 1
    assert np.bincount(np.array(cards) >> 2).max() <= 2
    assert len(turn_sample(board, 60)) == 49


def test_the_hand_we_hold_is_always_solved():
    board = tuple(parse_cards("Kd8h4c2s9s"))
    nuts, air = combo_index(parse_cards("KsKh")), combo_index(parse_cards("7h6d"))
    rng = np.random.default_rng(0)
    ours = np.where(rng.random(NUM_COMBOS) < 0.1, 1.0, 0.0) * card_mask(board)
    ours[[nuts, air]] = 0.001, 0
    args = (board, (ours, ours + 0.5 * card_mask(board)), 600.0, (0.0, 300.0), (2700.0, 2400.0), 0, Sizing(), 100.0)
    for hand in (nuts, air):
        kept = solve_spot(*args, iterations=60, min_weight=0.02, keep=(0, hand))
        assert hand in kept.combos[0]
        assert kept.strategy(0, hand)["fold"] == pytest.approx(float(hand == air), abs=0.1)
        assert hand not in solve_spot(*args, iterations=1, min_weight=0.02).combos[0]


def test_many_unlikely_hands_are_not_left_out():
    """A few likely hands and hundreds of unlikely ones that are most of the range together."""
    board = tuple(parse_cards("Kd8h4c2s"))
    live = card_mask(board).astype(float)
    strong = np.zeros(NUM_COMBOS)
    strong[[combo_index(parse_cards(c)) for c in ("KsKh", "8s8c", "4s4h")]] = 1.0
    theirs = np.maximum(strong, 0.01 * live)
    spot = solve_spot(board, (live, theirs), 600.0, (0.0, 0.0), (900.0, 900.0), 0, Sizing(), 100.0, iterations=1, drop=0.03)
    assert theirs[spot.combos[1]].sum() >= 0.97 * theirs.sum()
    assert len(spot.combos[1]) > 0.9 * live.sum()
    few = np.maximum(strong, 1e-5 * live)  # here they are next to nothing
    spot = solve_spot(board, (live, few), 600.0, (0.0, 0.0), (900.0, 900.0), 0, Sizing(), 100.0, iterations=1, drop=0.03)
    assert len(spot.combos[1]) == 3


def test_solve_spot_can_play_flops_out():
    board = tuple(parse_cards("Kd8h4c"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.06, 1.0, 0.004) for s in (1, 2))
    spot = solve_spot(board, ranges, 600.0, (0.0, 0.0), (2700.0, 2700.0), 0, Sizing(max_raises=2), 100.0, iterations=10,
                      min_weight=0.02, deep=(6, 2), others=True)
    assert max(len(c) for c in spot.combos) < 120  # the unlikely hands are left out of the solve ...
    full = spot.full_strategy(0)
    rare = np.setdiff1d(np.flatnonzero(card_mask(board)), spot.combos[0])
    assert np.allclose(full[:, rare].sum(axis=0), 1)  # ... but stay in the range
    assert np.allclose(full.sum(axis=0), 1)


def test_a_raise_of_another_size_is_solved_with_what_came_before_kept():
    from pokerlab.solver.preflop import resolve_size, with_size

    base = solve_preflop(100, iterations=150)
    root = base.tree.nodes[0]
    raised = next(i for i, a in enumerate(root.actions) if a.startswith("raise"))
    facing = root.children[raised]
    assert with_size(base, [(0, raised)], facing, 760) is None  # as good as the solved 750
    sizing = with_size(base, [(0, raised)], facing, 1220)
    assert sizing.preflop_raises == ((2.5,), (5.0,), (2.3,))
    solution = resolve_size(base, [(0, raised)], sizing, 150)
    assert "raise:1250" in solution.tree.nodes[facing].actions
    np.testing.assert_allclose(solution.solver.average_strategy(0), base.solver.average_strategy(0))
    limp = root.actions.index("call")
    assert with_size(base, [(0, limp)], root.children[limp], 300).limp_raises == (3.0,)


def test_hands_that_should_not_be_there_find_nothing_on_the_river():
    """After a turn that goes check, check, hands that should have bet are missing from the expected range. Solved without
    them, the river pays some of them more than the turn solution did; with the gate it hardly does."""
    from pokerlab.solver.gate import GatedSolver, river_gate

    board = tuple(parse_cards("Kd8h4c2s"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.35, 1.0, 0.0) * card_mask(board) for s in (1, 2))
    stacks = (6000.0, 6000.0)
    # A turn solve that expects no raise on the river leaves plenty to find there: this is about the gate.
    turn = solve_spot(board, ranges, 1000.0, (0.0, 0.0), stacks, 0, Sizing(), 100.0, iterations=80, lookahead=True, river_cards=3,
                      river_sizing=Sizing(bets=(0.75,), raises=(), max_raises=1, all_in=False))
    checked = turn.tree.child(0, "check")
    leaf, card = turn.tree.child(checked, "check"), int(turn.solver.cards[0])
    after = tuple(r * turn.full_strategy(n)[0] for r, n in zip(ranges, (0, checked)))
    gate = river_gate(turn, leaf, 1, turn.given[1], card)
    assert river_gate(turn, checked, 1, turn.given[1], card) is None and gate.extra[ranges[1] == 0].max() == 0

    def solved(gate):
        return solve_spot((*board, card), after, 1000.0, (0.0, 0.0), stacks, 0, Sizing(), 100.0, iterations=300, gate=gate)

    every = np.flatnonzero(ranges[1] * card_mask((*board, card)))
    paid = {}
    for name, spot in (("trusting", solved(None)), ("gated", solved(gate))):
        ours, weights = spot.combos[0], spot.solver.ranges[0]
        judge = StreetSolver(spot.tree, (weights, np.ones(len(every))), ComboPayoffs(ours, every, (*board, card)))
        judge.locks.update({i: (1.0, spot.solver.average_strategy(i)) for i, n in enumerate(spot.tree.nodes)
                            if n.kind == "decision" and n.player == 0})
        value = judge._values(0, 1, weights, True)
        faced = judge.payoffs.mass(1, weights)
        promised, before, now = gate.worth(ours, weights, every), ranges[1][every], after[1][every]
        paid[name] = (np.maximum(value - promised, 0) @ before / (faced @ before), (value - promised) @ now / (faced @ now))
    assert isinstance(solved(gate).solver, GatedSolver)
    # Chips a hand finds beyond what the turn solution gave it, by the whole range and by the hands we expect; the pot is 1000.
    assert paid["trusting"][0] > 60 and paid["gated"][0] < 0.5 * paid["trusting"][0]
    assert paid["gated"][1] < 0  # those get no more than they were promised


def _flop_with_rivers_put_right(board, ranges, turns):
    from pokerlab.solver.deepflop import DeepFlopSolver
    from pokerlab.solver.postflop import SpotSolution

    combos, stacks = tuple(np.flatnonzero(r) for r in ranges), (4000.0, 4000.0)
    tree = build_street(1000.0, (0.0, 0.0), stacks, 0, Sizing(), 100.0)
    solver = DeepFlopSolver(tree, tuple(r[c] for r, c in zip(ranges, combos)), ComboPayoffs(*combos, board, 100), combos, board, stacks,
                            turns, 2, even=True)
    solver.iterate(60)
    return SpotSolution(solver, combos, board, stacks, True, ranges)


def test_the_gate_on_the_turn_pays_what_the_flop_solution_did():
    from pokerlab.solver.gate import turn_gate

    board = tuple(parse_cards("Kd8h4c"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.1, 1.0, 0.0) * card_mask(board) for s in (1, 2))
    flop = _flop_with_rivers_put_right(board, ranges, 3)
    solver, unseen = flop.solver, next(c for c in range(52) if c not in board and c not in flop.solver.turns)
    for player in (0, 1):
        for leaf in solver.leaves[:4]:
            reach, theirs = solver.average_reach(1 - player)[leaf], flop.combos[player]
            total = -flop.tree.nodes[leaf].bets[player] * solver.payoffs.mass(player, reach)
            for at, card in enumerate(solver.turns):
                alive = [t.alive[1 - player] > 0 for t in solver.after][at]
                gate = turn_gate(flop, leaf, player, ranges[player], card)
                on = card_mask((*board, card))[theirs]
                worth = np.zeros(len(theirs))
                worth[on] = gate.worth(flop.combos[1 - player][alive], reach[alive], theirs[on])
                total += worth * solver.weight[player]
            assert np.allclose(total, solver._values(leaf, player, reach, True), rtol=1e-3, atol=0.5)
            assert turn_gate(flop, leaf, player, ranges[player], unseen) is None
    assert turn_gate(flop, 0, 0, ranges[0], solver.turns[0]) is None  # not an end of the flop


def test_hands_that_should_not_be_there_find_less_on_the_turn():
    from pokerlab.solver.gate import GatedTurn, turn_gate
    from pokerlab.solver.lookahead import LookaheadSolver

    board = tuple(parse_cards("Kd8h4c"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.25, 1.0, 0.0) * card_mask(board) for s in (1, 2))
    flop = _flop_with_rivers_put_right(board, ranges, 4)
    checked = flop.tree.child(0, "check")
    leaf, card = flop.tree.child(checked, "check"), flop.solver.turns[0]
    now = (*board, card)
    after = tuple(r * flop.full_strategy(n)[0] * card_mask(now) for r, n in zip(ranges, (0, checked)))
    gate = turn_gate(flop, leaf, 1, flop.given[1], card)
    every, found = np.flatnonzero(ranges[1] * card_mask(now)), {}
    for name, use in (("trusting", None), ("gated", gate)):
        spot = solve_spot(now, after, 1000.0, (0.0, 0.0), (4000.0, 4000.0), 0, Sizing(), 100.0, iterations=100, lookahead=True, river_cards=6, gate=use)
        ours, weights = spot.combos[0], spot.solver.ranges[0]
        assert isinstance(spot.solver, GatedTurn) == (use is not None)
        judge = LookaheadSolver(spot.tree, (weights, np.ones(len(every))), ComboPayoffs(ours, every, now, 48), (ours, every), now, (4000.0, 4000.0), river_cards=6)
        for i, n in enumerate(spot.tree.nodes):
            if n.kind == "decision" and n.player == 0:
                judge.strategy_sum[i][:] = spot.solver.average_strategy(i)
        judge._sub_sums = (spot.solver._sub_sums[0], judge._sub_sums[1])
        value, promised = judge._values(0, 1, weights, True), gate.worth(ours, weights, every)
        before = ranges[1][every]
        found[name] = np.maximum(value - promised, 0) @ before / (judge.payoffs.mass(1, weights) @ before)
    assert found["gated"] < 0.6 * found["trusting"]


def test_the_gate_in_the_middle_of_a_turn_pays_what_the_turn_solution_did():
    from pokerlab.solver.gate import turn_gate

    board = tuple(parse_cards("Kd8h4c2s"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.1, 1.0, 0.0) * card_mask(board) for s in (1, 2))
    args = (1000.0, (0.0, 0.0), (4000.0, 4000.0), 0, Sizing(), 100.0)
    turn = solve_spot(board, ranges, *args, iterations=30, lookahead=True, river_cards=5, river_sizing=Sizing(bets=(0.5, 1.0)))
    solver, checked = turn.solver, turn.tree.child(0, "check")
    for player, node in ((0, checked), (1, 0), (1, checked), (0, turn.tree.nodes[0].children[-1])):
        reach = solver.average_reach(1 - player)[node]
        paid = turn_gate(turn, node, player, ranges[player]).worth(turn.combos[1 - player], reach, turn.combos[player])
        assert np.allclose(paid, solver._values(node, player, reach, True), rtol=1e-3, atol=0.5)
    # A hand of ours that the solution left out plays like the average one: it must not break anything.
    more = np.flatnonzero(card_mask(board))
    paid = turn_gate(turn, checked, 1, ranges[1]).worth(more, np.ones(len(more)), turn.combos[1])
    assert np.isfinite(paid).all()
    flat = solve_spot(board, ranges, *args, iterations=5)
    assert turn_gate(flat, 0, 1, ranges[1]) is None  # it did not play the river out


def test_a_gate_nobody_or_everybody_takes():
    from pokerlab.solver.gate import Gate

    board = tuple(parse_cards("Kd8h4c2s9s"))
    ranges = tuple(np.where(np.random.default_rng(s).random(NUM_COMBOS) < 0.2, 1.0, 0.0) * card_mask(board) for s in (3, 4))
    args = (1000.0, (0.0, 0.0), (3000.0, 3000.0), 0, Sizing(), 100.0)
    solve = lambda theirs, gate=None: solve_spot(board, (ranges[0], theirs), *args, iterations=200, gate=gate)
    # Leaving pays more than any river, so only the expected hands play; or nothing, so all of them do.
    nobody = solve(ranges[1], Gate(1, ranges[1][::-1] * card_mask(board), lambda ours, w, theirs: np.full(len(theirs), 1e12)))
    plain, extra = solve(ranges[1]), ranges[1] * 0.5
    everybody = solve(ranges[1], Gate(1, extra, lambda ours, w, theirs: np.full(len(theirs), -1e12)))
    value = lambda spot: spot.solver.expected_values()[0]
    assert nobody.solver.come[nobody.solver.extra > 0].max() < 0.01 and everybody.solver.come.min() > 0.99
    assert value(nobody) == pytest.approx(value(plain), abs=5) and value(everybody) == pytest.approx(value(plain), abs=5)


def test_all_in_only_up_to_so_many_pots():
    menu = Sizing(bets=(0.75,), raises=(1.0,), max_raises=2, all_in_most=3.0)

    def offered(behind):
        tree = build_street(1000.0, (0.0, 0.0), (behind, behind), 0, menu, 100.0)
        bet = next(i for i, a in enumerate(tree.nodes[0].actions) if a.startswith("bet"))
        answer = tree.nodes[tree.nodes[0].children[bet]]
        return "allin" in tree.nodes[0].actions, "allin" in answer.actions

    assert offered(3000.0) == (True, True)  # three pots; the raise all-in is 2250 into 2500
    assert offered(3100.0) == (False, True)
    assert offered(8300.0) == (False, False)  # 7550 more into 2500 is over three pots
    shallow = build_street(1000.0, (0.0, 0.0), (800.0, 800.0), 0, Sizing(bets=(0.75,), all_in=False, all_in_most=0.1), 100.0)
    assert "allin" in shallow.nodes[0].actions  # the only size became an all-in
