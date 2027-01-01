"""Reads before the flop with three to six players (``solver.reads`` and ``AdaptiveStrategy.preflop_read``)."""

import numpy as np
import pytest

from pokerlab.history.profiles import PlayerProfile
from pokerlab.simulation.batch import run_batch
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.solver.preflop import CLASSES, class_combos
from pokerlab.solver.reads import Read, ReadSolver, answer, moved
from pokerlab.solver.resolve import Hand
from pokerlab.strategies.adaptive import BEFORE_FLOP, AdaptiveStrategy

COMBOS = np.array([len(class_combos()[c]) for c in CLASSES], float)
ANY = np.ones((6, 169))
UTG, HJ, CO, BTN, SB, BB = range(6)
FULL = (100.0,) * 6
WILD, TIGHT, LOOSE = Read(0.8, 0.9), Read(-0.8, -0.6), Read(1.8, -1.0)


def folds(*places):
    return tuple((p, "fold", 0.0) for p in places)


STEAL = Hand(FULL, (*folds(UTG, HJ, CO), (BTN, "raise", 2.5), *folds(SB)), 3)  # the big blind's turn
REPLY = Hand(FULL, (*folds(UTG, HJ), (CO, "raise", 2.5), (BTN, "raise", 7.5), *folds(SB, BB)), 2)  # the opener's


def often(plan, action, hands=COMBOS):
    return float(plan.strategy[plan.actions.index(action)] @ hands / hands.sum())


def test_without_a_read_nothing_changes():
    plain, own = answer(STEAL, ANY, {}, 0.1), answer(STEAL, ANY, {BB: WILD}, 0.1)  # what we know of ourselves is no read
    assert plain.trust == own.trust == 0 and np.array_equal(plain.plan.strategy, own.plan.strategy)
    small = answer(STEAL, ANY, {BTN: Read(0.05, 0.0)}, 0.1)
    assert abs(often(small.plan, "fold") - often(plain.plan, "fold")) < 0.02


def test_a_wild_raiser_is_folded_to_less_and_a_tight_one_not():
    plain, wild, tight = (often(answer(STEAL, ANY, r, 0.1).plan, "fold") for r in ({}, {BTN: WILD}, {BTN: TIGHT}))
    assert wild < plain - 0.05 and tight > plain - 0.02


def test_a_read_moves_how_often_a_player_does_things_not_which_hands_it_prefers():
    solver = ReadSolver(STEAL, ANY)
    solver.iterate(200)
    base = solver.strategy()
    new, opens = moved(solver, base, BTN, WILD), solver.row[0] + solver.nodes[0].actions.index("raise")
    assert COMBOS @ new[opens] > 1.3 * (COMBOS @ base[opens])
    assert new[opens][CLASSES.index("AA")] > 0.99 and new[opens][CLASSES.index("72o")] < 0.5
    others = solver.owner != BTN
    assert np.array_equal(new[others], base[others])


@pytest.mark.parametrize("hand, who", [(STEAL, BTN), (REPLY, BTN)])
def test_who_knows_our_play_wins_at_most_the_limit_more(hand, who):
    ours = np.where(np.arange(169) % 3 > 0, 1.0, 0.0) if hand is REPLY else None  # what we opened, whatever the solver would have
    for read in (WILD, LOOSE):
        for limit in (0.02, 0.2):
            got = answer(hand, ANY, {who: read}, limit, ours)
            assert got.trust > 0 and got.gain > 0 and got.risk <= limit * 1.001
    small, big = (answer(hand, ANY, {who: WILD}, x, ours).gain for x in (0.02, 0.2))
    assert small < big


def test_a_read_moves_the_play_we_have_and_does_not_replace_it():
    model = answer(STEAL, ANY, {}, 0.1).plan
    tight = {"fold": np.where(np.arange(169) % 2, 1.0, 0.3), "call": np.where(np.arange(169) % 2, 0.0, 0.5), "raise": np.where(np.arange(169) % 2, 0.0, 0.2)}
    folded = COMBOS @ tight["fold"] / COMBOS.sum()
    assert folded > often(model, "fold") + 0.2  # far from what the model would do
    slight = answer(STEAL, ANY, {BTN: Read(0.0, 0.05)}, 0.1, usual=tight)
    assert abs(often(slight.plan, "fold") - folded) < 0.02
    wild = answer(STEAL, ANY, {BTN: WILD}, 0.1, usual=tight)
    assert wild.trust > 0 and wild.gain > 0 and wild.risk <= 0.1001
    assert folded - 0.3 < often(wild.plan, "fold") < folded - 0.02
    assert np.allclose(wild.plan.strategy.sum(axis=0), 1)
    assert np.array_equal(answer(STEAL, ANY, {}, 0.1, usual=tight).plan.strategy, model.strategy)  # no read: the caller plays its own


def test_a_read_can_differ_by_the_kind_of_spot():
    solver = ReadSolver(REPLY, ANY)
    solver.iterate(200)
    base = solver.strategy()
    timid = moved(solver, base, CO, Read((0.0, 0.0, -1.5), 0.0))  # folds more, but only once its own raise is raised
    first, last = 0, solver.path[-1]  # the opener's two decisions
    assert solver.player[first] == solver.player[last] == CO
    rate = lambda sigma, node: COMBOS @ (sigma[solver.row[node] + solver.nodes[node].actions.index("fold")] * solver.reach_of(sigma, CO)[node]) / (COMBOS @ solver.reach_of(sigma, CO)[node])
    assert abs(rate(timid, first) - rate(base, first)) < 0.01 and rate(timid, last) > rate(base, last) + 0.2
    assert not Read(0.0, 0.0) and Read((0.0, 0.0, 0.5), 0.0) and Read(0.0, 0.25)
    evenly, thrice = (moved(solver, base, CO, Read(x, y)) for x, y in ((0.5, 0.75), ((0.5,) * 3, (0.75,) * 3)))
    assert np.array_equal(evenly, thrice)


def record(hands=400, players=6, loose=0.0, wild=0.0):
    """A player's record in which everything happens as often as for balanced ones, moved by these distances."""
    p, move = PlayerProfile("seat1", hands=hands), lambda x, d: 1 / (1 + np.exp(-(np.log(x / (1 - x)) + d)))
    for bucket in ("middle", "late"):
        n, (fold, up) = hands // 5, BEFORE_FLOP[players][bucket]
        p.rfi_opportunities[bucket], p.rfi[bucket] = n, round(n * move(up, wild))
        p.open_limps[bucket] = n - p.rfi[bucket] - round(n * move(fold, -loose))
    n, (fold, up) = hands // 3, BEFORE_FLOP[players]["open"]
    p.threebet_opportunities, p.threebets = n, round(n * move(up, wild))
    p.cold_calls = n - p.threebets - round(n * move(fold, -loose))
    return p


def test_reads_need_a_record_that_is_not_balanced():
    player = AdaptiveStrategy(seed=1)
    assert player.preflop_read(1, 6) is None  # never seen
    player.model.players["seat1"] = record()
    assert player.preflop_read(1, 6) is None
    player.model.players["seat1"] = record(wild=1.2, loose=1.0)
    read = player.preflop_read(1, 6)
    assert min(read.wild) > 0.5 and min(read.loose) > 0.5 and read.sure > 0.8
    player.model.players["seat1"] = record(wild=-1.2, loose=-1.2)
    read = player.preflop_read(1, 6)
    assert max(read.wild) < -0.5 and max(read.loose) < -0.5
    assert player.preflop_read(1, 2) is None  # heads-up has its own


def test_what_a_player_does_in_one_kind_of_spot_counts_most_there():
    player = AdaptiveStrategy(seed=1)
    p = player.model.players["seat1"] = record(wild=1.0, loose=1.0)
    p.vs_3bet, p.vs_3bet_folds, p.vs_3bet_fourbets = 30, 27, 0  # opens a lot, but gives up when raised
    loose, wild = player.preflop_read(1, 6).loose, player.preflop_read(1, 6).wild
    assert min(loose[0], loose[1]) > 0.4 and loose[2] < -0.4
    assert min(wild[0], wild[1]) > 0.4 and wild[2] < 0.1
    p.vs_3bet, p.vs_3bet_folds, p.vs_3bet_fourbets = 0, 0, 0  # never seen there: like in general
    assert min(player.preflop_read(1, 6).loose) > 0.4


def table(strategy, others, hands=60, **more):
    lineup = [{"type": "Experimental", "id": "Hero", "params": {"strategy": strategy}}, *({"type": t, "id": f"{t}{i}"} for i, t in enumerate(others))]
    return run_batch(SimulationConfig(name="t", hands=hands, seed=3, chunk_size=hands, players=len(lineup), rake={"percentage": 0, "cap": None}, lineup=lineup, strict=True, **more), progress=False)


QUICK = "multiway=0&postflop_iterations=10&flop_samples=2&deep_flop=null&turn_lookahead=false"


def test_at_the_table():
    wild = table(f"adaptive?table_reads=true&{QUICK}", ["Maniac"] * 3, hands=120)
    seen = wild.diagnostics["Hero"]
    assert seen["preflop reads"] > 5 and not any("failed" in k or "not solved" in k for k in seen)
    assert sum(s.net for s in wild.stats.agents.values()) == 0


def test_without_a_convincing_read_every_hand_is_played_as_before():
    on, off = (table(f"adaptive?table_reads={x}&convinced=1.1&{QUICK}", ["Maniac", "Nit", "Maniac"]) for x in ("true", "false"))
    assert {k: s.net for k, s in on.stats.agents.items()} == {k: s.net for k, s in off.stats.agents.items()}
    assert "preflop reads" not in on.diagnostics["Hero"]
