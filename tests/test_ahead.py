"""The street solver that expects a round of betting on the next street (``solver.ahead``)."""

import itertools

import numpy as np
import pytest

from pokerlab.solver.ahead import NEXT, NEXT_RAISED, AheadSolver
from pokerlab.solver.multiway import MultiSizing, MultiwaySolver
from pokerlab.solver.postflop import solve_spot
from pokerlab.solver.ranges import _CARD1, _CARD2, COMBO_INDEX, _strengths, card_mask
from pokerlab.solver.street import Sizing

TURN = (0, 17, 30, 43)
SMALL = MultiSizing(bets=(0.7,), raises=(1.0,), max_raises=1)
ONE_BET = Sizing(bets=(0.75,), raises=(), max_raises=1, all_in=False)  # the next street as AheadSolver expects it


def some_range(seed, hands):
    rng, r = np.random.default_rng(seed), np.zeros(1326)
    r[rng.choice(1326, hands, replace=False)] = rng.uniform(0.2, 1, hands)
    return r


@pytest.mark.parametrize("board", [TURN, TURN[:3]])
def test_without_betting_on_the_next_street_the_hand_is_checked_down(board, monkeypatch):
    monkeypatch.setattr(AheadSolver, "_sample", MultiwaySolver._sample)  # the same runouts for both
    spot = (board, [some_range(k, 200) for k in range(3)], (30, 30, 30), (230, 130, 230), 10, 0, SMALL, 1.0)
    plain, ahead = MultiwaySolver(*spot), AheadSolver(*spot, next_sizing=MultiSizing(bets=(), raises=(), max_raises=0, closed=True))
    plain.iterate(15)
    ahead.iterate(15)
    assert ahead.open and all(np.allclose(plain.average(p), ahead.average(p), atol=5e-3) for p in range(3))


def test_on_the_flop_every_card_is_the_turn_equally_often():
    """Not the lower of two cards, as unordered runouts would have it."""
    solver = AheadSolver(TURN[:3], [some_range(k, 50) for k in range(3)], (30, 30, 30), (230, 230, 230), 0, 0, SMALL, 1.0, samples=98)
    live = [c for c in range(52) if c not in TURN[:3]]
    assert len(set(solver.runouts)) == 98 and all(a != b for a, b in solver.runouts)
    for street in (0, 1):
        assert sorted(r[street] for r in solver.runouts) == sorted(live * 2)


def test_values_match_playing_out_every_hand():
    """Three players with a few hands each, no card shared between players; player 1 has the short stack."""
    free = [c for c in range(52) if c not in TURN]
    cards = [free[k * 9:k * 9 + 4] for k in range(3)]
    ranges = []
    for k, own in enumerate(cards):
        r = np.zeros(1326)
        for j, c in enumerate(itertools.combinations(own, 2)):
            r[COMBO_INDEX[c]] = 1 + (j * (k + 2)) % 5
        ranges.append(r)
    solver = AheadSolver(TURN, ranges, (30, 30, 30), (300, 70, 300), 10, 0, SMALL, 1.0, runs=8, groups=6)
    solver.iterate(4)
    everything, strength = range(len(solver.runouts)), {}
    combos = [list(itertools.combinations(own, 2)) for own in cards]
    for c in itertools.chain(*combos):
        strength[c] = [_strengths(np.array([COMBO_INDEX[c]]), TURN + r)[0] for r in solver.runouts]
    where = [{int(c): h for h, c in enumerate(solver.combos[p])} for p in range(3)]
    player, first, count, children, row = solver.next_links

    def play(i, k, held, rank):
        """Chips each player takes from here on, by the solver's strategies on runout ``k``."""
        node = solver.next_nodes[i]
        if player[i] >= 0:
            p, total = player[i], np.zeros(3)
            for a in range(count[i]):
                chance = solver.next_sigma[p][row[i] + a, solver.group[p][k][held[p]]]
                total += chance * play(children[first[i] + a], k, held, rank)
            return total
        won, below = np.array([30.0 - x for x in node.paid]), 0.0
        alive = [q for q in range(3) if not node.folded[q]]
        for level in sorted(set(node.paid)):  # one pot per level of money put in
            pot = sum(max(min(x, level) - below, 0) for x in node.paid) + (10 if below == 0 else 0)
            able = [q for q in alive if node.paid[q] >= level] or alive
            best = max(rank[q] for q in able)
            winners = [q for q in able if rank[q] == best]
            won[winners] += pot / len(winners)
            below = level
        return won

    short = [k for k, i in enumerate(solver.open) if solver.nodes[i].paid[1] == max(solver.nodes[i].paid) and sum(solver.nodes[i].folded) == 0]
    folded = [k for k, i in enumerate(solver.open) if sum(solver.nodes[i].folded) == 1]
    left = [q for q in range(3) if not solver.nodes[solver.open[folded[0]]].folded[q]]
    for p, leaf in ((0, short[0]), (1, short[0]), (2, short[-1]), (left[0], folded[0]), (left[1], folded[0])):
        end = solver.open[leaf]
        got = solver._sweep(p, everything)[end]
        others = [q for q in range(3) if q != p]
        for mine in combos[p][::2]:
            expected = 0.0
            for hands in itertools.product(*(combos[q] for q in others)):
                deal = {p: mine, **dict(zip(others, hands))}
                held = {q: where[q][COMBO_INDEX[c]] for q, c in deal.items()}
                weight = np.prod([solver.reach[q][solver.seq_at[end, q], held[q]] for q in others])
                if weight <= 0:
                    continue
                dead, rivers = {c for h in deal.values() for c in h}, []
                for k in everything:
                    if solver.runouts[k][0] not in dead:
                        ranks = {q: strength[c][k] for q, c in deal.items()}
                        rivers.append(play(solver.next_roots[leaf], k, held, ranks)[p])
                expected += weight * np.mean(rivers)
            assert got[where[p][COMBO_INDEX[mine]]] == pytest.approx(expected, rel=2e-3, abs=2e-3)


@pytest.mark.parametrize("bets", [False, True])
def test_what_a_hand_is_worth_on_a_river_card(bets):
    """Over all cards it adds up to the value of the end of the turn; with betting, playing the river perfectly is worth more."""
    menu = NEXT if bets else MultiSizing(bets=(), raises=(), max_raises=0, closed=True)
    solver = AheadSolver(TURN, [some_range(k, 300) for k in (1, 2, 3)], (30, 30, 30), (230, 230, 230), 5, 0, SMALL, 1.0, runs=8, next_sizing=menu)
    solver.iterate(10)
    solver.gains()  # leaves everybody's average play in ``reach``
    cards = [r[0] for r in solver.runouts]
    solver._average = True
    for node in (solver.open[0], next(i for i in solver.open if sum(solver.nodes[i].folded) == 1)):
        for p in (q for q in range(3) if not solver.nodes[node].folded[q]):
            total, mine = 0.0, solver.combos[p]
            for card in cards:
                worth = solver.worth(node, card, p)[mine]
                on, faced = card_mask((*TURN, card)), 1.0
                for q in range(3):
                    if q != p:
                        w = np.zeros(1326)
                        w[solver.combos[q]] = solver.reach[q][solver.seq_at[node, q]]
                        w *= on
                        held = np.bincount(_CARD1, w, 52) + np.bincount(_CARD2, w, 52)
                        faced = faced * (w.sum() - held[_CARD1[mine]] - held[_CARD2[mine]] + w[mine])
                total = total + worth * faced * on[mine]
            total = total / (46 * solver.clear)  # every hand misses 46 of the 48 cards
            value = solver._sweep(p, range(len(cards)))[node]
            paid, all_faced = solver.nodes[node].paid[p] - 30, np.ones(len(mine))
            for q in range(3):
                if q != p:
                    x = np.empty((solver.sizes[q], len(mine)), np.float32)
                    solver._mass(p, q, x)
                    all_faced = all_faced * x[solver.seq_at[node, q]]
            value = value + paid * all_faced
            scale = np.abs(value).max()
            assert (total > value - 5e-3 * scale).all()
            assert (np.abs(total - value).max() > 0.02 * scale) == bets
    assert solver.worth(0, cards[0], 0) is None and solver.worth(solver.open[0], TURN[0], 0) is None


def test_two_players_come_close_to_the_exact_turn_and_river_solver():
    ranges = [some_range(k, 500) for k in (1, 2)]
    exact = solve_spot(TURN, ranges, 60, (0.0, 0.0), (160.0, 160.0), 0, Sizing(bets=(0.65,), raises=(1.0,), max_raises=2, all_in_threshold=0.7),
                       1.0, iterations=80, lookahead=True, river_sizing=ONE_BET)
    spot = (TURN, ranges, (30, 30), (190, 190), 0, 0, MultiSizing(bets=(0.65,), all_in=9), 1.0)
    away = {}
    for kind in (MultiwaySolver, AheadSolver):
        solver = kind(*spot, runs=6)
        solver.iterate(80)
        assert len(solver.nodes) == len(exact.tree.nodes)
        # The first decision of each player: how far each hand's play is from the exact solution, on average.
        gaps = []
        for node in (0, 1):
            p = solver.nodes[node].player
            weight = ranges[p][exact.combos[p]]
            gap = np.abs(solver.strategy(node)[:, exact.combos[p]] - exact.solver.average_strategy(node)).sum(axis=0) / 2
            gaps.append(gap @ weight / weight.sum())
        away[kind] = np.mean(gaps)
    assert away[AheadSolver] < 0.12 and away[AheadSolver] < 0.6 * away[MultiwaySolver], away


def test_a_river_has_no_next_street():
    with pytest.raises(ValueError):
        AheadSolver((*TURN, 48), [some_range(k, 50) for k in range(3)], (30, 30, 30), (230, 230, 230), 0, 0, SMALL, 1.0)


def test_three_players_on_the_turn_expect_a_raise_on_the_river():
    from pokerlab.strategies.multiway import expected

    assert [expected(street, players) for street, players in ((2, 3), (2, 4), (1, 3))] == [NEXT_RAISED, NEXT, NEXT]
    assert [expected(street, players, thorough=True) for street, players in ((2, 3), (2, 4), (1, 3), (1, 4))] == [NEXT_RAISED, NEXT, NEXT_RAISED, NEXT]
    ranges = [some_range(k, 60) for k in range(3)]
    most = {}
    for menu in (NEXT, NEXT_RAISED):
        solver = AheadSolver(TURN, ranges, (30, 30, 30), (400, 400, 400), 0, 0, SMALL, 1.0, runs=2, next_sizing=menu)
        solver.iterate(4)
        # How many different bets one round of the next street can see: with a raise a bet can be raised once more.
        most[menu] = max(len({max(n.paid) for n in solver.next_nodes[a:b]}) for a, b in
                         zip(solver.next_roots, [*solver.next_roots[1:], len(solver.next_nodes)]))
        assert np.isfinite(solver.strategy(0)).all()
    assert most == {NEXT: 2, NEXT_RAISED: 3}  # nothing, the bet, and here the raise is all-in


def test_a_round_is_the_same_on_several_cores():
    """From the same state. Over many rounds rounding may tip a hand between two options that are worth the same."""
    from pokerlab.solver.cores import use_threads
    solver = AheadSolver(TURN, [some_range(k, 150) for k in range(3)], (30, 30, 30), (230, 130, 230), 10, 0, SMALL, 1.0, next_sizing=NEXT_RAISED, runs=6)
    solver.iterate(5)
    try:
        for p in range(3):
            rounds = {}
            for threads in (1, 2, 3, 2):
                use_threads(threads)
                rounds[threads] = [solver._sweep(p, range(3, 13), train=True).copy(), *solver._update]
            for one, two, three in zip(rounds[1], rounds[2], rounds[3]):
                assert np.abs(one).max() > 0 and np.allclose(one, two, rtol=0, atol=1e-5 * np.abs(one).max())
                assert np.array_equal(two, three)  # the number of cores never matters
    finally:
        use_threads(1)
