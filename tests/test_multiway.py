"""The street solver for two to six players (``solver.multiway``)."""

import itertools
import random

import numpy as np
import pytest

from pokerlab.agents import create_agent
from pokerlab.engine.game import play_hand
from pokerlab.engine.observations import Street
from pokerlab.engine.rake import make_rake_function
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.solver.multiway import MultiSizing, MultiwaySolver, build_tree
from pokerlab.solver.postflop import solve_spot
from pokerlab.solver.ranges import COMBOS, COMBO_INDEX, _strengths, card_mask, combo_index
from pokerlab.solver.street import Sizing

RIVER = (0, 17, 30, 43, 48)


def some_range(seed, hands):
    r = np.zeros(1326)
    rng = np.random.default_rng(seed)
    r[rng.choice(1326, hands, replace=False)] = rng.uniform(0.2, 1, hands)
    return r


def test_two_players_match_the_heads_up_solver():
    ranges = (some_range(1, 300), some_range(2, 300))
    old = solve_spot(RIVER, ranges, 100, (0.0, 0.0), (150.0, 150.0), 0, Sizing(bets=(0.5, 1.0), raises=(1.0,), max_raises=2,
                     all_in_threshold=0.7), 1.0, iterations=300)
    new = MultiwaySolver(RIVER, ranges, (50, 50), (200, 200), 0, 0, MultiSizing(all_in=9), 1.0)
    new.iterate(300)
    assert len(new.nodes) == len(old.tree.nodes)
    a = new.strategy(0) @ np.where(card_mask(RIVER), ranges[0], 0)
    b = old.full_strategy(0) @ np.where(card_mask(RIVER), ranges[0], 0)
    assert np.allclose(a / a.sum(), b / b.sum(), atol=0.03)
    assert max(new.gains()) < 0.3  # of a pot of 100


def brute_force(solver, end, p, layers):
    """Weighted payoff of every hand of ``p`` at an end of the street, by enumeration (opponents may share cards)."""
    others = [q for q in range(solver.players) if q != p]
    ranks = [_strengths(c, solver.board) for c in solver.combos]
    out = np.zeros(len(solver.combos[p]))
    for i, mine in enumerate(solver.combos[p]):
        choices = [[j for j, c in enumerate(solver.combos[q]) if not set(COMBOS[c]) & set(COMBOS[mine])] for q in others]
        for hands in itertools.product(*choices):
            weight = np.prod([solver.reach[q][solver.seq_at[end, q], j] for q, j in zip(others, hands)])
            rank = {p: ranks[p][i], **{q: ranks[q][j] for q, j in zip(others, hands)}}
            won = solver.start[p] - solver.nodes[end].paid[p]
            for amount, able in layers:
                top = max(rank[q] for q in able)
                winners = [q for q in able if rank[q] == top]
                won += amount / len(winners) if p in winners else 0
            out[i] += weight * won
    return out


def test_a_gate_nobody_or_everybody_takes_with_three_players():
    ranges = [some_range(k, 250) * card_mask(RIVER) for k in (1, 2, 3)]
    extra = [None, ranges[1] * 0.5, some_range(7, 200) * card_mask(RIVER)]
    solve = lambda used, gates=None: MultiwaySolver(RIVER, used, (40, 40, 40), (240, 240, 240), 0, 0, MultiSizing(), 2.0, min_weight=0, gates=gates)
    offer = lambda chips: {q: (extra[q], np.full(1326, chips)) for q in (1, 2)}
    plain, nobody = solve(ranges), solve(ranges, offer(1e6))
    both, everybody = solve([ranges[0], ranges[1] * 1.5, ranges[2] + extra[2]]), solve(ranges, offer(-1e6))
    for solver in (plain, nobody, both, everybody):
        solver.iterate(150)
    for q in (1, 2):
        kept = nobody.gates[q].extra > 0
        assert nobody.gates[q].come[kept].max() < 0.01 and everybody.gates[q].come.min() > 0.99
    play = lambda solver: solver.strategy(0)[:, solver.combos[0]]
    assert np.abs(play(nobody) - play(plain)).sum(0) @ plain.ranges[0] < 0.02
    assert np.abs(play(everybody) - play(both)).sum(0) @ plain.ranges[0] < 0.02
    assert np.abs(play(plain) - play(both)).sum(0) @ plain.ranges[0] > 0.05  # those hands matter


def test_two_players_with_a_gate_match_the_heads_up_one():
    from pokerlab.solver.gate import after_several

    ranges = [some_range(k, 300) * card_mask(RIVER) for k in (1, 2)]
    came, worth = some_range(9, 300) * card_mask(RIVER), np.random.default_rng(3).uniform(0, 80, 1326)
    old = solve_spot(RIVER, ranges, 100, (0.0, 0.0), (150.0, 150.0), 0, Sizing(bets=(0.5, 1.0), raises=(1.0,), max_raises=2, all_in_threshold=0.7), 1.0,
                     iterations=400, min_weight=0, gate=after_several(1, came, worth))
    new = MultiwaySolver(RIVER, ranges, (50, 50), (200, 200), 0, 0, MultiSizing(all_in=9), 1.0, min_weight=0, gates={1: (came, worth)})
    new.iterate(400)
    assert len(old.tree.nodes) == len(new.nodes)
    hands = old.combos[1]
    a, b = np.zeros(1326), np.zeros(1326)
    a[hands], b[new.combos[1]] = old.solver.come, new.gates[1].come
    faced = came > 0
    assert 0.1 < a[faced].mean() < 0.9 and np.abs(a - b)[faced].mean() < 0.05
    mine = old.combos[0]
    gap = np.abs(new.strategy(0)[:, mine] - old.solver.average_strategy(0)).sum(0) / 2
    assert gap @ ranges[0][mine] / ranges[0].sum() < 0.05


def test_showdowns_with_side_pots_match_enumeration():
    # Player 0 is all-in for 30, player 1 for 80, player 2 covers; 10 from someone who folded before.
    ranges = [some_range(k, 40) for k in (3, 4, 5)]
    solver = MultiwaySolver(RIVER, ranges, (30, 30, 30), (30, 80, 200), 10, 1, MultiSizing(), 1.0)
    solver.iterate(3)
    end = next(i for i in solver.shows if solver.nodes[i].paid == (30, 80, 80) and not any(solver.nodes[i].folded))
    layers = [(100, (0, 1, 2)), (100, (1, 2))]
    for p in range(3):
        assert np.allclose(solver._sweep(p, [0])[end], brute_force(solver, end, p, layers), rtol=1e-3, atol=1e-5)


def test_ties_split_the_pot_and_the_payoffs_add_up():
    board = (32, 37, 42, 47, 48)  # the board plays: T J Q K A of mixed suits
    solver = MultiwaySolver(board, [np.ones(1326)] * 3, (20, 20, 20), (20.0, 90, 90), 0, 1,
                            MultiSizing(), 1.0)
    for q in range(3):
        solver.reach[q][:] = solver.ranges[q]  # everyone always gets to every end
    checked = solver.trail[0]
    for _ in range(2):
        checked = solver.nodes[checked].children[solver.nodes[checked].actions.index("call")]
    for p in range(3):
        v, mass = solver._sweep(p, [0])[checked], np.ones(len(solver.combos[p]))
        for q in range(3):
            if q != p:
                m = np.empty((solver.sizes[q], len(solver.combos[p])), np.float32)
                solver._mass(p, q, m)
                mass = mass * m[solver.seq_at[checked, q]]
        assert np.allclose(v / mass, 20, rtol=1e-3)


@pytest.mark.parametrize("board", [RIVER, RIVER[:4], RIVER[:3]])
def test_three_players_have_little_to_gain(board):
    solver = MultiwaySolver(board, [some_range(k, 250) for k in (6, 7, 8)], (30, 30, 30), (230, 230, 230), 10, 0,
                            MultiSizing(bets=(0.7,), max_raises=1), 1.0, runs=6)
    before = max(solver.gains())
    solver.iterate(150)
    assert max(solver.gains()) < (1.5 if len(board) == 5 else 4)  # of a pot of 100
    assert before > 10


def test_the_tree_holds_the_real_actions():
    path = ((0, "raise", 47.0), (1, "fold", 30.0), (2, "raise", 111.0))
    nodes, trail = build_tree((30, 30, 30), (500, 500, 500), 10, 0, MultiSizing(), 1.0, path)
    assert [nodes[i].player for i in trail] == [0, 1, 2, 0]
    now = nodes[trail[-1]]
    assert now.paid == (47, 30, 111) and now.folded == (False, True, False)
    assert now.actions[:2] == ["fold", "call"] and now.amounts[1] == 111
    with pytest.raises(ValueError):
        build_tree((30, 30, 30), (500, 500, 500), 10, 0, MultiSizing(), 1.0, ((1, "call", 30.0),))


def test_strong_hands_do_not_fold():
    solver = MultiwaySolver(RIVER, [np.ones(1326)] * 3, (30, 30, 30), (230, 230, 230), 0, 0, MultiSizing(), 1.0,
                            path=((0, "raise", 90.0), (1, "call", 90.0)))
    solver.iterate(60)
    now = solver.trail[-1]
    assert solver.nodes[now].player == 2
    best = max((c for c in range(1326) if card_mask(RIVER)[c]), key=lambda c: _strengths(np.array([c]), RIVER)[0])
    s = solver.strategy(now)
    assert s[0, best] < 0.01 and s[0].mean() > 0.3
    assert solver.range_at(now, 1).sum() < solver.range_at(solver.trail[0], 1).sum()


@pytest.mark.parametrize("street", [1, 3])
def test_the_bot_solves_multiway_pots_at_the_table(street):
    _play_multiway_pots(street)


def test_rivers_after_a_turn_with_several_players_have_gates(monkeypatch):
    """With three players, and heads-up once the third has folded on the turn; only for the others' hands, never for ours."""
    from pokerlab.solver.gate import GatedSolver
    from pokerlab.solver.multiway import MultiwaySolver
    from pokerlab.strategies import multiway as play

    made, several = {"two": [], "three": []}, play.MultiwaySolver
    monkeypatch.setattr(play, "MultiwaySolver", lambda *a, **k: made["three"].append(several(*a, **k)) or made["three"][-1])
    let_in = GatedSolver.let_in
    monkeypatch.setattr(GatedSolver, "let_in", lambda self, *a: made["two"].append(a) or let_in(self, *a))
    stats = _play_multiway_pots(2, multiway_gate=1.0)
    gated = [s for s in made["three"] if s.gates]
    assert isinstance(made["three"][0], MultiwaySolver) and len(gated) == stats["multiway gated"] > 2
    assert all(len(s.gates) == s.players - 1 for s in gated)
    assert all(g.extra.max() > 0 and g.worth.max() > 0 and 0 <= g.come.min() <= g.come.max() <= 1 for s in gated for g in s.gates.values())
    assert made["two"] and all(extra.max() > 0 for _, extra, _ in made["two"])


@pytest.mark.parametrize("thorough", [False, True])
def test_thorough_takes_longer_over_turns_and_rivers_with_three_players(monkeypatch, thorough):
    from pokerlab.solver.ahead import RIVER_GROUPS
    from pokerlab.strategies import multiway as play

    seen, iterate = [], MultiwaySolver.iterate
    monkeypatch.setattr(play, "LONG", {Street.TURN: (6, 15), Street.RIVER: (9, None)})
    monkeypatch.setattr(MultiwaySolver, "iterate", lambda self, n=1: seen.append(
        (len(self.board), self.players, n, self.groups if len(self.board) == 4 else None)) or iterate(self, n))
    _play_multiway_pots(1, **({"multiway_thorough": True} if thorough else {}))
    want = {(4, 3): (6, 15), (5, 3): (9, None)} if thorough else {}
    for cards, players, rounds, groups in seen:
        assert (rounds, groups) == want.get((cards, players), (4, RIVER_GROUPS if cards == 4 else None))
    assert {(3, 3), (4, 3), (5, 3)} <= {s[:2] for s in seen} and any(s[1] == 4 for s in seen)


@pytest.mark.parametrize("thorough", [False, True])
def test_thorough_solves_flops_with_five_and_six_players_too(monkeypatch, thorough):
    from pokerlab.strategies import blueprint, multiway as play

    class Noted(blueprint.EquityStrategy):
        def decide(self, obs):
            ruled.append((obs.street, len(play.MultiwayPlay._players(obs, obs.street))))
            return super().decide(obs)

    ruled, small = [], MultiSizing(bets=(0.7,), raises=(), max_raises=1, all_in=0.7, closed=True)
    monkeypatch.setattr(blueprint, "EquityStrategy", Noted)
    monkeypatch.setattr(play, "LONG", {})
    monkeypatch.setattr(play, "sizing", lambda street, players: small)
    _play_multiway_pots(1, **({"multiway_thorough": True} if thorough else {}))
    after = {players for street, players in ruled if street > 0}
    assert not after if thorough else after and after <= {5, 6}  # as many as began the street


@pytest.mark.parametrize("options, strong, gate", [
    ({}, False, 0.0), ({"thorough": True}, True, 1.0), ({"thorough": True, "gate": 0.0}, True, 0.0),
    ({"thorough": True, "multiway_thorough": False, "multiway_gate": 0.5}, False, 0.5), ({"multiway_gate": 1.0}, False, 1.0)])
@pytest.mark.parametrize("kind", ["exploit", "adaptive"])
def test_thorough_is_one_switch_for_pots_of_every_size(kind, options, strong, gate):
    hero = create_agent("Experimental", "Hero", 3, {"strategy": kind, "strategy_params": options}).strategy
    table = hero._blueprint(6)
    assert (table.live.thorough, table.live.gate, table.live.max_players) == (strong, gate, 6 if strong else 4)
    assert table.search.long_flop == bool(options.get("thorough") and options.get("gate", True))


def _play_multiway_pots(street, **more):
    config = SimulationConfig(players=6, rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero"}, {"type": "TAG"}])
    game, rake = config.game_info(), make_rake_function(config.rake_config())
    hero = create_agent("Experimental", "Hero", 3, {"strategy": "blueprint", "strategy_params": {
        **more, "search": True, "multiway": street, "solver": {"postflop_iterations": 5, "turn_lookahead": False, "flop_model": False, "deep_flop": None}}})
    hero.strategy.live.iterations = 4
    live, solve = hero.strategy.live, hero.strategy.live.solve

    def with_a_hand_we_never_have(obs, street):
        held = combo_index(obs.hole_cards)
        live.ranges(obs, street)[obs.seat][held] = 0
        solver, seats = solve(obs, street)
        assert held in solver.combos[seats.index(obs.seat)]  # it is solved all the same
        return solver, seats

    live.solve = with_a_hand_we_never_have
    agents = {0: hero, **{k: create_agent("CallingStation", f"v{k}", k) for k in range(1, 6)}}
    rng = random.Random(8)
    for hand in range(60):
        stacks = {s: rng.choice((40, 100, 100, 150)) * game.big_blind for s in range(6)}
        play_hand(agents=agents, seats=list(range(6)), button_seat=hand % 6, stacks=stacks, game=game, rake_function=rake,
                  deck_rng=random.Random(f"mw-{hand}"), hand_id=hand, strict=True)
    s = hero.strategy.stats
    assert not [k for k in s if k.startswith("multiway failed")] and s["fallback_hands"] == 0
    assert s["multiway river"] > 2 and (s["multiway flop"] > 5 or street > 1)
    assert s["blueprint flop"] == 0 or street > 1
    return s
