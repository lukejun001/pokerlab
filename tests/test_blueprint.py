import numpy as np
import pytest

from pokerlab.engine.cards import parse_cards
from pokerlab.simulation.configurations import SimulationConfig
from pokerlab.simulation.controller import run_chunk
from pokerlab.solver import abstraction as ab
from pokerlab.solver.blueprint import (CALL, FOLD, FOLDED_OUT, RAISE, SHOWDOWN, Attacker, Boards, GameSpec, Trainer,
                                       Tree)
from pokerlab.solver.compiled import strengths
from pokerlab.solver.preflop import CLASSES, class_equity, pair_counts
from pokerlab.solver.ranges import COMBOS, combo_index


@pytest.fixture(scope="module")
def boards():
    return Boards.sample(100, 20, seed=3)


def test_buckets_order_hands_and_mark_dead_cards():
    board = (45, 21, 2)  # Kd 7d 2h (rank * 4 + suit)
    buckets = ab.board_buckets(board)
    hand = lambda a, b: int(buckets[combo_index((a, b))])
    assert hand(45, 0) == 255
    top_set, top_pair, air = hand(44, 46), hand(47, 50), hand(4, 15)
    assert top_set > top_pair > air
    river = ab.board_buckets(board + (13, 38))
    assert river[river < 255].max() == ab.RIVER_BUCKETS - 1


def test_shares_match_the_full_evaluator():
    rng = np.random.default_rng(1)
    c1, c2 = np.array(COMBOS).T
    for k in range(60):
        deck = rng.permutation(52) if k % 2 else np.concatenate([rng.permutation(13) * 4, rng.permutation(52)])
        board = np.array(list(dict.fromkeys(deck.tolist()))[:5] if k % 4 else [40, 44, 48, deck[-1] | 1, 3], np.int64)
        if len(set(board.tolist())) < 5:
            continue
        out = np.empty(1326, np.float32)
        ab._shares(c1, c2, board, out)
        value = strengths(c1, c2, board[None])[0]
        live = value[value >= 0]
        expected = [((live < v).sum() + (live <= v).sum()) / (2 * len(live)) if v >= 0 else -1 for v in value]
        assert np.allclose(out, expected, atol=1e-6)


def test_tree_is_consistent():
    tree = Tree.build(GameSpec())
    for i in np.random.default_rng(0).choice(len(tree.player), 5000, replace=False):
        paid = tree.paid[i]
        assert paid.max() <= 100
        if tree.player[i] < 0:
            alive = bin(tree.live[i]).count("1")
            assert (alive == 1) == (tree.player[i] == FOLDED_OUT)
            if tree.player[i] == SHOWDOWN:  # everyone left has put in the same
                assert len({float(paid[q]) for q in range(6) if tree.live[i] >> q & 1}) == 1
            continue
        p = tree.player[i]
        assert tree.live[i] >> p & 1
        for k in range(tree.start[i], tree.start[i] + tree.count[i]):
            child, action = tree.child[k], tree.action[k]
            others = [q for q in range(6) if q != p]
            assert (tree.paid[child][others] == paid[others]).all()
            assert tree.paid[child][p] == pytest.approx(tree.to[k])
            assert (tree.live[child] >> p & 1) == (action != FOLD)
            if action == CALL:
                assert tree.to[k] == pytest.approx(paid.max())
            if action == RAISE:
                assert tree.to[k] > paid.max()


def test_push_fold_matches_the_known_equilibrium(boards):
    """Heads-up at 10 big blinds the small blind jams about 58% of hands and is called by about 37%."""
    trainer = Trainer(GameSpec(stack=10, seats=(4, 5), preflop_jam_only=True), boards)
    for _ in range(30):
        trainer.batch(100_000, 4)
    combos = np.bincount(ab.preflop_buckets())
    share = lambda node: combos @ trainer.strategy(node)[:, 1] / combos.sum()
    jam = trainer.tree.child[trainer.tree.start[0] + 1]
    assert share(0) == pytest.approx(0.583, abs=0.03)
    assert share(jam) == pytest.approx(0.374, abs=0.03)


def test_attacker_finds_the_best_response(boards, tmp_path):
    """Push or fold at 10 big blinds: hardly anything to win from the equilibrium, everything from a bad strategy."""
    trainer = Trainer(GameSpec(stack=10, seats=(4, 5), preflop_jam_only=True), boards)
    for _ in range(30):
        trainer.batch(100_000, 2)
    path = tmp_path / "target.npz"
    trainer.save(path)

    def attack(spoil=None):
        attacker = Attacker(path, boards)
        if spoil:
            spoil(attacker)
        for _ in range(20):
            attacker.batch(100_000, 2)
        mean, _ = attacker.winnings(400_000, 2)
        return attacker, mean

    trainer.checkpoint(tmp_path / "state.npz")
    warm = Attacker(path, boards)
    warm.start_from(tmp_path / "state.npz", batches=15)
    assert warm.batches == 15 and np.allclose(warm.regrets, trainer.regrets / 2)

    _, mean = attack()
    assert 0 <= mean[4] + mean[5] < 0.03  # the two seats' values cancel, so the sum is what deviating gains

    jam = trainer.tree.child[trainer.tree.start[0] + 1]

    def always(node, action):
        def spoil(attacker):
            table = attacker.target[attacker.offset[node]:][:169 * 2].reshape(-1, 2)
            table[:] = 0
            table[:, action] = 255
        return spoil

    attacker, mean = attack(always(jam, 0))  # the big blind folds to every all-in: go all-in every time
    assert mean[4] == pytest.approx(1, abs=0.002)
    assert attacker.strategy(0)[:, 1].min() > 0.99

    attacker, mean = attack(always(0, 1))  # the small blind goes all-in blind: call with 45% equity or more
    calls = attacker.strategy(jam)[:, 1]
    hand = lambda name: calls[CLASSES.index(name)]
    assert min(hand(x) for x in ("22", "A2o", "K2o", "Q5o", "J9o")) > 0.9
    assert max(hand(x) for x in ("32o", "72o", "83o", "93o")) < 0.1
    counts = pair_counts()  # class against class, without shared cards
    equity = (class_equity() * counts).sum(axis=1) / counts.sum(axis=1)
    value = (np.maximum(-1, 20 * equity - 10) * counts.sum(axis=1)).sum() / counts.sum()
    assert mean[5] == pytest.approx(value, abs=0.05)


def test_rake_is_taken_from_called_chips_once_there_was_a_flop():
    spec = GameSpec(rake=0.05, rake_cap=3.0)
    tree = Tree.build(spec)
    taken, paid = tree.paid.sum(axis=1) - tree.won(spec), np.sort(tree.paid, axis=1)
    before = (tree.player == FOLDED_OUT) & (tree.street == 0)
    assert before.any() and np.allclose(taken[before], 0)  # no flop, no drop
    over = (tree.player < 0) & ~before
    called = tree.paid.sum(axis=1) - (paid[:, -1] - paid[:, -2])  # an uncalled bet goes back whole
    assert np.allclose(taken[over], np.minimum(0.05 * called[over], 3.0), atol=1e-3)
    assert np.isclose(taken[over].max(), 3.0, atol=1e-3) and taken[over].min() > 0
    assert np.allclose(tree.won(GameSpec()), tree.paid.sum(axis=1))


def test_self_play_loses_the_rake_and_calls_less(boards, tmp_path):
    """Two players who can only jam or fold: with a rake on called pots, fewer hands are worth it."""
    game = dict(stack=10, seats=(4, 5), preflop_jam_only=True)
    combos, called, trainers = np.bincount(ab.preflop_buckets()), [], []
    for rake in (0.0, 0.1):
        trainer = Trainer(GameSpec(**game, rake=rake), boards)
        for _ in range(12):
            trainer.batch(100_000, 1)
        jam = trainer.tree.child[trainer.tree.start[0] + 1]
        called.append(float(combos @ trainer.strategy(jam)[:, 1] / combos.sum()))
        trainers.append(trainer)
    assert called[1] < called[0] - 0.02
    mean, _ = trainers[1].play([trainers[1].sums] * 6, 200_000, 1)
    assert -2.0 < mean[4] + mean[5] < -0.05  # what is missing went to the house
    trainers[1].save(tmp_path / "raked.npz")
    with np.load(tmp_path / "raked.npz") as f:
        assert GameSpec.load(str(f["spec"])).rake == 0.1


def test_training_continues_from_a_checkpoint(boards, tmp_path):
    spec = GameSpec(stack=10, seats=(4, 5), preflop_jam_only=True)
    first = Trainer(spec, boards)
    first.batch(1000, 1)
    first.checkpoint(tmp_path / "state.npz")
    second = Trainer(spec, boards)
    second.resume(tmp_path / "state.npz")
    for trainer in (first, second):
        trainer.batch(1000, 1)
    assert (first.regrets == second.regrets).all() and (first.sums == second.sums).all() and second.deals == 2000
    with pytest.raises(ValueError, match="different game"):
        Trainer(GameSpec(stack=12, seats=(4, 5), preflop_jam_only=True), boards).resume(tmp_path / "state.npz")


def test_self_play_is_zero_sum_and_beats_random_play(boards):
    spec = GameSpec(seats=(3, 4, 5), limps=False)
    trainer = Trainer(spec, boards)
    random = np.ones(trainer.entries, np.float32)
    for _ in range(10):
        trainer.batch(100_000, 4)
    mean, _ = trainer.play([trainer.sums] * 6, 50_000, 4)
    assert mean.sum() == pytest.approx(0, abs=1e-3)
    mean, error = trainer.play([random] * 3 + [trainer.sums] + [random] * 2, 100_000, 4)
    assert mean[3] - error[3] > 1


def test_strategy_plays_whole_hands_from_a_saved_blueprint(boards, tmp_path):
    from pokerlab.simulation.batch import run_batch
    from pokerlab.simulation.configurations import SimulationConfig

    trainer = Trainer(GameSpec(limps=False), boards)
    trainer.batch(40_000, 4)
    path = tmp_path / "small.npz"
    trainer.save(path)
    hero = {"type": "Experimental", "id": "Hero", "params": {"strategy": "blueprint", "strategy_params": {"path": str(path)}}}
    solved = dict(hero, id="Solver", params={"strategy": "blueprint", "strategy_params": {
        "path": str(path), "exploit": True, "solver": {"postflop_iterations": 10, "turn_lookahead": False, "deep_flop": None}}})
    config = SimulationConfig(name="t", hands=60, seed=1, players=6, starting_stack_bb=100, workers=1,
                              lineup=[hero, solved] + [{"type": x} for x in ("TAG", "LAG", "CallingStation", "Balanced")])
    result = run_batch(config).diagnostics
    assert result["Solver"]["solves"] > 0 and not result["Solver"].get("fallback_hands")
    assert result["Solver"]["locked_solves"] > 0
    counts = result["Hero"]
    assert counts["blueprint preflop"] > 30
    assert not any("out of step" in k for k in counts), counts


def test_a_strategy_brings_its_own_number_of_hand_groups(tmp_path, monkeypatch):
    """Eighty groups are the default; a file trained with others is played with those."""
    monkeypatch.setattr(ab, "DATA", tmp_path / "buckets.npz")
    np.savez(tmp_path / "buckets_12.npz", flop=ab.fit_centres(3, 12, 6, steps=3), turn=ab.fit_centres(4, 12, 6, steps=3))
    trainer = Trainer(GameSpec(stack=10), Boards.sample(20, 4, seed=1, buckets=12), buckets=12)
    trainer.batch(4000, 1)
    trainer.save(tmp_path / "small.npz")
    assert trainer.buckets == (169, 12, 12, 12) and trainer.boards.river_buckets[trainer.boards.river_buckets < 255].max() == 11
    board = parse_cards("Kd8h4c2s9d")
    for cards in (3, 4, 5):
        groups = ab.board_buckets(board[:cards], 12)
        assert set(np.unique(groups)) <= {*range(12), 255} and len(np.unique(groups)) > 6

    config = SimulationConfig(players=6, starting_stack_bb=10, hands=40, rake={"percentage": 0, "cap": None}, lineup=[
        {"type": "Experimental", "id": "Hero", "params": {"strategy": "blueprint", "strategy_params": {"path": str(tmp_path / "small.npz")}}}, {"type": "TAG"}])
    played = run_chunk(config, 0, 0, 40)
    assert not played.stats.table.error_samples
    assert sum(v for k, v in played.diagnostics["Hero"].items() if k.startswith("blueprint ")) > 20
