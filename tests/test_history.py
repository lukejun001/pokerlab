import pytest
import yaml

from pokerkit import HandHistory

from pokerlab.cli import main
from pokerlab.engine.actions import ActionType
from pokerlab.engine.cards import parse_cards
from pokerlab.engine.observations import Street
from pokerlab.history.fitting import fit_table, initial_params, table_config, targets
from pokerlab.history.phh import ImportReport, load_hands
from pokerlab.history.profiles import ProfileSet
from pokerlab.simulation.batch import run_batch
from pokerlab.simulation.configurations import SimulationConfig, load_config

# Button raises, small blind calls, big blind folds; check-raised flop, turn bet takes it down.
THREE_HANDED = """\
variant = 'NT'
ante_trimming_status = true
antes = [0, 0, 0]
blinds_or_straddles = [50, 100, 0]
min_bet = 100
starting_stacks = [10000, 10000, 10000]
actions = ['d dh p1 AsAd', 'd dh p2 7c2d', 'd dh p3 KhQh', 'p3 cbr 250', 'p1 cc', 'p2 f', 'd db Qs7h2c', 'p1 cc', 'p3 cbr 300', 'p1 cbr 900', 'p3 cc', 'd db 3d', 'p1 cbr 1500', 'p3 f']
players = ['Ann', 'Bob', 'Cat']
"""

# Heads-up: the button completes, checked down to showdown.
HEADS_UP = """\
variant = 'NT'
ante_trimming_status = true
antes = [0, 0]
blinds_or_straddles = [50, 100]
min_bet = 100
starting_stacks = [5000, 5000]
actions = ['d dh p1 Ts9s', 'd dh p2 4c4d', 'p2 cc', 'p1 cc', 'd db Ks8d2h', 'p1 cc', 'p2 cc', 'd db 5c', 'p1 cc', 'p2 cc', 'd db Jh', 'p1 cc', 'p2 cc', 'p1 sm Ts9s', 'p2 sm 4c4d']
players = ['Dan', 'Eve']
"""


@pytest.fixture
def hands_dir(tmp_path):
    d = tmp_path / "hh"
    d.mkdir()
    (d / "a.phh").write_text(THREE_HANDED, encoding="utf-8")
    (d / "b.phh").write_text(HEADS_UP, encoding="utf-8")
    return d


def test_import_maps_actions_pots_and_results(hands_dir):
    report = ImportReport()
    (hand,) = list(load_hands([hands_dir / "a.phh"], report))
    assert report.hands == 1 and not report.skipped
    assert hand.players == ("Ann", "Bob", "Cat")
    assert hand.positions == ("SB", "BB", "BTN")
    assert hand.big_blind == 100
    kinds = [(hand.players[a.seat], a.street, a.type, a.amount) for a in hand.actions]
    assert kinds == [
        ("Cat", Street.PREFLOP, ActionType.RAISE, 250),
        ("Ann", Street.PREFLOP, ActionType.CALL, 200),
        ("Bob", Street.PREFLOP, ActionType.FOLD, 0),
        ("Ann", Street.FLOP, ActionType.CHECK, 0),
        ("Cat", Street.FLOP, ActionType.BET, 300),
        ("Ann", Street.FLOP, ActionType.RAISE, 900),
        ("Cat", Street.FLOP, ActionType.CALL, 600),
        ("Ann", Street.TURN, ActionType.BET, 1500),
        ("Cat", Street.TURN, ActionType.FOLD, 0),
    ]
    assert hand.pot_before[4] == 600  # pot when Cat bets the flop
    assert hand.flop_seats == (0, 2)
    assert hand.showdown_seats == ()
    assert hand.net == (1250, -100, -1150)
    assert hand.hole_cards[2] == parse_cards("KhQh")
    assert hand.board == parse_cards("Qs7h2c3d")


def test_heads_up_showdown(hands_dir):
    (hand,) = list(load_hands([hands_dir / "b.phh"]))
    assert hand.positions == ("BB", "BTN")
    assert [(a.seat, a.type) for a in hand.actions[:2]] == [(1, ActionType.CALL), (0, ActionType.CHECK)]
    assert hand.showdown_seats == (0, 1)
    assert sum(hand.net) == 0 and hand.net[1] == 100  # pocket fours hold


def test_import_skips_other_variants_and_bad_files(tmp_path):
    (tmp_path / "omaha.phh").write_text(THREE_HANDED.replace("'NT'", "'PO'"), encoding="utf-8")
    (tmp_path / "junk.phh").write_text("this is not a hand history", encoding="utf-8")
    report = ImportReport()
    assert list(load_hands([tmp_path], report)) == []
    assert report.files == 2
    assert report.skipped == {"variant PO": 1, "unreadable file": 1}


def test_phhs_file_with_several_hands(tmp_path):
    histories = [HandHistory.loads(THREE_HANDED), HandHistory.loads(HEADS_UP)]
    path = tmp_path / "both.phhs"
    with open(path, "wb") as f:
        HandHistory.dump_all(histories, f)
    hands = list(load_hands([path]))
    assert [h.hand_id for h in hands] == ["both.phhs#0", "both.phhs#1"]


def test_profile_counts(hands_dir):
    profiles = ProfileSet().add_all(load_hands([hands_dir]))
    ann, bob, cat, eve = (profiles.players[n] for n in ("Ann", "Bob", "Cat", "Eve"))
    assert (cat.rfi_opportunities["late"], cat.rfi["late"], cat.open_size_bb) == (1, 1, 2.5)
    assert (ann.cold_call_opportunities, ann.cold_calls, ann.vpip, ann.pfr) == (1, 1, 1, 0)
    assert (bob.bb_vs_open, bob.bb_calls) == (1, 0)
    assert (ann.checked_to["flop"], ann.bets["flop"], ann.facing_bet["flop"], ann.raises["flop"]) == (1, 0, 1, 1)
    assert (cat.bets["flop"], cat.calls["flop"], cat.folds["turn"]) == (1, 1, 1)
    assert cat.bet_size_sum["flop"] == pytest.approx(0.5)
    assert (eve.rfi_opportunities["late"], eve.open_limps["late"]) == (1, 1)
    assert (eve.showdowns, eve.showdowns_won) == (1, 1)
    assert ann.rates()["bb100"] == pytest.approx(1250)
    population = profiles.population()
    assert population.hands == 5 and profiles.hands == 2


def test_profiles_save_and_load(hands_dir, tmp_path):
    profiles = ProfileSet().add_all(load_hands([hands_dir]))
    path = profiles.save(tmp_path / "p.json", sources=[str(hands_dir)])
    loaded = ProfileSet.load(path)
    assert loaded.hands == 2
    assert loaded.players["Cat"] == profiles.players["Cat"]


def test_simulated_profiles_agree_with_agent_stats():
    config = load_config(None, {"hands": 300, "chunk_size": 100, "workers": 1, "strict": True,
                                "collect_profiles": True})
    result = run_batch(config, progress=False)
    for agent_id, stats in result.stats.agents.items():
        p = result.profiles.players[agent_id]
        assert (p.hands, p.vpip, p.pfr, p.saw_flop, p.showdowns) == (
            stats.hands, stats.vpip, stats.pfr, stats.saw_flop, stats.showdowns)
        assert p.threebet_opportunities == stats.threebet_opportunities
        assert p.threebets == stats.threebets
        assert p.net_bb == pytest.approx(stats.net / config.big_blind)


def test_profile_agent_plays_legal_poker():
    loose = {"open_limp": {"sb": 0.5, "late": 0.2}, "bet_frequency": {"flop": 0.9, "turn": 0.9, "river": 0.9},
             "raise_frequency": {"flop": 0.4}, "bet_size": {"river": 1.5}}
    config = SimulationConfig(hands=300, chunk_size=100, workers=1, strict=True, lineup=[
        {"type": "Experimental", "id": "Hero"},
        {"type": "Profile"}, {"type": "Profile", "params": loose}, {"type": "TAG"},
    ])
    result = run_batch(config, progress=False)
    assert result.stats.table.invalid_actions == 0
    assert result.stats.agents["Profile_2"].vpip > result.stats.agents["Profile_1"].vpip


def test_initial_params_handle_missing_early_position():
    sim = run_batch(SimulationConfig(hands=200, chunk_size=100, workers=1, players=6, collect_profiles=True),
                    progress=False).profiles
    name = next(iter(sim.players))
    params = initial_params(targets(sim.players[name], sim.population()))
    assert params["open_range"]["early"] == pytest.approx(0.75 * params["open_range"]["middle"])


def test_fit_moves_agents_toward_targets():
    # Targets: profiles of three very different archetypes.
    source = SimulationConfig(hands=1500, chunk_size=500, workers=1, collect_profiles=True, seed=11,
                              lineup=[{"type": "Nit"}, {"type": "LAG"}, {"type": "CallingStation"}])
    profiles = run_batch(source, progress=False).profiles
    fit = fit_table(profiles, ["Nit", "LAG", "CallingStation"], hands=800, iterations=4, workers=1)
    assert min(fit.history[1:-1]) < fit.history[0]  # a step reduced the error; so few hands are noisy
    vpip = {n: fit.achieved[n].rates()["vpip"] for n in fit.players}
    assert vpip["Nit"] < vpip["LAG"] < vpip["CallingStation"]
    config = table_config(fit)
    assert [e["id"] for e in config["lineup"]] == ["Nit", "LAG", "CallingStation"]
    SimulationConfig(**config)  # loads as a simulation config


def test_fit_rejects_regressions_and_checks_the_kept_settings(monkeypatch):
    from types import SimpleNamespace
    from pokerlab.history import fitting

    observed = []
    scores = iter([.10, .15, .08, .16, .11])
    def simulate(config, progress):
        observed.append((config.seed, config.hands, config.lineup[0]["params"].copy()))
        score = next(scores)
        return SimpleNamespace(profiles=SimpleNamespace(players={"p": score, "q": score}))

    monkeypatch.setattr(fitting, "run_batch", simulate)
    monkeypatch.setattr(fitting, "targets", lambda *_: {})
    monkeypatch.setattr(fitting, "initial_params", lambda _: {"call_range": 0, "bet_frequency": 0})
    monkeypatch.setattr(fitting, "adjust", lambda params, *_: {k: v+1 for k, v in params.items()})
    monkeypatch.setattr(fitting, "fit_error", lambda goal, value: value)
    profiles = SimpleNamespace(players={"p": None, "q": None}, population=lambda: None)
    fit = fitting.fit_table(profiles, ["p", "q"], hands=100, iterations=3, seed=7)
    assert fit.history == [.10, .15, .08, .16, .11]
    assert all(sample[:2] == (7,100) for sample in observed[:-1])
    assert observed[-1][:2] == (1_000_010,200)
    assert observed[-1][2] == fit.params["p"] == {"call_range": 1, "bet_frequency": 0}
    assert fit.errors["p"] == .11


def test_cli_profile_fit_and_simulate(hands_dir, tmp_path, capsys):
    profiles_path = tmp_path / "profiles.json"
    assert main(["profile", str(hands_dir), "--min-hands", "1", "--out", str(profiles_path)]) == 0
    out = capsys.readouterr().out
    assert "Imported 2 no-limit hold'em hands from 2 files." in out and "Cat" in out
    table = tmp_path / "table.yaml"
    assert main(["fit", str(profiles_path), "--players", "Ann,Cat", "--hands", "200", "--iterations", "1",
                 "--workers", "1", "--out", str(table)]) == 0
    data = yaml.safe_load(table.read_text(encoding="utf-8"))
    assert [e["id"] for e in data["lineup"]] == ["Hero", "Ann", "Cat"]
    assert main(["simulate", "--config", str(table), "--hands", "30", "--chunk-size", "30", "--workers", "1",
                 "--quiet", "--no-export"]) == 0
