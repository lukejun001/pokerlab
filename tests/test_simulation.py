import json

import pytest

from pokerlab.analysis.reporting import agent_table, export, render_report
from pokerlab.cli import main
from pokerlab.simulation.batch import chunk_plan, run_batch
from pokerlab.simulation.configurations import SimulationConfig, list_presets, load_config
from pokerlab.simulation.controller import run_chunk, seat_lineup


def small(**overrides):
    base = {"hands": 120, "chunk_size": 40, "workers": 1, "strict": True}
    return load_config(None, {**base, **overrides})


def summaries(result):
    """Everything except wall-clock timing."""
    out = {}
    for agent_id, stats in result.stats.agents.items():
        summary = stats.summary(result.config.big_blind)
        summary.pop("avg_decision_ms")
        out[agent_id] = summary
    return out


def test_chunk_plan():
    assert chunk_plan(10, 4) == [(0, 0, 4), (1, 4, 4), (2, 8, 2)]


def test_batch_runs_and_conserves_chips():
    result = run_batch(small(), progress=False)
    t = result.stats.table
    assert t.hands == 120
    assert t.stalled_hands == t.engine_errors == t.invalid_actions == 0
    assert sum(s.net for s in result.stats.agents.values()) == -t.rake
    assert all(s.hands == 120 for s in result.stats.agents.values())


def test_seed_reproducibility_and_worker_independence():
    a = run_batch(small(seed=9), progress=False)
    b = run_batch(small(seed=9), progress=False)
    c = run_batch(small(seed=9, workers=3), progress=False)
    d = run_batch(small(seed=10), progress=False)
    assert summaries(a) == summaries(b)
    assert {k: v["net_chips"] for k, v in summaries(a).items()} == {k: v["net_chips"] for k, v in summaries(c).items()}
    assert summaries(a) != summaries(d)


def test_matched_rake_comparison_differs_only_by_rake():
    """Same seed with and without rake: identical decisions, so each player's
    net difference equals the rake attributed to them. (Pro-rata attribution of
    a split pot's odd chips can be off by a fraction of a chip.)"""
    no_rake = run_batch(small(seed=3, rake={"percentage": 0.0, "cap": None}), progress=False)
    raked = run_batch(small(seed=3, rake={"percentage": 0.05, "cap": 150}), progress=False)
    assert raked.stats.table.decisions == no_rake.stats.table.decisions
    assert raked.stats.table.rake > 0
    for agent_id, s in raked.stats.agents.items():
        assert abs(s.net + s.rake_attributed - no_rake.stats.agents[agent_id].net) < 1.0
    total_attributed = sum(s.rake_attributed for s in raked.stats.agents.values())
    assert total_attributed == pytest.approx(raked.stats.table.rake)


def test_button_rotation_and_independent_stacks():
    config = small(hands=18, chunk_size=18, hand_log=True)
    records = []
    import pokerlab.simulation.controller as controller

    original = controller.play_hand

    def spy(**kwargs):
        records.append((kwargs["hand_id"], kwargs["button_seat"], dict(kwargs["stacks"])))
        return original(**kwargs)

    controller.play_hand = spy
    try:
        run_chunk(config, 0, 0, 18)
    finally:
        controller.play_hand = original
    assert [button for _, button, _ in records] == [h % 9 for h in range(18)]
    assert all(set(stacks.values()) == {5000} for _, _, stacks in records)


def test_continuous_mode_rebuys_and_conservation():
    config = small(mode="continuous", hands=300, chunk_size=300, rebuy_below_bb=60, rebuy_to_bb=100)
    result = run_batch(config, progress=False)  # the controller asserts session conservation every hand
    t = result.stats.table
    assert t.hands == 300 and t.rebuy_chips > 0
    assert sum(s.rebuys for s in result.stats.agents.values()) > 0


def test_continuous_mode_without_rebuys_sits_out_busted_players():
    config = small(mode="continuous", hands=400, chunk_size=400, rebuy_enabled=False,
                   lineup=[{"type": "Maniac"}, {"type": "Maniac"}, {"type": "CallingStation"}])
    result = run_batch(config, progress=False)
    t = result.stats.table
    assert t.hands == 400 and t.engine_errors == 0
    hands = [s.hands for s in result.stats.agents.values()]
    assert min(hands) < 400 or t.session_resets > 0


def test_seat_assignment_modes():
    rotate = small(seat_assignment="rotate")
    assert seat_lineup(rotate, 1)[1]["id"] == "Hero"
    assert seat_lineup(rotate, 9)[0]["id"] == "Hero"
    shuffled = small(seat_assignment="shuffle")
    assert seat_lineup(shuffled, 4) == seat_lineup(shuffled, 4)
    assert sorted(s["id"] for s in seat_lineup(shuffled, 4)) == sorted(s["id"] for s in shuffled.agent_specs())


def test_player_count_and_unique_ids():
    config = small(players=4)
    assert [s["type"] for s in config.agent_specs()] == ["Experimental", "Nit", "TAG", "LAG"]
    eight_tags = small(lineup=[{"type": "Experimental", "id": "Hero"}] + [{"type": "TAG"}] * 8)
    ids = [s["id"] for s in eight_tags.agent_specs()]
    assert ids[1:3] == ["TAG_1", "TAG_2"] and len(set(ids)) == 9
    with pytest.raises(ValueError):
        small(players=10)
    with pytest.raises(ValueError):
        load_config(None, {"not_a_key": 1})


@pytest.mark.parametrize("preset", [p.stem for p in list_presets()])
def test_every_preset_runs(preset):
    config = load_config(preset, {"hands": 30, "chunk_size": 30, "workers": 1, "strict": True})
    result = run_batch(config, progress=False)
    assert result.stats.table.hands == 30
    assert "POKER AI SIMULATION REPORT" in render_report(result)


def test_export_and_report(tmp_path):
    result = run_batch(small(), progress=False)
    out = export(result, tmp_path / "run")
    data = json.loads((out / "summary.json").read_text())
    assert data["table"]["hands_completed"] == 120
    assert (out / "agents.csv").exists() and (out / "positions.csv").exists()
    table = agent_table(result)
    assert set(table.agent) == {s["id"] for s in result.config.agent_specs()}
    report = render_report(result)
    assert "Net bb/100" in report and "Hands per second" in report


def test_cli_simulate(tmp_path, capsys):
    code = main(["simulate", "--hands", "40", "--players", "6", "--seed", "4", "--quiet",
                 "--chunk-size", "20", "--out", str(tmp_path / "cli")])
    assert code == 0
    out = capsys.readouterr().out
    assert "Hands completed:   40" in out
    assert (tmp_path / "cli" / "summary.json").exists()


def test_cli_strategy_override(capsys):
    assert main(["simulate", "--hands", "20", "--quiet", "--no-export", "--strategy", "archetype:Nit",
                 "--rake", "0"]) == 0
    assert "Rake:              none" in capsys.readouterr().out


@pytest.mark.parametrize("flag, expected", [("4", 0.04), ("0.5", 0.005), ("1", 0.01)])
def test_cli_rake_is_always_a_percentage(tmp_path, flag, expected):
    out = tmp_path / "rake"
    assert main(["simulate", "--hands", "10", "--chunk-size", "10", "--quiet", "--rake", flag,
                 "--out", str(out)]) == 0
    data = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert data["table"]["rake"]["percentage"] == pytest.approx(expected)


def test_cli_rejects_rake_over_100():
    with pytest.raises(SystemExit):
        main(["simulate", "--hands", "10", "--quiet", "--no-export", "--rake", "150"])


def test_presets_ship_inside_the_package():
    import pokerlab
    from pathlib import Path

    from pokerlab.simulation.configurations import CONFIG_DIR

    assert CONFIG_DIR.parent == Path(pokerlab.__file__).resolve().parent
    assert {p.stem for p in list_presets()} >= {"default", "zero_rake", "continuous_session"}


def test_report_headers_are_ascii():
    render_report(run_batch(small(hands=40), progress=False)).encode("ascii")


def test_duplicate_mode_plays_every_seat_of_every_deal():
    config = small(players=3, hands=60, chunk_size=30, duplicate=True)
    result = run_batch(config, progress=False)
    assert result.stats.table.hands == 180
    for stats in result.stats.agents.values():
        assert stats.hands == 180
        assert {seat: b.hands for seat, b in stats.by_seat.items()} == {0: 60, 1: 60, 2: 60}
        assert stats.duplicate_deals == 60
    assert sum(s.net for s in result.stats.agents.values()) == -result.stats.table.rake
    assert "Duplicate:" in render_report(result)


def test_duplicate_mode_is_deterministic_across_workers():
    one = run_batch(small(players=3, hands=80, chunk_size=20, duplicate=True), progress=False)
    many = run_batch(small(players=3, hands=80, chunk_size=20, duplicate=True, workers=3), progress=False)
    assert summaries(one) == summaries(many)


def test_uneven_stacks_stay_with_the_seats_of_a_deal(tmp_path):
    config = small(players=3, hands=60, chunk_size=20, duplicate=True, stack_range_bb=[10, 200], hand_log=True)
    dealt = [config.deal_stacks(h) for h in range(60)]
    assert dealt == [config.deal_stacks(h) for h in range(60)] and len({tuple(d.values()) for d in dealt}) == 60
    sizes = [s / config.big_blind for d in dealt for s in d.values()]
    assert min(sizes) >= 10 and max(sizes) <= 200 and sum(s < 45 for s in sizes) in range(65, 116)  # about half of 180
    result = run_batch(config, progress=False, log_dir=tmp_path)
    logged = [json.loads(line) for f in tmp_path.rglob("hands_chunk_*.jsonl") for line in open(f, encoding="utf-8")]
    assert len(logged) == 180
    for hand in logged:
        assert {int(s): v for s, v in hand["stacks"].items()} == dealt[hand["hand"]]
    assert sum(s.net for s in result.stats.agents.values()) == -result.stats.table.rake
    assert "stacks 10 to 200bb" in render_report(result)
    for bad in ({"stack_range_bb": [200, 10]}, {"stack_range_bb": [10]}, {"stack_range_bb": [10, 200], "mode": "continuous"}):
        with pytest.raises(ValueError):
            small(**bad)


def test_duplicate_requires_independent_mode():
    with pytest.raises(ValueError):
        small(duplicate=True, mode="continuous")


def test_batch_collects_agent_diagnostics():
    from pokerlab.simulation.configurations import SimulationConfig

    config = SimulationConfig(name="diag", hands=2, players=2, workers=1, duplicate=True,
                              rake={"percentage": 0, "cap": None},
                              lineup=[{"type": "Experimental", "id": "Hero",
                                       "params": {"strategy": "gto?postflop_iterations=20&flop_samples=6"}},
                                      {"type": "TAG", "id": "TAG"}])
    result = run_batch(config, progress=False)
    assert result.diagnostics["Hero"]["decisions"] > 0
    assert result.diagnostics["TAG"] == {}


def test_an_experiment_can_be_shared_between_computers(tmp_path, capsys):
    from pokerlab.simulation.parts import add_up

    config = {"hands": 60, "chunk_size": 10, "players": 2, "duplicate": True, "luck_adjust": True,
              "rake": {"percentage": 0, "cap": None}, "lineup": [{"type": "TAG", "id": "A"}, {"type": "LAG", "id": "B"}]}
    path = tmp_path / "experiment.json"
    path.write_text(json.dumps({"name": "x", "configs": [config, {**config, "seed": 7}]}), encoding="utf-8")
    saved = []
    for part in (1, 2, 3):
        assert main(["part", f"{part}/3", "--experiment", str(path)]) == 0
        saved.append(tmp_path / f"{part}.txt")
        saved[-1].write_text("a note\n" + capsys.readouterr().out, encoding="utf-8")
    lines = [line for f in saved for line in f.read_text(encoding="utf-8").splitlines()]
    assert sum(line.startswith("{") for line in lines) == 12
    first = [json.loads(line) for line in saved[0].read_text(encoding="utf-8").splitlines()[1:]]
    assert [(r["chunk"], r["config"]) for r in first] == [(0, 0), (1, 1), (3, 0), (4, 1)]  # the configs take turns
    for i, seed in ((0, 42), (1, 7)):
        whole = run_batch(SimulationConfig(**{**config, "seed": seed}), progress=False).stats.agents["A"].summary(50)
        mine = next(r for r in add_up(lines + lines[:3]) if (r["config"], r["agent"]) == (i, "A"))  # one came twice
        assert mine["hands"] == 120 and mine["chunks"] == 6
        assert mine["bb100"] == pytest.approx(whole["adjusted_bb100"])
        assert mine["ci95"] == pytest.approx(1.96 * whole["adjusted_bb100_std_error"])
    assert main(["part", "--sum", *map(str, saved)]) == 0 and "config 1, B" in capsys.readouterr().out
    with pytest.raises(ValueError, match="different experiments"):
        add_up([lines[1], lines[2].replace(json.loads(lines[2])["mark"], "0" * 12)])


def test_the_second_computers_work_is_allowed_and_fits_its_log():
    from pathlib import Path

    from pokerlab.simulation.batch import chunk_plan
    from pokerlab.simulation.jobs import check
    from pokerlab.simulation.parts import load

    root, lines = Path(__file__).parent.parent, 0
    for name, *args in check(json.loads((root / "experiments" / "second-pc.json").read_text(encoding="utf-8"))):
        if name == "part":
            _, _, configs = load(root / args[args.index("--experiment") + 1])
            lines += sum(len(chunk_plan(c.hands, c.chunk_size)) for c in configs)
    assert lines * 3500 < 1024 * 1024  # a line is up to 3.5 kB, and the job's log ends at 1 MB


def test_a_job_runs_offline_work_only(tmp_path, capsys):
    from pokerlab.simulation.jobs import check

    experiment, job = tmp_path / "x.json", tmp_path / "job.json"
    experiment.write_text(json.dumps({"name": "x", "configs": [{"hands": 4, "chunk_size": 2, "players": 2, "lineup": [
        {"type": "TAG", "id": "A"}, {"type": "LAG", "id": "B"}]}]}), encoding="utf-8")
    job.write_text(json.dumps({"steps": [["part", "1/1", "--experiment", str(experiment)]]}), encoding="utf-8")
    assert main(["job", str(job)]) == 0
    assert capsys.readouterr().out.count('"experiment": "x"') == 2
    for step in (["slumbot"], ["pokerth"], ["table"], ["realization"], ["realization", "--out", "pokerlab/x.json"],
                 ["realization", "--out", "results/../x.json"], ["attack", "--out=x.json"], ["attack", "--ou", "x.json"]):
        with pytest.raises(ValueError):
            check({"steps": [step]})
    with pytest.raises(ValueError):
        check({"steps": [["part", "1/1"]], "show": ["C:/secret.json"]})


def test_progress_within_a_chunk_changes_nothing(capsys, monkeypatch):
    """One chunk can take an hour where bots solve: a log hears from it before it is done."""
    from pokerlab.simulation import batch

    config = small(hands=12, chunk_size=12, duplicate=True)
    quiet = batch.run_batch(config, progress=False)
    assert not capsys.readouterr().err
    monkeypatch.setattr(batch, "LOG_EVERY", -1.0)  # a line before every hand
    told = batch.run_batch(config, progress=True)
    total = 12 * config.players
    done = [int(line.split("/")[0]) for line in capsys.readouterr().err.splitlines() if "/s" in line]
    assert done == list(range(1, total + 1))
    assert summaries(told) == summaries(quiet)


def test_progress_with_two_workers_counts_every_hand_once(capsys, monkeypatch):
    from pokerlab.simulation import batch

    config = small(hands=40, chunk_size=10, duplicate=True, workers=2)
    monkeypatch.setattr(batch, "LOG_EVERY", 0.02)
    told = batch.run_batch(config, progress=True)
    total = 40 * config.players
    done = [int(line.split("/")[0]) for line in capsys.readouterr().err.splitlines() if "/s" in line]
    assert done == sorted(done) and done[-1] == total
    assert summaries(told) == summaries(batch.run_batch(small(hands=40, chunk_size=10, duplicate=True), progress=False))
