"""Command-line interface: ``python -m pokerlab <command>``."""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import yaml

from pokerlab.analysis.reporting import agent_table, default_output_dir, export, render_report
from pokerlab.simulation.batch import run_batch
from pokerlab.simulation.configurations import list_presets, load_config

SUITE = [
    ("A", "zero_rake"),
    ("B", "rake_comparison"),
    ("C", "tight_table"),
    ("D", "aggressive_table"),
    ("E", "mixed_table"),
    ("F", "position_benchmark"),
]


def _overrides(args: argparse.Namespace) -> dict:
    rake = {}
    if args.rake is not None:
        if not 0 <= args.rake <= 100:
            raise SystemExit(f"--rake {args.rake}: give a percentage between 0 and 100, e.g. 4 for 4%")
        rake["percentage"] = args.rake / 100
    if args.rake_cap is not None:
        rake["cap"] = None if args.rake_cap < 0 else args.rake_cap
    overrides = {
        "hands": args.hands,
        "players": args.players,
        "seed": args.seed,
        "workers": args.workers,
        "chunk_size": args.chunk_size,
        "mode": args.mode,
        "small_blind": args.small_blind,
        "big_blind": args.big_blind,
        "starting_stack_bb": args.stack_bb,
        "seat_assignment": args.seats,
        "rake": rake or None,
        "hand_log": True if args.hand_log else None,
        "strict": True if args.strict else None,
        "duplicate": True if args.duplicate else None,
        "luck_adjust": args.luck_adjust,
    }
    if args.strategy:
        overrides["_strategy"] = args.strategy
    return overrides


def _apply_strategy(config, strategy: str | None):
    if strategy:
        for entry in config.lineup:
            if entry["type"] == "Experimental":
                entry.setdefault("params", {})["strategy"] = strategy
    return config


def _add_run_options(p: argparse.ArgumentParser) -> None:
    p.add_argument("--hands", type=int)
    p.add_argument("--players", type=int, help="2-9; trims or extends the lineup")
    p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=int, help="parallel processes (0 = all cores)")
    p.add_argument("--chunk-size", type=int, help="hands per independent chunk")
    p.add_argument("--mode", choices=["independent", "continuous"])
    p.add_argument("--small-blind", type=int)
    p.add_argument("--big-blind", type=int)
    p.add_argument("--stack-bb", type=float, help="starting stack in big blinds")
    p.add_argument("--seats", choices=["fixed", "rotate", "shuffle"], help="seat assignment per chunk")
    p.add_argument("--rake", type=float, help="rake percentage: 4 = 4%%, 0.5 = 0.5%%")
    p.add_argument("--rake-cap", type=int, help="rake cap in chips (-1 = uncapped)")
    p.add_argument("--strategy", help="experimental agent strategy: equity | archetype:TAG | module:Class")
    p.add_argument("--out", help="output directory (default results/<name>_<timestamp>)")
    p.add_argument("--no-export", action="store_true", help="skip writing CSV/JSON results")
    p.add_argument("--hand-log", action="store_true", help="write every hand to JSONL (large)")
    p.add_argument("--strict", action="store_true", help="fail on any agent or engine error")
    p.add_argument("--duplicate", action="store_true",
                   help="play every deal once per seat rotation (much smaller error bars)")
    p.add_argument("--luck-adjust", nargs="?", const=True, choices=["choices"],
                   help="also report results with board-card and own-sampling luck removed (no rake); with "
                        "'choices', the luck of everybody's choices (tables of three to six solver bots)")
    p.add_argument("--quiet", action="store_true", help="no progress output")


def cmd_simulate(args: argparse.Namespace) -> int:
    overrides = _overrides(args)
    strategy = overrides.pop("_strategy", None)
    config = _apply_strategy(load_config(args.config or args.preset, overrides), strategy)
    out = Path(args.out) if args.out else default_output_dir(config.name, config.output_dir)
    print(f"Running '{config.name}': {config.hands:,} hands, {config.players} players, "
          f"seed {config.seed}, workers {config.workers or 'all'}", file=sys.stderr)
    result = run_batch(config, progress=not args.quiet, log_dir=out / "hands" if config.hand_log else None)
    print(render_report(result))
    if not args.no_export:
        export(result, out)
        print(f"\nResults written to {out}/ (summary.json, agents.csv, positions.csv, seats.csv)")
    return 0


def cmd_suite(args: argparse.Namespace) -> int:
    overrides = _overrides(args)
    strategy = overrides.pop("_strategy", None)
    base_out = Path(args.out) if args.out else default_output_dir("suite")
    rows = []
    for letter, preset in SUITE:
        config = _apply_strategy(load_config(preset, overrides), strategy)
        print(f"\n[{letter}] {config.name}: {config.hands:,} hands", file=sys.stderr)
        result = run_batch(config, progress=not args.quiet)
        if args.verbose:
            print(render_report(result))
        if not args.no_export:
            export(result, base_out / f"{letter}_{config.name}")
        table = agent_table(result)
        hero = table[table.archetype == "Experimental"].iloc[0]
        rows.append((letter, config.name, result, hero))

    print("\nEXPERIMENT SUITE: experimental agent results")
    header = f"{'':<3}{'experiment':<22}{'hands':>9}{'net bb/100':>12}{'95% CI':>20}{'gross':>9}{'rake':>7}{'h/s':>7}"
    print(header)
    print("-" * len(header))
    for letter, name, result, hero in rows:
        ci = f"[{hero.bb100_ci95_low:+.1f}, {hero.bb100_ci95_high:+.1f}]"
        print(f"{letter:<3}{name:<22}{hero.hands:>9,}{hero.net_bb100:>+12.2f}{ci:>20}{hero.gross_bb100:>+9.2f}"
              f"{hero.rake_attributed_bb100:>7.1f}{result.hands / result.elapsed:>7.0f}")
    print("\nA and B use the same seed, so cards and (in independent mode) every decision match hand for hand;")
    print("their difference isolates the cost of rake. Intervals that include 0 are not evidence of an edge.")
    if not args.no_export:
        print(f"Results written to {base_out}/")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    for path in list_presets():
        config = load_config(str(path))
        kinds = ", ".join(e["type"] for e in config.lineup)
        print(f"{path.stem:<22} {config.hands:>8,} hands  rake {config.rake.get('percentage', 0):.0%}  [{kinds}]")
    return 0


def cmd_profile(args: argparse.Namespace) -> int:
    from pokerlab.history.phh import ImportReport, load_hands
    from pokerlab.history.profiles import ProfileSet
    from pokerlab.history.report import render_import, render_profiles

    report = ImportReport()
    started = time.perf_counter()
    print(f"Importing {', '.join(args.paths)} ...", file=sys.stderr)
    profiles = ProfileSet().add_all(load_hands(args.paths, report))
    print(f"  done in {time.perf_counter() - started:.0f}s", file=sys.stderr)
    print(render_import(report))
    if not report.hands:
        return 1
    print()
    print(render_profiles(profiles, args.min_hands, args.top))
    out = Path(args.out) if args.out else Path("results") / f"profiles_{time.strftime('%Y%m%d_%H%M%S')}.json"
    profiles.save(out, sources=args.paths)
    print(f"\nProfiles written to {out} (next: python -m pokerlab fit {out})")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    from pokerlab.history.fitting import fit_table, table_config
    from pokerlab.history.profiles import ProfileSet
    from pokerlab.history.report import render_fit

    profiles = ProfileSet.load(args.profiles)
    if args.players:
        players = [name.strip() for name in args.players.split(",") if name.strip()]
    else:
        seats = 9 - args.hero
        players = [p.name for p in profiles.ranked(args.min_hands)][: min(args.top, seats)]
        if not players:
            print(f"no player has {args.min_hands:,}+ hands; lower --min-hands or name --players", file=sys.stderr)
            return 1
    print(f"Fitting {', '.join(players)}{' + Hero' if args.hero else ''}: "
          f"baseline and up to {args.iterations} proposals of {args.hands:,} hands, then a check run", file=sys.stderr)
    fit = fit_table(profiles, players, hero=args.hero, hands=args.hands, iterations=args.iterations,
                    seed=args.seed, workers=args.workers, progress=lambda line: print(line, file=sys.stderr))
    print(render_fit(fit))
    out = Path(args.out) if args.out else Path("results") / f"{args.name}_{time.strftime('%Y%m%d_%H%M%S')}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# Fitted from {args.profiles}: {', '.join(players)}.\n"
              f"# Check-run mean error {100 * fit.history[-1]:.1f} percentage points. Run it with:\n"
              f"#   python -m pokerlab simulate --config {out.as_posix()}\n")
    out.write_text(header + yaml.safe_dump(table_config(fit, name=args.name), sort_keys=False), encoding="utf-8")
    print(f"\nTable config written to {out}")
    print(f"Run it: python -m pokerlab simulate --config {out.as_posix()}")
    return 0


def tactic_breakdown(diagnostics: dict[str, float], big_blind: float, top: int = 8) -> list[str]:
    """Lines describing where a best-response opponent won its chips (from LBR's ``net:<tag>`` counters)."""
    total = diagnostics.get("hands:all", 0)
    if not total:
        return []
    rows = []
    for key, net in diagnostics.items():
        if key.startswith("net:") and key != "net:all":
            tag = key[4:]
            hands = diagnostics.get(f"hands:{tag}", 0)
            rows.append((net, tag, hands))
    rows.sort(reverse=True)
    lines = [f"    LBR overall: {100 * diagnostics.get('net:all', 0) / big_blind / total:+.1f} bb/100 over {total:,.0f} hands"]
    for net, tag, hands in rows[:top]:
        lines.append(f"    {tag:<26} {hands:>6.0f} hands ({100 * hands / total:4.1f}%)  "
                     f"{100 * net / big_blind / total:+8.1f} bb/100 of all hands, {net / big_blind / max(hands, 1):+6.2f} bb/hand")
    return lines


def cmd_bench(args: argparse.Namespace) -> int:
    import json

    from pokerlab.simulation.configurations import SimulationConfig

    from pokerlab.strategies.base import split_specs

    strategies = split_specs(args.strategies)
    villains = split_specs(args.villains)
    extra = {}
    if args.table:  # villains may also be ids from a fitted table config
        for entry in load_config(args.table).lineup:
            extra[entry["id"] if "id" in entry else entry["type"]] = entry
    out = Path(args.out) if args.out else None
    rows = json.loads(out.read_text(encoding="utf-8")) if out and out.exists() else []  # resume
    done = {(r["strategy"], r["villain"]) for r in rows}
    print(f"Heads-up duplicate benchmark: {args.deals:,} deals ({2 * args.deals:,} hands) per match, "
          f"{args.stack_bb:g}bb, no rake", file=sys.stderr)
    for strategy in strategies:
        for villain in villains:
            if (strategy, villain) in done:
                print(f"  {strategy:>10} vs {villain:<16} (already in {out}, skipped)", file=sys.stderr)
                continue
            opponent = dict(extra.get(villain, {"type": villain}))
            if villain.startswith("strategy:"):  # another Hero strategy as the opponent (self-play)
                opponent = {"type": "Experimental", "params": {"strategy": villain.split(":", 1)[1]}}
            if villain in ("LBR", "LBR-call", "LBR-deep"):  # best response to this very strategy
                opponent = {"type": "LBR", "params": {"target": strategy, "deep": villain == "LBR-deep",
                                                      "preflop": "call" if villain == "LBR-call" else "target"}}
            opponent["id"] = villain
            config = SimulationConfig(
                name=f"bench_{strategy}_vs_{villain}", hands=args.deals, seed=args.seed, players=2,
                starting_stack_bb=args.stack_bb, rake={"percentage": 0.0, "cap": None}, duplicate=True,
                luck_adjust=not args.raw,
                chunk_size=args.chunk_size, workers=args.workers, chunk_timeout_s=args.chunk_timeout,
                lineup=[{"type": "Experimental", "id": "Hero", "params": {"strategy": strategy}}, opponent],
            )
            result = run_batch(config, progress=args.progress)
            hero = result.stats.agents["Hero"].summary(config.big_blind)
            adjusted = hero["adjusted_bb100"] is not None
            row = {"strategy": strategy, "villain": villain, "hands": hero["hands"],
                   "raw_bb100": hero["net_bb100"], "raw_ci95": 1.96 * hero["bb100_std_error"],
                   "bb100": hero["adjusted_bb100"] if adjusted else hero["net_bb100"],
                   "ci95": 1.96 * (hero["adjusted_bb100_std_error"] if adjusted else hero["bb100_std_error"]),
                   "luck_adjusted": adjusted, "seconds": result.elapsed,
                   "diagnostics": result.diagnostics}
            rows.append(row)
            if out:  # save after every match so an interrupted run can resume
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(rows, indent=1), encoding="utf-8")
            print(f"  {strategy:>10} vs {villain:<16} {row['bb100']:+8.1f} +/- {row['ci95']:5.1f} bb/100"
                  f"{' (raw %+.1f +/- %.1f)' % (row['raw_bb100'], row['raw_ci95']) if adjusted else ''}"
                  f"  ({result.elapsed:.0f}s)", file=sys.stderr)
            for line in tactic_breakdown(result.diagnostics.get(villain, {}), config.big_blind):
                print(line, file=sys.stderr)
    header = f"{'strategy':<12}" + "".join(f"{v[:14]:>16}" for v in villains)
    print(header)
    print("-" * len(header))
    for strategy in strategies:
        cells = [next(r for r in rows if r["strategy"] == strategy and r["villain"] == v) for v in villains]
        print(f"{strategy:<12}" + "".join(f"{c['bb100']:>+8.1f} +/-{c['ci95']:>4.0f}" for c in cells))
    print("bb/100 for Hero with 95% intervals (per-deal duplicate errors"
          + ("; luck-adjusted)." if not args.raw else ")."))
    if out:
        print(f"Results written to {out}")
    return 0


def cmd_attack(args: argparse.Namespace) -> int:
    import json

    from pokerlab.agents.sparring import ATTACKS, attack_lineup
    from pokerlab.simulation.configurations import SimulationConfig
    from pokerlab.strategies.base import parse_spec

    STORED = (("blueprint", {}), ("blueprint", {"resolve": False}))
    attacks = [a.strip() for a in args.attacks.split(",")] if args.attacks else [
        a for a in ATTACKS if args.attacker or a != "trained"]
    rows = []
    print(f"One attacker against {args.players - 1} copies of {args.target!r}: {args.deals:,} deals "
          f"({args.players * args.deals:,} hands) per attack, 100bb, no rake", file=sys.stderr)
    for attack in attacks:
        config = SimulationConfig(
            name=f"attack_{attack}", hands=args.deals, seed=args.seed, players=args.players, starting_stack_bb=100,
            rake={"percentage": 0.0, "cap": None}, duplicate=True, chunk_size=args.chunk_size,
            # Everybody's choices are only worth taking out where the stored strategy is what is played.
            luck_adjust="choices" if parse_spec(args.target) in STORED else True,
            workers=args.workers, chunk_timeout_s=24 * 3600,
            lineup=attack_lineup(args.target, attack, args.attacker, args.players))
        result = run_batch(config, progress=args.progress)
        won = result.stats.agents["Attacker"].summary(config.big_blind)
        rows.append({"target": args.target, "attack": attack, "hands": won["hands"], "raw_bb100": won["net_bb100"],
                     "raw_ci95": 1.96 * won["bb100_std_error"], "bb100": won["adjusted_bb100"],
                     "ci95": 1.96 * won["adjusted_bb100_std_error"], "seconds": result.elapsed,
                     "diagnostics": result.diagnostics})
        print(f"{attack:<10} wins {rows[-1]['bb100']:+7.1f} +/- {rows[-1]['ci95']:5.1f} bb/100 from {args.target}")
        for line in tactic_breakdown(result.diagnostics.get("Attacker", {}), config.big_blind):
            print(line)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def live_threads() -> None:
    """One table with people waiting: let a solve use a few of the processor's cores."""
    from pokerlab.solver.cores import use_threads

    use_threads(max(1, min(6, (os.cpu_count() or 1) // 3)))


def cmd_table(args: argparse.Namespace) -> int:
    import webbrowser

    from pokerlab.table.game import BOTS, Table
    from pokerlab.table.server import serve, share

    kinds = [k.strip() for k in args.bots.split(",") if k.strip() and k.strip() != "none"]
    if unknown := [k for k in kinds if k not in BOTS]:
        raise SystemExit(f"--bots {unknown[0]}: choose from {', '.join(BOTS)} or none")
    if len(kinds) >= args.seats:
        raise SystemExit(f"{len(kinds)} bots leave no seat for you at a table of {args.seats}")
    live_threads()
    table = Table(args.seats, args.stack_bb, args.think, out=args.out or f"results/table_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")
    for kind in kinds:
        table.add_bot(kind)
    server, tunnel = serve(table, args.port), None
    mine = f"{table.invite}.{table.host}"
    try:
        if args.share:
            print("Opening an address for friends...", flush=True)
            try:
                tunnel = share(table, server.server_port)
            except RuntimeError as exc:
                raise SystemExit(str(exc)) from None
            print(f"\n  For friends:  {table.invite}")
        print(f"  For you:      {mine}\n\nKeep your own link to yourself: it can add and remove players. "
              "Press Ctrl+C to close the table.", flush=True)
        if args.open:
            webbrowser.open(mine)
        table.run()
    except KeyboardInterrupt:
        print("Table closed.")
    finally:
        table.close()
        server.shutdown()
        if tunnel:
            tunnel.terminate()
    return 0


def cmd_pokerth(args: argparse.Namespace) -> int:
    import secrets
    import webbrowser

    from pokerlab.agents import create_agent
    from pokerlab.connectors.pokerth import PokerTHError
    from pokerlab.connectors.pokerth_host import Host
    from pokerlab.table.game import BOTS
    from pokerlab.table.server import open_tunnel

    kinds = [k.strip() for k in args.bots.split(",") if k.strip()]
    if unknown := [k for k in kinds if k not in BOTS]:
        raise SystemExit(f"--bots {unknown[0]}: choose from {', '.join(BOTS)}")
    if not 0 < len(kinds) < args.seats:
        raise SystemExit(f"a table of {args.seats} takes 1 to {args.seats - 1} bots")
    live_threads()
    bots = {}
    for kind in kinds:
        _, base, strategy = BOTS[kind]
        name = next(n for n in (base, *(f"{base} {k}" for k in range(2, 9))) if n not in bots)
        bots[name] = lambda name=name, strategy=strategy: create_agent(
            "Experimental", name, secrets.token_hex(8), {"strategy": strategy})
    print("Opening the table...", flush=True)
    host = tunnel = None
    try:
        host = Host(bots, seats=args.seats, stack_bb=args.stack_bb, think=args.think, port=args.port,
                    out=Path(args.out or f"results/pokerth_{time.strftime('%Y%m%d_%H%M%S')}.jsonl"))
        if args.share:
            tunnel, address = open_tunnel(host.port)
            print(f"\n  For friends:  {host.link(address)}")
        print(f"  For you:      {host.link()}\n\nThe first to join gets the Start button. Press Ctrl+C to close the table.",
              flush=True)
        if args.open:
            webbrowser.open(host.link())
        while host.open:
            time.sleep(0.5)
        print("The PokerTH server or web page stopped.", file=sys.stderr)
        return 1
    except (PokerTHError, RuntimeError) as exc:
        raise SystemExit(str(exc)) from None
    except KeyboardInterrupt:
        print("Table closed.")
    finally:
        if host:
            host.close()
        if tunnel:
            tunnel.terminate()
    return 0


def cmd_part(args: argparse.Namespace) -> int:
    import json

    from pokerlab.simulation.parts import add_up, play_part

    if args.sum:
        for r in add_up(line for f in args.sum for line in Path(f).read_text(encoding="utf-8").splitlines()):
            print(f"config {r['config']}, {r['agent']:<20} {r['bb100']:+8.1f} +/- {r['ci95']:5.1f} bb/100 "
                  f"({r['hands']:,} hands, {r['chunks']} chunks)")
        return 0
    try:
        part, parts = (int(x) for x in (args.part or "").split("/"))
    except ValueError:
        raise SystemExit("say which part to play, for example 2/4") from None
    for result in play_part(args.experiment, part, parts, args.workers):
        print(json.dumps(result), flush=True)
    return 0


def cmd_job(args: argparse.Namespace) -> int:
    from pokerlab.simulation.jobs import run_file

    return run_file(args.file)


def cmd_slumbot(args: argparse.Namespace) -> int:
    import json

    from pokerlab.agents import create_agent
    from pokerlab.connectors.slumbot import SlumbotSession, summarize

    agent = create_agent("Experimental", "Hero", args.seed, {"strategy": args.strategy})
    print(f"Playing {args.hands:,} hands against Slumbot (slumbot.com) with strategy {args.strategy!r}",
          file=sys.stderr)

    def save(outcomes):
        if args.out:
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({"strategy": args.strategy, "summary": summarize(outcomes),
                                       "hands": [o.__dict__ for o in outcomes]}, indent=1), encoding="utf-8")

    def progress(done, outcomes):
        if done % 10 == 0 or done == args.hands:
            s = summarize(outcomes)
            extra = (f", baseline {s['baseline_bb100']:+.1f}, minus baseline {s['minus_baseline_bb100']:+.1f} "
                     f"(SE {s['minus_baseline_se']:.1f})" if "baseline_bb100" in s else "")
            if "adjusted_bb100" in s:
                extra += f", without luck {s['adjusted_bb100']:+.1f} (SE {s['adjusted_se']:.1f})"
            print(f"  {done:,} hands: {s['bb100']:+.1f} bb/100 (SE {s['bb100_se']:.1f}){extra}", file=sys.stderr)
        if done % 25 == 0:  # an interrupted session keeps what it played
            save(outcomes)

    session = SlumbotSession(agent, pause=args.pause)
    outcomes = session.play(args.hands, progress)
    if session.failed_hands:
        print(f"  {session.failed_hands} hand(s) failed and were dropped; last error: {session.last_error}",
              file=sys.stderr)
    summary = summarize(outcomes)
    print(json.dumps(summary, indent=2))
    save(outcomes)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pokerlab", description="Offline No-Limit Hold'em AI simulation lab")
    sub = parser.add_subparsers(dest="command", required=True)

    sim = sub.add_parser("simulate", help="run one experiment")
    source = sim.add_mutually_exclusive_group()
    source.add_argument("--config", help="path to a YAML/JSON config")
    source.add_argument("--preset", help="name of a bundled preset in pokerlab/configs/ (see `presets`)")
    _add_run_options(sim)
    sim.set_defaults(func=cmd_simulate)

    suite = sub.add_parser("suite", help="run experiments A-F and compare")
    _add_run_options(suite)
    suite.add_argument("--verbose", action="store_true", help="print the full report for each experiment")
    suite.set_defaults(func=cmd_suite)

    prof = sub.add_parser("profile", help="import PHH hand histories and measure every player")
    prof.add_argument("paths", nargs="+", help=".phh/.phhs files or directories (searched recursively)")
    prof.add_argument("--out", help="profiles JSON (default results/profiles_<timestamp>.json)")
    prof.add_argument("--min-hands", type=int, default=100, help="hide players with fewer hands")
    prof.add_argument("--top", type=int, default=25, help="players to show")
    prof.set_defaults(func=cmd_profile)

    fit = sub.add_parser("fit", help="fit Profile agents to players and write a table config")
    fit.add_argument("profiles", help="profiles JSON written by `pokerlab profile`")
    fit.add_argument("--players", help="comma-separated player names (default: most hands first)")
    fit.add_argument("--top", type=int, default=5, help="players to seat when --players is not given")
    fit.add_argument("--min-hands", type=int, default=500, help="minimum hands for automatic selection")
    fit.add_argument("--hero", action=argparse.BooleanOptionalAction, default=True,
                     help="seat the experimental agent too (default on)")
    fit.add_argument("--hands", type=int, default=4000, help="hands per calibration run")
    fit.add_argument("--iterations", type=int, default=5, help="calibration runs")
    fit.add_argument("--seed", type=int, default=7)
    fit.add_argument("--workers", type=int, default=0, help="parallel processes (0 = all cores)")
    fit.add_argument("--name", default="fitted_table", help="experiment name in the config")
    fit.add_argument("--out", help="table config YAML (default results/<name>_<timestamp>.yaml)")
    fit.set_defaults(func=cmd_fit)

    bench = sub.add_parser("bench", help="heads-up duplicate matches: strategies x opponents")
    bench.add_argument("--strategies", default="equity,gto,exploit")
    bench.add_argument("--villains", default="TAG,LAG,CallingStation,Maniac,Nit,Balanced",
                       help="agent types, table ids, LBR / LBR-call / LBR-deep (best response to the strategy) "
                            "or strategy:<name> (e.g. strategy:gto for self-play)")
    bench.add_argument("--table", help="config whose lineup ids can be used as villains (e.g. a fitted table)")
    bench.add_argument("--deals", type=int, default=400, help="deals per match (each is played twice)")
    bench.add_argument("--stack-bb", type=float, default=100)
    bench.add_argument("--chunk-size", type=int, default=25)
    bench.add_argument("--workers", type=int, default=0)
    bench.add_argument("--seed", type=int, default=2027)
    bench.add_argument("--raw", action="store_true", help="report raw results only (no luck adjustment)")
    bench.add_argument("--progress", action="store_true", help="show hands done and ETA during each match")
    bench.add_argument("--chunk-timeout", type=float, default=4 * 3600,
                       help="seconds a chunk may run before the run is declared stalled")
    bench.add_argument("--out", help="results JSON; saved after every match, and an existing file is resumed")
    bench.set_defaults(func=cmd_bench)

    att = sub.add_parser("attack", help="measure how much an attacker wins from a strategy at a full table")
    att.add_argument("--target", default="exploit", help="the strategy under attack (it must play the blueprint)")
    att.add_argument("--attacker", help="best response trained with `python -m pokerlab.solver.blueprint --attack`")
    att.add_argument("--attacks", help="comma-separated: trained (that file), lbr (it, plus a local best response where "
                                       "the target solves live), sizes (lbr, plus odd preflop raises), control (the target itself); default: all that can run")
    att.add_argument("--players", type=int, default=6, choices=range(3, 7))
    att.add_argument("--deals", type=int, default=300, help="deals per attack (each is played once from every seat)")
    att.add_argument("--chunk-size", type=int, default=100, help="deals after which everyone's memory is cleared")
    att.add_argument("--workers", type=int, default=0)
    att.add_argument("--seed", type=int, default=2028)
    att.add_argument("--progress", action=argparse.BooleanOptionalAction, default=True,
                     help="show hands done and ETA (an attack can take many hours)")
    att.add_argument("--out", help="results JSON, saved after every attack")
    att.set_defaults(func=cmd_attack)

    par = sub.add_parser("part", help="play one part of an experiment, to share it between computers")
    par.add_argument("part", nargs="?", help="which part of how many, e.g. 2/4")
    par.add_argument("--experiment", default="experiments/current.json", help="JSON file with the simulations")
    par.add_argument("--workers", type=int, default=1)
    par.add_argument("--sum", nargs="+", metavar="FILE", help="add up the saved output of all parts instead")
    par.set_defaults(func=cmd_part)

    job = sub.add_parser("job", help="do the offline work listed in a file, for a second computer")
    job.add_argument("file", nargs="?", default="experiments/second-pc.json")
    job.set_defaults(func=cmd_job)

    slum = sub.add_parser("slumbot", help="benchmark a strategy against Slumbot's public heads-up API")
    slum.add_argument("--hands", type=int, default=100)
    slum.add_argument("--strategy", default="gto", help="equity | gto | exploit | archetype:TAG | module:Class")
    slum.add_argument("--seed", type=int, default=1)
    slum.add_argument("--pause", type=float, default=0.0, help="seconds to wait between requests")
    slum.add_argument("--out", help="write per-hand results to this JSON file")
    slum.set_defaults(func=cmd_slumbot)

    tab = sub.add_parser("table", help="play against the bots in your browser, with friends if you like (play money)")
    tab.add_argument("--bots", default="exploit", metavar="KINDS",
                     help="comma-separated bots to seat at the start: exploit (the complete bot), steady (it, ignoring habits), "
                          "tag, lag, station (simple ones), or none; the page can add and remove them (default: exploit)")
    tab.add_argument("--seats", type=int, default=6, choices=range(2, 7))
    tab.add_argument("--stack-bb", type=int, default=100, help="big blinds everyone has at least at the start of a hand")
    tab.add_argument("--think", type=float, default=60, help="seconds a person has for a decision")
    tab.add_argument("--port", type=int, default=8765)
    tab.add_argument("--share", action="store_true",
                     help="also open a public address for friends, through a free Cloudflare quick tunnel (needs cloudflared)")
    tab.add_argument("--open", action=argparse.BooleanOptionalAction, default=True, help="open the browser (default on)")
    tab.add_argument("--out", help="JSON-lines file for finished hands, everyone's cards included (default results/table_<time>.jsonl)")
    tab.set_defaults(func=cmd_table)

    pth = sub.add_parser("pokerth", help="open a private PokerTH table with the bots at it (one-time setup: see README)")
    pth.add_argument("--bots", default="exploit", metavar="KINDS",
                     help="comma-separated: exploit (the complete bot), steady (it, ignoring habits), tag, lag, station")
    pth.add_argument("--seats", type=int, default=6, choices=range(2, 7))
    pth.add_argument("--stack-bb", type=int, default=100, help="big blinds everyone starts a game with")
    pth.add_argument("--think", type=int, default=60, choices=range(20, 61), metavar="20-60", help="seconds for a decision")
    pth.add_argument("--port", type=int, default=8780)
    pth.add_argument("--share", action="store_true",
                     help="also open a public address for friends, through a free Cloudflare quick tunnel (needs cloudflared)")
    pth.add_argument("--open", action=argparse.BooleanOptionalAction, default=True, help="open the browser (default on)")
    pth.add_argument("--out", help="JSON-lines file for finished hands as the bots saw them (default results/pokerth_<time>.jsonl)")
    pth.set_defaults(func=cmd_pokerth)

    presets = sub.add_parser("presets", help="list ready-made experiment configs")
    presets.set_defaults(func=cmd_presets)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
