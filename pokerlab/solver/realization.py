"""Measure preflop equity realization with the postflop solver.

The preflop solver values every pot that sees a flop by equity, with the big
blind (out of position) keeping only a share ``r`` of its equity. A single
guess (0.9) is wrong for some lines: the player with the stronger range keeps
more than its equity, whatever its position. This module measures ``r`` per
preflop line instead:

1. solve preflop with the current factors;
2. for every line that reaches a flop without an all-in, take both ranges,
   solve the flop on a sample of boards (``solve_spot``, the same solver the
   GTO strategy plays with) and compare the big blind's expected share of the
   pot with its raw equity share: ``r = EV / (equity * pot)``;
3. move each factor halfway toward its measurement and repeat.

The fixed point is self-consistent with the strategy's own postflop model.
With ``--flop-model`` the flop solves use the learned leaf values
(``solver.leafmodel``), so the factors include turn and river play; with ``--deep-flops``
the turn and river are played out (``solver.deepflop``); otherwise they reflect flop play
only. Results go to ``data/preflop_realization.json``; ``GTOStrategy`` uses
them when the stack depth is listed. Rebuild with::

    python -m pokerlab.solver.realization --stacks 100 200 --classes-only --deep-flops --flops 32
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np

from pokerlab.solver.leafmodel import default_model
from pokerlab.solver.postflop import solve_spot
from pokerlab.solver.preflop import (CLASSES, DEFAULT_REALIZATION, REALIZATION_PATH, PreflopSolution,
                                     leaf_paths, leaf_signature, solve_preflop)
from pokerlab.solver.ranges import expand_classes
from pokerlab.solver.street import Sizing, build_street


def measure(solution: PreflopSolution, flops: int = 16, iterations: int = 80, samples: int = 30,
            seed: int = 0, postflop: Sizing = Sizing(), leaf_model=None) -> dict[str, tuple[float, float]]:
    """``{line: (r, reach weight)}`` for every flop-reaching line of a preflop solution."""
    tree = solution.tree
    out = {}
    for node_id, path in leaf_paths(tree):
        leaf = tree.nodes[node_id]
        r_sb = expand_classes(dict(zip(CLASSES, solution.range_after(path, 0))))
        r_bb = expand_classes(dict(zip(CLASSES, solution.range_after(path, 1))))
        weight = float(r_sb.sum() * r_bb.sum()) / 1326 ** 2
        if weight < 1e-6:
            continue
        pot = leaf.bets[0] + leaf.bets[1]
        behind = (solution.stack - leaf.bets[1], solution.stack - leaf.bets[0])  # postflop: BB first
        rng = random.Random(f"realization-{seed}-{leaf_signature(tree, path)}")
        ev = eq = 0.0
        for _ in range(flops):
            board = tuple(rng.sample(range(52), 3))
            spot = solve_spot(board, (r_bb, r_sb), pot, (0.0, 0.0), behind, 0, postflop, solution.big_blind,
                              iterations=iterations, samples=samples, min_weight=1e-3, leaf_model=leaf_model)
            s = spot.solver
            reach_o = s.ranges[1]
            ev += float(s.ranges[0] @ s._values(0, 0, reach_o, False))
            eq += float(s.ranges[0] @ s.payoffs.equity(0, reach_o)) * pot
        out[leaf_signature(tree, path)] = (ev / eq if eq > 0 else DEFAULT_REALIZATION, weight)
    return out


def consistent_realization(stack_bb: float, rounds: int = 3, flops: int = 16, preflop_iterations: int = 1500,
                           step: float = 0.5, clip: tuple[float, float] = (0.6, 1.3), log=print) -> dict:
    """Iterate solve -> measure -> update; returns the factors and the history of measurements."""
    lines: dict[str, float] = {}
    history = []
    for k in range(rounds):
        started = time.time()
        solution = solve_preflop(stack_bb, iterations=preflop_iterations, lines=lines or None)
        measured = measure(solution, flops=flops, seed=k)
        for line, (r, _) in measured.items():
            old = lines.get(line, DEFAULT_REALIZATION)
            lines[line] = round(float(np.clip(old + step * (r - old), *clip)), 4)
        history.append({line: round(r, 4) for line, (r, _) in measured.items()})
        log(f"  {stack_bb:g}bb round {k + 1}: " + ", ".join(f"{line} {r:.3f}" for line, (r, _) in measured.items())
            + f"  ({time.time() - started:.0f}s)")
    return {"lines": lines, "measured": history, "rounds": rounds, "flops": flops}


def measure_ranges(oop: np.ndarray, ip: np.ndarray, pot: float, behind: float, big_blind: float, rng: random.Random,
                   flops: int = 16, iterations: int = 80, samples: int = 30, postflop: Sizing = Sizing(),
                   leaf_model=None, deep: tuple[int, int, int] | None = None) -> dict[str, np.ndarray]:
    """Each class's flop-solved realization (pot share / equity share) when these class ranges see a flop.

    ``deep``: play the turn and river out, on ``(turn cards, rivers for each, iterations)``."""
    from pokerlab.solver.ranges import combo_classes

    class_of = np.array([CLASSES.index(c) for c in combo_classes()])
    ranges = tuple(expand_classes(dict(zip(CLASSES, r))) for r in (oop, ip))
    ev, eq, mass = (np.zeros((2, len(CLASSES))) for _ in range(3))
    # chips are scaled so that sizes, which are rounded to whole chips, stay fine-grained
    unit = 100.0 / big_blind
    for _ in range(flops):
        board = tuple(rng.sample(range(52), 3))
        stacks = (behind * unit, behind * unit)
        spot = solve_spot(board, ranges, pot * unit, (0.0, 0.0), stacks, 0, postflop, 100.0,
                          iterations=deep[2] if deep else iterations, samples=samples,
                          min_weight=0.005 if deep else 1e-3, leaf_model=leaf_model, deep=deep[:2] if deep else None)
        sv = spot.solver
        if deep:  # equity on the same turns and rivers, so that the luck of the sample cancels
            from pokerlab.solver.deepflop import DeepFlopSolver

            quiet = Sizing(bets=(), raises=(), all_in=False)
            down = DeepFlopSolver(build_street(pot * unit, (0.0, 0.0), stacks, 0, quiet, 100.0), sv.ranges, sv.payoffs,
                                  spot.combos, board, stacks, *deep[:2], turn_sizing=quiet, river_sizing=quiet)
        for p in (0, 1):
            reach_o, own = sv.ranges[1 - p], sv.ranges[p]
            classes = class_of[spot.combos[p]]
            np.add.at(ev[p], classes, own * sv._values(0, p, reach_o, False) / (pot * unit))
            np.add.at(eq[p], classes, own * (down._values(0, p, reach_o, False) / (pot * unit) if deep
                                             else sv.payoffs.equity(p, reach_o)))
            np.add.at(mass[p], classes, own * sv.payoffs.mass(p, reach_o))
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(eq > 0, ev / eq, np.nan)  # same boards on both sides, so board luck cancels
    return {"oop": ratio[0], "ip": ratio[1], "oop_weight": mass[0], "ip_weight": mass[1]}


def move_factors(model: dict, m: dict, reach_oop: np.ndarray, reach_ip: np.ndarray, step: float,
                 min_weight: float = 0.02, clip: tuple[float, float] = (0.2, 3.0)) -> tuple[dict, float]:
    """Move per-class factors toward a measurement; also the mean gap between measured and model shares."""
    oop, ip = np.array(model["oop"], float), np.array(model["ip"], float)
    f_oop, f_ip, e_oop, e_ip = model_shares(oop, ip, reach_oop, reach_ip)
    errors = []
    for factors, want, have, weight in ((oop, m["oop"] * e_oop, f_oop, m["oop_weight"]),
                                        (ip, m["ip"] * e_ip, f_ip, m["ip_weight"])):
        ok = (weight > min_weight * weight.max()) & np.isfinite(want) & np.isfinite(have) & (have > 0)
        factors[ok] = np.clip(factors[ok] * (np.clip(want[ok], 0.01, None) / have[ok]) ** step, *clip)
        errors.append(float(np.average(np.abs(want[ok] - have[ok]), weights=weight[ok])) if ok.any() else 0.0)
    return {"oop": np.round(oop, 4).tolist(), "ip": np.round(ip, 4).tolist()}, float(np.mean(errors))


def measure_classes(solution: PreflopSolution, flops: int = 16, iterations: int = 80, samples: int = 30,
                    seed: int = 0, postflop: Sizing = Sizing(), leaf_model=None,
                    deep: tuple[int, int, int] | None = None) -> dict[str, dict[str, np.ndarray]]:
    """Per heads-up preflop line, ``measure_ranges`` by seat (``sb``/``bb``)."""
    tree = solution.tree
    out = {}
    for node_id, path in leaf_paths(tree):
        leaf = tree.nodes[node_id]
        sb, bb = solution.range_after(path, 0), solution.range_after(path, 1)
        if expand_classes(dict(zip(CLASSES, sb))).sum() * expand_classes(dict(zip(CLASSES, bb))).sum() / 1326 ** 2 < 1e-6:
            continue
        line = leaf_signature(tree, path)
        m = measure_ranges(bb, sb, sum(leaf.bets), solution.stack - max(leaf.bets), solution.big_blind,
                           random.Random(f"realization-classes-{seed}-{line}"), flops, iterations, samples, postflop,
                           leaf_model, deep)
        out[line] = {"sb": m["ip"], "sb_weight": m["ip_weight"], "bb": m["oop"], "bb_weight": m["oop_weight"]}
    return out


def model_shares(sb: np.ndarray, bb: np.ndarray, reach_sb: np.ndarray, reach_bb: np.ndarray):
    """Each class's pot share and raw equity share under the per-class leaf model, against
    the other player's range: ``(share_sb, share_bb, equity_sb, equity_bb)``."""
    from pokerlab.solver.preflop import class_equity, pair_counts

    e, counts = class_equity(), pair_counts()
    win = e * sb[:, None]
    share = win / np.maximum(win + (1 - e) * bb[None, :], 1e-12)
    w_sb = counts * reach_bb[None, :]
    w_bb = counts * reach_sb[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        return ((w_sb * share).sum(1) / w_sb.sum(1), (w_bb * (1 - share)).sum(0) / w_bb.sum(0),
                (w_sb * e).sum(1) / w_sb.sum(1), (w_bb * (1 - e)).sum(0) / w_bb.sum(0))


def consistent_class_realization(stack_bb: float, rounds: int = 4, flops: int = 16, preflop_iterations: int = 1500,
                                 step: float = 0.6, min_weight: float = 0.02, clip: tuple[float, float] = (0.2, 3.0),
                                 log=print, leaf_model=None, deep: tuple[int, int, int] | None = None) -> dict:
    """Calibrate per-class factors so every class's leaf share matches its flop-solved share.

    Factors start at 1 (small blind) and 0.9 (big blind) and move multiplicatively,
    ``factor *= (measured / model) ** step`` with steps shrinking each round; classes a line barely contains keep
    their factor (they are measured once they start playing the line).
    """
    models: dict[str, dict[str, list[float]]] = {}
    history = []
    for k in range(rounds):
        started = time.time()
        solution = solve_preflop(stack_bb, iterations=preflop_iterations, lines=models or None)
        measured = measure_classes(solution, flops=flops, seed=k, leaf_model=leaf_model, deep=deep)
        errors = []
        for line, m in measured.items():
            path = next(p for _, p in leaf_paths(solution.tree) if leaf_signature(solution.tree, p) == line)
            reach_sb, reach_bb = solution.range_after(path, 0), solution.range_after(path, 1)
            model = models.get(line, {"sb": [1.0] * len(CLASSES), "bb": [0.9] * len(CLASSES)})
            sb, bb = np.array(model["sb"]), np.array(model["bb"])
            f_sb, f_bb, e_sb, e_bb = model_shares(sb, bb, reach_sb, reach_bb)
            # target share = measured realization x the class's preflop equity share
            pace = step / (1 + k / 2)  # shrinking steps average out the noise of each round's flops
            for name, factors, want, have, weight in (("sb", sb, m["sb"] * e_sb, f_sb, m["sb_weight"]),
                                                      ("bb", bb, m["bb"] * e_bb, f_bb, m["bb_weight"])):
                ok = (weight > min_weight * weight.max()) & np.isfinite(want) & np.isfinite(have) & (have > 0)
                ratio = np.clip(want[ok], 0.01, None) / have[ok]
                factors[ok] = np.clip(factors[ok] * ratio ** pace, *clip)
                errors.append(float(np.average(np.abs(want[ok] - have[ok]), weights=weight[ok])) if ok.any() else 0.0)
            models[line] = {"sb": np.round(sb, 4).tolist(), "bb": np.round(bb, 4).tolist()}
        history.append(round(float(np.mean(errors)), 4))
        log(f"  {stack_bb:g}bb class round {k + 1}: mean |measured - model| share {history[-1]:.4f}"
            f"  ({time.time() - started:.0f}s)")
    return {"classes": models, "class_errors": history}


def _calibrate(job) -> tuple[float, dict]:
    stack, args = job
    model = default_model() if args.flop_model else None
    log = lambda text: print(text, flush=True)
    entry = {} if args.classes_only else consistent_realization(stack, args.rounds, args.flops, log=log)
    entry.update(consistent_class_realization(stack, args.class_rounds, args.flops, log=log, leaf_model=model,
                                              deep=(12, 2, 60) if args.deep_flops else None))
    return stack, entry


def main(argv: list[str] | None = None) -> None:
    from pokerlab.simulation.batch import worker_pool

    parser = argparse.ArgumentParser(description="measure preflop realization with flop solves")
    parser.add_argument("--stacks", type=float, nargs="+", default=[100.0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--flops", type=int, default=16)
    parser.add_argument("--class-rounds", type=int, default=4)
    parser.add_argument("--classes-only", action="store_true", help="skip the per-line factors")
    parser.add_argument("--flop-model", action="store_true", help="value flop leaves with the learned model")
    parser.add_argument("--deep-flops", action="store_true", help="play the turn and river out (slower, more accurate)")
    parser.add_argument("--workers", type=int, default=8, help="stack depths measured at the same time")
    parser.add_argument("--out", type=Path, default=REALIZATION_PATH)
    args = parser.parse_args(argv)
    if args.flop_model and default_model() is None:
        parser.error("no flop leaf model; train one with pokerlab.solver.leafmodel")
    data = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    stacks = data.setdefault("stacks", {})
    data["method"] = ("flop-solved pot share / equity share per preflop line and hand class, "
                      "iterated to a fixed point (pokerlab.solver.realization)")
    with worker_pool(min(args.workers, len(args.stacks))) as pool:
        for stack, entry in pool.imap_unordered(_calibrate, [(s, args) for s in args.stacks]):
            stacks.setdefault(str(round(stack)), {}).update(entry)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(data, indent=1), encoding="utf-8")
            print(f"wrote {args.out} ({stack:g}bb)", flush=True)


if __name__ == "__main__":
    main()
