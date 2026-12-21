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
Flop solves value the turn and river by equity, so ``r`` reflects flop play
only. Results go to ``data/preflop_realization.json``; ``GTOStrategy`` uses
them when the stack depth is listed. Rebuild with::

    python -m pokerlab.solver.realization --stacks 100 200
"""

from __future__ import annotations

import argparse
import json
import random
import time

import numpy as np

from pokerlab.solver.postflop import solve_spot
from pokerlab.solver.preflop import (CLASSES, DEFAULT_REALIZATION, REALIZATION_PATH, PreflopSolution,
                                     leaf_paths, leaf_signature, solve_preflop)
from pokerlab.solver.ranges import expand_classes
from pokerlab.solver.street import Sizing


def measure(solution: PreflopSolution, flops: int = 16, iterations: int = 80, samples: int = 30,
            seed: int = 0, postflop: Sizing = Sizing()) -> dict[str, tuple[float, float]]:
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
                              iterations=iterations, samples=samples, min_weight=1e-3)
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


def main() -> None:
    parser = argparse.ArgumentParser(description="measure per-line preflop realization with flop solves")
    parser.add_argument("--stacks", type=float, nargs="+", default=[100.0])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--flops", type=int, default=16)
    args = parser.parse_args()
    data = json.loads(REALIZATION_PATH.read_text(encoding="utf-8")) if REALIZATION_PATH.exists() else {}
    stacks = data.setdefault("stacks", {})
    data["method"] = ("big blind's flop-solved pot share / equity share per preflop line, "
                      "iterated to a fixed point (pokerlab.solver.realization)")
    for stack in args.stacks:
        stacks[str(round(stack))] = consistent_realization(stack, args.rounds, args.flops)
        REALIZATION_PATH.parent.mkdir(parents=True, exist_ok=True)
        REALIZATION_PATH.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(f"wrote {REALIZATION_PATH} ({stack:g}bb)")


if __name__ == "__main__":
    main()
