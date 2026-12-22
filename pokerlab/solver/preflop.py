"""Heads-up preflop solver over the 169 starting-hand classes.

The small blind (player 0) acts first. Every line that ends preflop with a
call or a check goes to a leaf valued at the hands' all-in equity on the
flop: exact for all-in pots (up to Monte Carlo noise in the equity table) and
an approximation otherwise, since it ignores postflop play and position.
Card removal between classes is exact: the payoff matrices count the combo
pairs of two classes that share no card.

``data/class_equity.json`` holds the 169x169 class-vs-class equity table.
Regenerate it with::

    python -m pokerlab.solver.preflop --samples 1500
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from pokerlab.agents.preflop import all_classes
from pokerlab.engine.cards import evaluate
from pokerlab.solver.ranges import COMBOS, combo_classes, conflict_free
from pokerlab.solver.street import MatrixPayoffs, Sizing, StreetSolver, StreetTree, build_street

DATA_PATH = Path(__file__).parent / "data" / "class_equity.json"
CLASSES: tuple[str, ...] = tuple(all_classes())
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}

PREFLOP_SIZING = Sizing(preflop=True, preflop_raises=((2.5,), (3.0,), (2.3,)), max_raises=3)
PUSH_FOLD_SIZING = Sizing(preflop=True, preflop_raises=(), max_raises=0, allow_limp=False)
DEFAULT_REALIZATION = 0.9  # model assumption; see solve_preflop


@lru_cache(maxsize=1)
def class_combos() -> dict[str, list[tuple[int, int]]]:
    out: dict[str, list[tuple[int, int]]] = {c: [] for c in CLASSES}
    for combo, label in zip(COMBOS, combo_classes()):
        out[label].append(combo)
    return out


@lru_cache(maxsize=1)
def pair_counts() -> np.ndarray:
    """``counts[a, b]``: combo pairs of classes a and b that share no card."""
    labels = combo_classes()
    onehot = np.zeros((len(COMBOS), len(CLASSES)))
    onehot[np.arange(len(COMBOS)), [CLASS_INDEX[c] for c in labels]] = 1
    all_combos = np.arange(len(COMBOS))
    valid = conflict_free(all_combos, all_combos).astype(float)
    return onehot.T @ valid @ onehot


def _row(args: tuple[int, int, int]) -> list[float]:
    a, samples, seed = args
    rng = random.Random(f"class-equity-{seed}-{a}")
    groups = class_combos()
    mine = groups[CLASSES[a]]
    row = []
    for b in range(len(CLASSES)):
        theirs = groups[CLASSES[b]]
        score = 0.0
        for _ in range(samples):
            while True:
                ca, cb = rng.choice(mine), rng.choice(theirs)
                if not set(ca) & set(cb):
                    break
            used = set(ca) | set(cb)
            board = [c for c in rng.sample(range(52), 9) if c not in used][:5]
            va, vb = evaluate((*ca, *board)), evaluate((*cb, *board))
            score += 1.0 if va > vb else 0.5 if va == vb else 0.0
        row.append(score / samples)
    return row


def build_class_equity(samples: int, seed: int = 11, processes: int | None = None) -> list[list[float]]:
    with Pool(processes) as pool:
        rows = pool.map(_row, [(a, samples, seed) for a in range(len(CLASSES))])
    m = np.array(rows)
    m = (m + (1 - m.T)) / 2  # average the two estimates of each pair
    return np.round(m, 4).tolist()


@lru_cache(maxsize=1)
def class_equity() -> np.ndarray:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    if data["classes"] != list(CLASSES):
        raise ValueError(f"{DATA_PATH} has a different class order")
    return np.array(data["equity"])


def payoffs(oop_realization: float = 1.0) -> MatrixPayoffs:
    """Class payoffs; at leaves that are not all-in the big blind (out of position
    postflop) keeps only ``oop_realization`` of its equity and the button gets the rest."""
    counts = pair_counts()
    equity = class_equity() * counts  # small blind's view
    leaf = counts - oop_realization * (counts - equity)
    return MatrixPayoffs(equity, counts, leaf)


class RealizedPayoffs(MatrixPayoffs):
    """Class payoffs with a realization model per preflop leaf.

    ``per_node`` maps a leaf's node id to either a factor ``r`` (the big blind
    keeps ``r`` of its equity, as in ``payoffs``) or a pair of per-class
    factors ``(sb, bb)`` (169 each): the small blind's share of the pot for
    classes ``a`` vs ``b`` is ``e*sb[a] / (e*sb[a] + (1-e)*bb[b])`` with ``e``
    its equity, so a class that realizes less than its equity (junk that gets
    bet off it) has a factor below one. Leaves not listed use ``default``.
    """

    def __init__(self, default: float, per_node: dict[int, object]) -> None:
        counts = pair_counts()
        self._counts, self._e = counts, class_equity()
        self._equity = self._e * counts
        super().__init__(self._equity, counts, counts - default * (counts - self._equity))
        self.default = default
        self.per_node = per_node
        self._leaves: dict = {}

    def leaf_key(self, node_id: int):
        model = self.per_node.get(node_id, self.default)
        return model if isinstance(model, float) else ("classes", node_id)

    def leaf_matrix(self, key) -> np.ndarray:
        """The small blind's leaf payoff matrix (pot shares times pair counts) for a key."""
        if isinstance(key, float):
            return self._counts - key * (self._counts - self._equity)
        sb, bb = (np.asarray(v, float) for v in self.per_node[key[1]])
        e = self._e
        win = e * sb[:, None]
        share = win / np.maximum(win + (1 - e) * bb[None, :], 1e-12)
        return self._counts * share

    def leaf_equity(self, key, p: int, reach_o: np.ndarray) -> np.ndarray:
        if key not in self._leaves:
            leaf = self.leaf_matrix(key)
            self._leaves[key] = (leaf, (self._counts - leaf).T)
        return self._leaves[key][p] @ reach_o


def leaf_signature(tree: StreetTree, path: list[tuple[int, int]]) -> str:
    """Name of a preflop line, e.g. ``raise:250,call`` (amounts in tree chips)."""
    return ",".join(tree.nodes[node].actions[action] for node, action in path)


def leaf_paths(tree: StreetTree) -> list[tuple[int, list[tuple[int, int]]]]:
    """``(leaf node id, path)`` for every leaf that sees a flop without an all-in."""
    out = []
    stack = [(0, [])]
    while stack:
        node_id, path = stack.pop()
        node = tree.nodes[node_id]
        if node.kind == "leaf":
            if not node.all_in:
                out.append((node_id, path))
        elif node.kind == "decision":
            for a, child in enumerate(node.children):
                stack.append((child, path + [(node_id, a)]))
    return sorted(out)


REALIZATION_PATH = Path(__file__).parent / "data" / "preflop_realization.json"


@lru_cache(maxsize=1)
def _realization_data() -> dict:
    if not REALIZATION_PATH.exists():
        return {}
    return json.loads(REALIZATION_PATH.read_text(encoding="utf-8")).get("stacks", {})


def measured_realization(stack_bb: float) -> dict[str, object] | None:
    """Realization factors per line for this stack depth (``solver.realization``), if any.

    Between two measured depths the per-class factors are interpolated in log stack; a line
    only one of them has is taken from that one. Outside the measured range (beyond 10% of the
    ends) there is no measurement and the constant model applies."""
    data = _realization_data()
    exact = data.get(str(round(stack_bb)))
    if exact:
        return dict(exact.get("classes") or exact["lines"])
    depths = sorted(int(k) for k, v in data.items() if v.get("classes"))
    if not depths or not 0.9 * depths[0] <= stack_bb <= 1.1 * depths[-1]:
        return None
    low = max((d for d in depths if d <= stack_bb), default=depths[0])
    high = min((d for d in depths if d >= stack_bb), default=depths[-1])
    a, b = data[str(low)]["classes"], data[str(high)]["classes"]
    t = 0.0 if low == high else float(np.log(stack_bb / low) / np.log(high / low))
    out: dict[str, object] = {**a, **b}
    for line in a.keys() & b.keys():
        out[line] = {side: ((1 - t) * np.array(a[line][side]) + t * np.array(b[line][side])).tolist()
                     for side in ("sb", "bb")}
    return out


@dataclass
class PreflopSolution:
    solver: StreetSolver
    big_blind: float
    stack: float

    @property
    def tree(self) -> StreetTree:
        return self.solver.tree

    def strategy(self, node: int, label: str) -> dict[str, float]:
        n = self.tree.nodes[node]
        sigma = self.solver.average_strategy(node)[:, CLASS_INDEX[label]]
        return dict(zip(n.actions, sigma))

    def range_after(self, path: list[tuple[int, int]], player: int) -> np.ndarray:
        """Per-class reach of ``player`` after taking actions ``(node, action index)`` along ``path``."""
        reach = np.ones(len(CLASSES))
        for node, action in path:
            if self.tree.nodes[node].player == player:
                reach = reach * self.solver.average_strategy(node)[action]
        return reach

    def chart(self, node: int) -> dict[str, dict[str, float]]:
        return {label: self.strategy(node, label) for label in CLASSES}


def solve_preflop(stack_bb: float = 100, sizing: Sizing = PREFLOP_SIZING, iterations: int = 2000,
                  big_blind: float = 100, oop_realization: float = DEFAULT_REALIZATION,
                  lines: dict[str, object] | None = None,
                  locks: dict[int, tuple[float, np.ndarray]] | None = None) -> PreflopSolution:
    """Solve heads-up preflop at ``stack_bb`` big blinds (chips = big blinds x ``big_blind``).

    ``oop_realization`` (see ``payoffs``) only affects pots that see a flop
    without an all-in; push/fold results do not depend on it. ``lines`` sets
    the factor per preflop line (``leaf_signature``), e.g. from
    ``measured_realization``; lines not listed use ``oop_realization``.
    ``locks`` partly fixes strategies at nodes (``StreetSolver.locks``)."""
    stack = stack_bb * big_blind
    sb = big_blind / 2
    tree = build_street(0.0, (sb, big_blind), (stack - sb, stack - big_blind), 0, sizing, big_blind)
    ones = np.ones(len(CLASSES))
    if lines:
        per_node = {}
        for node, path in leaf_paths(tree):
            model = lines.get(leaf_signature(tree, path))
            if isinstance(model, dict):  # per-class factors
                per_node[node] = (model["sb"], model["bb"])
            elif model is not None:
                per_node[node] = float(model)
        pay = RealizedPayoffs(oop_realization, per_node)
    else:
        pay = payoffs(oop_realization)
    solver = StreetSolver(tree, (ones, ones), pay)
    solver.locks.update(locks or {})
    solver.iterate(iterations)
    return PreflopSolution(solver, big_blind, stack)


def main() -> None:
    parser = argparse.ArgumentParser(description="rebuild the class-vs-class equity table")
    parser.add_argument("--samples", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    table = build_class_equity(args.samples, args.seed)
    DATA_PATH.write_text(json.dumps({"classes": list(CLASSES), "samples": args.samples, "equity": table}),
                         encoding="utf-8")
    print(f"wrote {DATA_PATH}")


if __name__ == "__main__":
    main()
