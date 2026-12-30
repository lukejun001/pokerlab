"""Learned values for flop leaves, trained on turn-and-river solves.

A flop solve ends at the end of the street. Valuing those leaves by equity
assumes both players check down from there, so draws are overvalued and
position and range advantage are worth nothing. This module replaces the
equity with a small regression model (in the spirit of DeepStack's value
networks, but on per-hand features instead of whole ranges):

    pot share of a hand = equity + f(features)

Features per hand and leaf: its equity against the opponent's current range,
how that equity spreads over runouts (draws and locks), how strong and how
polarized both ranges are, position, and the stack-to-pot ratio.

Training data: random spots reached by the preflop solution and a quick flop
solve, continued on a random turn card and solved with every river
(``solver.lookahead``). The random turn makes a single target noisy but
unbiased, so the regression learns the average over turn cards.

    python -m pokerlab.solver.leafmodel generate --spots 20000 --out data.npz
    python -m pokerlab.solver.leafmodel train data.npz
"""

from __future__ import annotations

import argparse
import random
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from pokerlab.solver import compiled as ck
from pokerlab.solver.postflop import _C1, _C2, solve_spot
from pokerlab.solver.ranges import card_mask, runouts
from pokerlab.solver.street import DECISION, LEAF, BulkSolver, Sizing

MODEL_PATH = Path(__file__).parent / "data" / "flop_leaf_model.npz"
FEATURES = ("equity", "own mean", "own spread", "opponent spread", "potential", "nut share", "static strength",
            "position", "log spr")


def static_features(combos: np.ndarray, board: tuple[int, ...], samples: int = 60) -> np.ndarray:
    """``(3, hands)``: over sampled runouts, a hand's percentile among all hands: its
    standard deviation, how often it is in the top tenth, and its mean."""
    every = np.flatnonzero(card_mask(board))
    boards = np.array([tuple(board) + r for r in runouts(tuple(board), samples)], dtype=np.int64)
    values = ck.strengths(_C1[every], _C2[every], boards)
    pct = np.full(values.shape, np.nan)
    for k, v in enumerate(values):
        live = v >= 0
        s = np.sort(v[live])
        pct[k, live] = (np.searchsorted(s, v[live], "left") + np.searchsorted(s, v[live], "right")) / (2 * len(s))
    seen = ~np.isnan(pct)
    n = np.maximum(seen.sum(axis=0), 1)
    p = np.where(seen, pct, 0.0)
    mean = p.sum(axis=0) / n
    std = np.sqrt(np.maximum((p ** 2).sum(axis=0) / n - mean ** 2, 0.0))
    nuts = (p > 0.9).sum(axis=0) / n
    where = np.searchsorted(every, combos)
    return np.stack([std, nuts, mean])[:, where]


def _spread(equity: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and standard deviation per column."""
    total = np.maximum(weight.sum(axis=0), 1e-12)
    mean = (weight * equity).sum(axis=0) / total
    return mean, np.sqrt(np.maximum((weight * equity ** 2).sum(axis=0) / total - mean ** 2, 0.0))


def leaf_features(equity: tuple[np.ndarray, np.ndarray], weight: tuple[np.ndarray, np.ndarray], static: np.ndarray,
                  p: int, spr: np.ndarray) -> np.ndarray:
    """``(hands, leaves, features)`` for player ``p``. ``equity[q]`` and ``weight[q]`` are ``(hands of q, leaves)``:
    equity share against the other range, and reach times the weight faced."""
    mean, spread = _spread(equity[p], weight[p])
    _, other = _spread(equity[1 - p], weight[1 - p])
    x = np.empty((*equity[p].shape, len(FEATURES)), dtype=np.float32)
    x[..., 0] = equity[p] - 0.5
    x[..., 1] = mean - 0.5
    x[..., 2] = spread
    x[..., 3] = other
    for k in range(3):
        x[..., 4 + k] = static[k][:, None]
    x[..., 7] = p - 0.5
    x[..., 8] = np.log1p(spr) / 3
    return x


def softsign(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.abs(x))


class LeafModel:
    """Two softsign layers; predicts the difference between a hand's pot share and its equity."""

    def __init__(self, weights: list[np.ndarray]) -> None:
        self.weights = [np.asarray(w, np.float32) for w in weights]

    @classmethod
    def load(cls, path: Path = MODEL_PATH) -> "LeafModel":
        with np.load(path) as data:
            return cls([data[f"w{k}"] for k in range(6)])

    def save(self, path: Path = MODEL_PATH, **meta) -> None:
        np.savez_compressed(path, **{f"w{k}": w for k, w in enumerate(self.weights)}, **meta)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        shape = x.shape[:-1]
        w1, b1, w2, b2, w3, b3 = self.weights
        h = softsign(x.reshape(-1, x.shape[-1]) @ w1 + b1)
        h = softsign(h @ w2 + b2)
        return (h @ w3 + b3).reshape(shape)

    def static_part(self, static: np.ndarray, p: int) -> np.ndarray:
        """First-layer terms fixed per hand during a solve (``FEATURES`` 4 to 7, and the bias)."""
        w1, b1 = self.weights[:2]
        return (static.T.astype(np.float32) @ w1[4:7] + (p - 0.5) * w1[7] + b1).astype(np.float32)

    def gains(self, equity: np.ndarray, by_hand: np.ndarray, mean, spread, other, spr) -> np.ndarray:
        """``self(leaf_features(...))``, compiled, for ``(hands, leaves)`` equities."""
        w1, _, w2, b2, w3, b3 = self.weights
        by_leaf = (np.stack([mean - 0.5, spread, other, np.log1p(spr) / 3], axis=1) @ w1[[1, 2, 3, 8]]).astype(np.float32)
        out = np.empty(equity.shape)
        ck.leaf_network(equity, by_hand, by_leaf, w1[0], w2, b2, w3, b3[0], out)
        return out


@lru_cache(maxsize=1)
def default_model() -> LeafModel | None:
    return LeafModel.load() if MODEL_PATH.exists() else None


class LeafModelSolver(BulkSolver):
    """A flop solver whose non-all-in leaves are valued by a ``LeafModel``.

    The model values each player's hands separately, so its two sides need not add up to the pot;
    at every leaf the difference is split evenly over all hands of both players (as DeepStack does)."""

    def __init__(self, tree, ranges, payoffs, combos, board, stacks, model: LeafModel) -> None:
        super().__init__(tree, ranges, payoffs)
        self.model = model
        self.leaves = np.array([i for i, n in enumerate(tree.nodes) if n.kind == LEAF and not n.all_in], dtype=np.int64)
        self._leaf_set = frozenset(self.leaves.tolist())
        self.static = tuple(model.static_part(static_features(c, board), q) for q, c in enumerate(combos))
        pots = self.flat.pots[self.leaves]
        behind = min(stacks) - self.flat.bets[self.leaves].max(axis=1) if len(self.leaves) else np.zeros(0)
        self.spr = behind / np.maximum(pots, 1e-9)
        self.won = self.flat.won[self.leaves]

    def _terminals(self, p, reach_o, reach_p, values, skip=()):
        super()._terminals(p, reach_o, reach_p, values, skip=self._leaf_set)
        if not len(self.leaves):
            return
        o = 1 - p
        reach = {p: np.ascontiguousarray(reach_p[self.leaves].T), o: np.ascontiguousarray(reach_o[self.leaves].T)}
        equity, weight, mass, stats = [None, None], [None, None], [None, None], [None, None]
        for q in (0, 1):
            mass[q] = self.payoffs.mass(q, reach[1 - q])
            equity[q] = self.payoffs.equity(q, reach[1 - q]) / np.maximum(mass[q], 1e-12)
            weight[q] = reach[q] * mass[q]
            stats[q] = _spread(equity[q], weight[q])
        shares, total = [None, None], 0.0
        for q in (0, 1):
            mean, spread = stats[q]
            gain = self.model.gains(equity[q], self.static[q], mean, spread, stats[1 - q][1], self.spr)
            shares[q] = np.clip(equity[q] + gain, 0.0, 2.0)
            total = total + _spread(shares[q], weight[q])[0]
        share = shares[p] - (total - 1.0) / 2
        values[self.leaves] = ((share * self.won - self.flat.bets[self.leaves, p]) * mass[p]).T


# --- training data --------------------------------------------------------------------

def sample_spot(rng: random.Random, max_hands: int = 160):
    """One solved spot: ``(features, pot share, weight)`` rows of both players, or None for a dead end."""
    from pokerlab.solver.preflop import CLASSES, leaf_paths
    from pokerlab.solver.ranges import expand_classes
    from pokerlab.strategies.gto import preflop_solution

    stack_bb = rng.choice((25, 40, 60, 100, 100, 100, 150, 200, 200))
    pre = preflop_solution(stack_bb, 600, 0.9, True)
    lines = []
    for node, path in leaf_paths(pre.tree):
        reach = [pre.range_after(path, q) for q in (1, 0)]  # postflop order: big blind first
        likely = float(reach[0].mean() * reach[1].mean())
        if likely > 1e-5:
            lines.append((likely ** 0.5, node, reach))
    _, node, reach = rng.choices(lines, [w for w, *_ in lines])[0]
    noise = np.random.default_rng(rng.getrandbits(32))
    if rng.random() < 0.5:  # ranges the solver only meets halfway through an iteration, or against odd opponents
        reach = [r * noise.random(len(r)) ** rng.choice((0.5, 1.0, 2.0)) for r in reach]
    ranges = tuple(expand_classes(dict(zip(CLASSES, r))) for r in reach)
    bets = pre.tree.nodes[node].bets
    pot, behind = sum(bets), pre.stack - max(bets)
    deck = rng.sample(range(52), 4)
    flop, turn = tuple(deck[:3]), deck[3]
    spot = solve_spot(flop, ranges, pot, (0.0, 0.0), (behind, behind), 0, Sizing(), 100.0, iterations=25, samples=20,
                      min_weight=1e-3)
    tree, at = spot.tree, 0
    reach = [r.copy() for r in spot.solver.ranges]
    while tree.nodes[at].kind == DECISION:  # walk to a leaf: the solved play, mixed with uniform exploration
        n = tree.nodes[at]
        sigma = spot.solver.average_strategy(at)
        share = (sigma * reach[n.player]).sum(axis=1)
        share = 0.6 * share / max(share.sum(), 1e-12) + 0.4 / len(share)
        share[[k for k, a in enumerate(n.actions) if a in ("fold", "allin")]] = 0
        if share.sum() <= 0:
            return None
        a = rng.choices(range(len(share)), share)[0]
        reach[n.player] = reach[n.player] * sigma[a]
        at = n.children[a]
    leaf = tree.nodes[at]
    if leaf.kind != LEAF or leaf.all_in or min(r.sum() for r in reach) < 1e-4:
        return None
    pot, left = tree.pot + sum(leaf.bets), behind - max(leaf.bets)
    pay = spot.solver.payoffs
    mass = [pay.mass(q, reach[1 - q]) for q in (0, 1)]
    if min(m.max() for m in mass) <= 0:
        return None
    equity = [(pay.equity(q, reach[1 - q]) / np.maximum(mass[q], 1e-12))[:, None] for q in (0, 1)]
    weight = [(reach[q] * mass[q])[:, None] for q in (0, 1)]

    full = []
    for q in (0, 1):
        r = np.zeros(1326)
        r[spot.combos[q]] = reach[q]
        full.append(r)
    deep = solve_spot((*flop, turn), tuple(full), pot, (0.0, 0.0), (left, left), 0, Sizing(raises=(1.0,), max_raises=2),
                      100.0, iterations=40, min_weight=1e-3, lookahead=True)
    rows = []
    for q in (0, 1):
        s = deep.solver
        value = s._values(0, q, s.ranges[1 - q], False)
        faced = s.payoffs.mass(q, s.ranges[1 - q])
        x = leaf_features(equity, weight, static_features(spot.combos[q], flop), q, np.array([left / pot]))[:, 0]
        where = np.searchsorted(spot.combos[q], deep.combos[q])
        ok = np.flatnonzero(faced > 1e-9 * faced.max())
        w = s.ranges[q] * faced
        # half the rows by how often the hand is there, half evenly (rare hands need values too)
        prob = 0.5 * w[ok] / max(w[ok].sum(), 1e-12) + 0.5 / len(ok)
        pick = noise.choice(ok, min(max_hands, len(ok)), replace=False, p=prob / prob.sum())
        # turn equity: lets training remove most of the noise of the random turn card
        turn_eq = s.payoffs.equity(q, s.ranges[1 - q]) / np.maximum(faced, 1e-12)
        rows.append((x[where[pick]], (value[pick] / faced[pick] / pot).astype(np.float32),
                     turn_eq[pick].astype(np.float32)))
    return [np.concatenate(c) for c in zip(*rows)]


def _generate(args) -> list[np.ndarray] | None:
    seed, count = args
    out = []
    for k in range(count):
        spot = sample_spot(random.Random(f"leaf-{seed}-{k}"))
        if spot is not None:
            out.append([*spot, np.full(len(spot[1]), seed * 1000 + k)])
    return [np.concatenate(c) for c in zip(*out)] if out else None


def generate(spots: int, out: Path, workers: int, chunk: int = 20) -> None:
    from pokerlab.simulation.batch import worker_pool

    started, parts = time.time(), []
    jobs = [(k, chunk) for k in range(max(1, spots // chunk))]
    with worker_pool(workers) as pool:
        for k, part in enumerate(pool.imap_unordered(_generate, jobs)):
            if part is not None:
                parts.append(part)
            if (k + 1) % 50 == 0 or k + 1 == len(jobs):
                x, y, e, spot = (np.concatenate(c) for c in zip(*parts))
                np.savez_compressed(out, x=x, y=y, turn_equity=e, spot=spot)
                print(f"{(k + 1) * chunk} spots, {len(y)} rows, {time.time() - started:.0f}s", flush=True)


# --- training -------------------------------------------------------------------------

def train(path: Path, hidden: int = 24, epochs: int = 30, seed: int = 0, out: Path = MODEL_PATH) -> dict:
    """Fit by Adam on squared error; reports held-out error against the equity baseline."""
    with np.load(path) as d:
        x, y, turn_eq, spot = d["x"], d["y"], d["turn_equity"], d["spot"]
    # Control variate: the turn's effect on equity has mean ~0 given the flop, so
    # share - turn equity + flop equity has the same mean with much less noise.
    target = (y - turn_eq).astype(np.float32)
    rng = np.random.default_rng(seed)
    held = np.isin(spot, rng.choice(np.unique(spot), len(np.unique(spot)) // 10, replace=False))
    xt, yt, xv, yv = x[~held], target[~held], x[held], target[held]
    f, h = x.shape[1], hidden
    w = [rng.normal(0, 1.5 / f ** 0.5, (f, h)), np.zeros(h), rng.normal(0, 1 / h ** 0.5, (h, h)), np.zeros(h),
         np.zeros(h), np.zeros(1)]
    w = [a.astype(np.float32) for a in w]
    m, v, step = [np.zeros_like(a) for a in w], [np.zeros_like(a) for a in w], 0
    batch, best, best_w = 2048, np.inf, None
    for epoch in range(epochs):
        rate = 3e-3 * 0.5 * (1 + np.cos(np.pi * epoch / epochs))
        order = rng.permutation(len(xt))
        for i in range(0, len(order) - batch + 1, batch):
            k = order[i:i + batch]
            z1 = xt[k] @ w[0] + w[1]
            a1 = softsign(z1)
            z2 = a1 @ w[2] + w[3]
            a2 = softsign(z2)
            err = (a2 @ w[4] + w[5] - yt[k]) / batch
            d2 = err[:, None] * w[4] / (1 + np.abs(z2)) ** 2
            d1 = d2 @ w[2].T / (1 + np.abs(z1)) ** 2
            grads = [xt[k].T @ d1, d1.sum(0), a1.T @ d2, d2.sum(0), a2.T @ err, err.sum(keepdims=True)]
            step += 1
            for j, g in enumerate(grads):
                m[j] = 0.9 * m[j] + 0.1 * g
                v[j] = 0.999 * v[j] + 0.001 * g * g
                w[j] = w[j] - (rate * (m[j] / (1 - 0.9 ** step)) / (np.sqrt(v[j] / (1 - 0.999 ** step)) + 1e-8)).astype(np.float32)
        loss = float(np.mean((LeafModel(w)(xv) - yv) ** 2))
        if loss < best:
            best, best_w = loss, [a.copy() for a in w]
    base = float(np.mean(yv ** 2))
    LeafModel(best_w).save(out)
    return {"rows": len(y), "spots": len(np.unique(spot)), "equity_rmse": base ** 0.5, "model_rmse": best ** 0.5,
            "explained": 1 - best / base}


def main() -> None:
    parser = argparse.ArgumentParser(description="train the flop leaf value model")
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--spots", type=int, default=20000)
    g.add_argument("--workers", type=int, default=8)
    g.add_argument("--out", type=Path, required=True)
    t = sub.add_parser("train")
    t.add_argument("data", type=Path)
    t.add_argument("--hidden", type=int, default=24)
    t.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.spots, args.out, args.workers)
    else:
        print(train(args.data, args.hidden, args.epochs))


if __name__ == "__main__":
    main()
