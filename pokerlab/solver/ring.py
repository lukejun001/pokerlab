"""Six-handed preflop: ranges by position, solved with CFR over the 169 hand classes.

The tree covers opens, up to two cold calls, 3-bets (squeezes), 4-bets and
all-in 5-bets for UTG, HJ, CO, BTN, SB and BB with equal stacks. Left out:
limping, and cold-calling a 3-bet or later raise.

What is approximate:

* with more than two players CFR has no equilibrium guarantee; it still
  produces strong play in practice (Pluribus used the same principle);
* pots that see a flop heads-up are valued by equity times per-class
  realization factors, calibrated against flop solves as in
  ``solver.realization``;
* pots with three or more players use the product of pairwise equities,
  scaled to add up to the pot;
* card removal is exact between each pair of players but not jointly.

Smaller tables use the same solution with the first seats already folded.
Solutions are stored in ``data/ring_<stack>.npz``; rebuild with::

    python -m pokerlab.solver.ring --stacks 40 100 200 --flop-model
"""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import numpy as np
from numba import njit

from pokerlab.solver.preflop import CLASSES, class_combos, class_equity, pair_counts

POSITIONS = ("UTG", "HJ", "CO", "BTN", "SB", "BB")
N = len(POSITIONS)
POSTFLOP_ORDER = (4, 5, 0, 1, 2, 3)  # small blind first, button last
DATA = Path(__file__).parent / "data"
K = len(CLASSES)


@dataclass
class RingNode:
    player: int  # to act; -1 at terminals
    bets: tuple[float, ...]  # big blinds put in by each position
    live: tuple[bool, ...]
    raises: int
    actions: list[str] = field(default_factory=list)  # fold, call, raise, allin
    amounts: list[float] = field(default_factory=list)  # total put in after the action
    children: list[int] = field(default_factory=list)
    all_in: bool = False  # terminal where the money is already in


def build_ring(stack: float, max_callers: int = 2, commit: float = 0.45) -> list[RingNode]:
    """The betting tree, parents before children. A raise above ``commit`` of the stack is all-in."""
    nodes: list[RingNode] = []

    def raise_to(p: int, bets, raises: int, callers: int) -> float:
        level = max(bets)
        if raises == 0:
            to = 3.0 if p == 4 else 2.5
        elif raises == 1:  # 3-bets are bigger out of position, and with callers in between
            to = level * (4.0 if p >= 4 else 3.0) + callers * level
        else:
            to = level * 2.3
        return stack if raises >= 3 or to > commit * stack else round(to, 2)

    def expand(start: int, live, bets, raises: int, acted, callers: int, involved) -> int:
        me = len(nodes)
        to_act = next((q for q in ((start + k) % N for k in range(N)) if live[q] and not acted[q]), None)
        level = max(bets)
        if to_act is None or sum(live) == 1:
            nodes.append(RingNode(-1, bets, live, raises, all_in=level >= stack))
            return me
        p = to_act
        node = RingNode(p, bets, live, raises)
        nodes.append(node)

        def add(name: str, amount: float, *state) -> None:
            node.actions.append(name)
            node.amounts.append(amount)
            node.children.append(expand((p + 1) % N, *state))

        put = lambda t, v: t[:p] + (v,) + t[p + 1:]
        if raises == 0 and p == 5:  # everyone folded to the big blind
            node.player = -1
            node.live = tuple(q == 5 for q in range(N))
            return me
        add("fold", bets[p], put(live, False), bets, raises, acted, callers, involved)
        if raises and ((raises == 1 and callers < max_callers) or p in involved or level >= stack):
            add("call", level, live, put(bets, level), raises, put(acted, True), callers + 1, involved | {p})
        if level < stack:
            to = raise_to(p, bets, raises, callers)
            fresh = tuple(q == p for q in range(N))
            add("allin" if to >= stack else "raise", to, live, put(bets, to), raises + 1, fresh, 0, involved | {p})
        return me

    expand(0, (True,) * N, (0.0, 0.0, 0.0, 0.0, 0.5, 1.0), 0, (False,) * N, 0, frozenset())
    return nodes


def pot_key(node: RingNode) -> str | None:
    """Realization group of a heads-up flop pot, e.g. ``"BB-BTN-1"`` (first to act, last to act, raises)."""
    if node.player >= 0 or node.all_in or sum(node.live) != 2:
        return None
    a, b = [q for q in POSTFLOP_ORDER if node.live[q]]
    return f"{POSITIONS[a]}-{POSITIONS[b]}-{node.raises}"


@njit(cache=True, fastmath=True)
def _dot(m, v, out):
    for i in range(m.shape[0]):
        s = np.float32(0)
        for j in range(m.shape[1]):
            s += m[i, j] * v[j]
        out[i] = s


@njit(cache=True, fastmath=True)
def _push(p, player, start, n_act, children, row, counts, prior, first, sigma, reach, faced):
    """Player ``p``'s reach at every node, and the chance an opponent holding each class faces it."""
    k = counts.shape[0]
    tmp = np.empty(k, np.float32)
    reach[p, 0] = first[p]
    _dot(counts, first[p], tmp)
    for h in range(k):
        faced[p, 0, h] = tmp[h] / prior[h]
    for i in range(len(player)):
        for a in range(n_act[i]):
            c = children[start[i] + a]
            if player[i] != p:
                reach[p, c] = reach[p, i]
                faced[p, c] = faced[p, i]
                continue
            for h in range(k):
                reach[p, c, h] = reach[p, i, h] * sigma[row[i] + a, h]
            _dot(counts, reach[p, c], tmp)
            for h in range(k):
                faced[p, c, h] = tmp[h] / prior[h]


@njit(cache=True, fastmath=True)
def _share(q, i, live, group, share, equity, prior, reach, faced, out, tmp):
    """Pot share of each of ``q``'s classes at terminal ``i`` (product of pairwise shares)."""
    out[:] = 1
    for o in range(6):
        if o == q or not live[i, o]:
            continue
        if group[i] >= 0:  # heads-up flop: realization model, matrix 0 for the first player to act
            opponent_first = o < q if (o >= 4) == (q >= 4) else o >= 4
            _dot(share[group[i], 1 if opponent_first else 0], reach[o, i], tmp)
        else:
            _dot(equity, reach[o, i], tmp)
        for h in range(len(out)):
            out[h] *= tmp[h] / max(faced[o, i, h] * prior[h], np.float32(1e-20))


@njit(cache=True, fastmath=True)
def _others(q, i, faced, out):
    """Chance that everyone but ``q`` plays to node ``i``, given each of ``q``'s classes."""
    out[:] = 1
    for o in range(6):
        if o != q:
            for h in range(len(out)):
                out[h] *= faced[o, i, h]


@njit(cache=True, fastmath=True)
def _evaluate(p, player, start, n_act, children, row, live, bets, won, group, share, equity, prior, sigma, reach, faced,
              values):
    """``values[i]``: player ``p``'s counterfactual value of every node, per class. ``won``: what each pot pays."""
    k = len(prior)
    mine, others, tmp = np.empty(k, np.float32), np.empty(k, np.float32), np.empty(k, np.float32)
    theirs, away = np.empty(k, np.float32), np.empty(k, np.float32)
    for i in range(len(player) - 1, -1, -1):
        if player[i] >= 0:
            values[i] = 0
            for a in range(n_act[i]):
                c, r = children[start[i] + a], row[i] + a
                if player[i] == p:
                    for h in range(k):
                        values[i, h] += sigma[r, h] * values[c, h]
                else:
                    for h in range(k):
                        values[i, h] += values[c, h]
            continue
        _others(p, i, faced, others)
        for h in range(k):
            values[i, h] = -bets[i, p] * others[h]
        if not live[i, p]:
            continue
        alive = 0
        for q in range(6):
            alive += live[i, q]
        _share(p, i, live, group, share, equity, prior, reach, faced, mine, tmp)
        scale = np.float32(1)
        if alive > 2:  # scale products of pairwise equities so the live players' average shares add up to one
            total = 0.0
            for q in range(6):
                if live[i, q]:
                    _share(q, i, live, group, share, equity, prior, reach, faced, theirs, tmp)
                    _others(q, i, faced, away)
                    num = den = plain = 0.0
                    for h in range(k):
                        w = reach[q, i, h] * prior[h] * away[h]
                        num += w * theirs[h]
                        den += w
                        plain += prior[h] * theirs[h]
                    # a player who never gets here is averaged over all hands instead
                    total += num / den if den > 1e-12 else plain / prior.sum()
            scale = np.float32(1.0 / max(total, 0.1))
        for h in range(k):
            values[i, h] += won[i] * scale * mine[h] * others[h]


@njit(cache=True, fastmath=True)
def _match(p, player, n_act, row, regrets, sigma):
    k = regrets.shape[1]
    for i in range(len(player)):
        if player[i] != p:
            continue
        for h in range(k):
            total = np.float32(0)
            for a in range(n_act[i]):
                total += regrets[row[i] + a, h]
            for a in range(n_act[i]):
                sigma[row[i] + a, h] = regrets[row[i] + a, h] / total if total > 0 else np.float32(1.0 / n_act[i])


@njit(cache=True, fastmath=True)
def _update(p, player, start, n_act, children, row, regrets, sums, sigma, reach, values, weight, discount):
    k = regrets.shape[1]
    for i in range(len(player)):
        if player[i] != p:
            continue
        for a in range(n_act[i]):
            c, r = children[start[i] + a], row[i] + a
            for h in range(k):
                sums[r, h] += np.float32(weight) * reach[p, i, h] * sigma[r, h]
                regrets[r, h] = max(np.float32(discount) * regrets[r, h] + values[c, h] - values[i, h], np.float32(0))


class RingSolver:
    def __init__(self, stack: float = 100, factors: dict[str, dict] | None = None, max_callers: int = 2) -> None:
        self.stack = float(stack)
        nodes = build_ring(self.stack, max_callers)
        self.keys = sorted({k for k in map(pot_key, nodes) if k})
        index = {k: i for i, k in enumerate(self.keys)}
        self._setup(nodes, [index.get(pot_key(n), -1) for n in nodes], np.ones((N, K), np.float32))
        self.set_factors(factors or {})

    def _setup(self, nodes: list[RingNode], group: list[int], ranges: np.ndarray) -> None:
        """``group``: realization matrix of each node (-1: plain equity). ``ranges``: what each seat starts with."""
        self.nodes, self._first = nodes, ranges
        ints = lambda v: np.array(v, dtype=np.int64)
        self.player = ints([n.player for n in nodes])
        self.n_act = ints([len(n.children) for n in nodes])
        self.start = np.concatenate([[0], np.cumsum(self.n_act)[:-1]]).astype(np.int64)
        self.children = ints([c for n in nodes for c in n.children])
        self.row = self.start  # action rows are numbered like child links
        self.live = np.array([n.live for n in nodes], dtype=np.int64)
        self.bets = np.array([n.bets for n in nodes], dtype=np.float32)
        self.won = self.bets.sum(axis=1)  # what a pot pays: all of it, unless the table takes a rake (``solver.resolve``)
        self.counts = pair_counts().astype(np.float32)
        self.prior = self.counts.sum(axis=1)
        self.equity = (class_equity() * pair_counts()).astype(np.float32)
        self.regrets = np.zeros((len(self.children), K), np.float32)
        self.sums = np.zeros_like(self.regrets)
        self.iterations = 0
        self.group = ints(group)
        self._links = (self.player, self.start, self.n_act, self.children, self.row)
        self._sigma = np.empty_like(self.regrets)
        self._reach, self._faced = (np.empty((N, len(nodes), K), np.float32) for _ in range(2))
        self._values = np.empty((len(nodes), K), np.float32)
        for p in range(N):
            self._refresh(p)

    def set_factors(self, factors: dict[str, dict]) -> None:
        """Per-class realization factors ``{pot key: {"oop": [...], "ip": [...]}}`` (default 0.9 and 1)."""
        self.factors = {k: factors.get(k, {"oop": [0.9] * K, "ip": [1.0] * K}) for k in self.keys}
        e, counts = class_equity(), pair_counts()
        self.share = np.empty((len(self.keys), 2, K, K), np.float32)
        for g, key in enumerate(self.keys):
            oop, ip = (np.asarray(self.factors[key][s], float) for s in ("oop", "ip"))
            win = e * oop[:, None]
            s = win / np.maximum(win + (1 - e) * ip[None, :], 1e-12)
            self.share[g, 0], self.share[g, 1] = counts * s, (counts * (1 - s)).T

    def _refresh(self, p: int) -> None:
        _match(p, self.player, self.n_act, self.row, self.regrets, self._sigma)
        _push(p, *self._links, self.counts, self.prior, self._first, self._sigma, self._reach, self._faced)

    def _evaluate(self, p: int) -> np.ndarray:
        _evaluate(p, *self._links, self.live, self.bets, self.won, self.group, self.share, self.equity, self.prior,
                  self._sigma, self._reach, self._faced, self._values)
        return self._values

    def iterate(self, n: int) -> None:
        """Discounted CFR (as ``StreetSolver``). Players update in turn: all at once, floored regrets cycle."""
        for _ in range(n):
            self.iterations += 1
            t = self.iterations
            past = (t - 1) ** 1.5
            for p in range(N):
                self._evaluate(p)
                _update(p, *self._links, self.regrets, self.sums, self._sigma, self._reach, self._values,
                        (t / 100.0) ** 3, past / (past + 1))
                self._refresh(p)

    def check(self) -> tuple[np.ndarray, np.ndarray]:
        """Under the average strategies: each seat's value and what a best response to them would add (bb per hand)."""
        weights = self.prior / self.prior.sum()
        self._sigma[:] = self.strategy()
        for p in range(N):
            _push(p, *self._links, self.counts, self.prior, self._first, self._sigma, self._reach, self._faced)
        value, gain = np.zeros(N), np.zeros(N)
        for p in range(N):
            v = self._evaluate(p)
            value[p] = v[0] @ weights
            best = v.copy()
            for i in range(len(self.nodes) - 1, -1, -1):
                if self.player[i] == p:
                    best[i] = best[self.nodes[i].children].max(axis=0)
                elif self.player[i] >= 0:
                    best[i] = best[self.nodes[i].children].sum(axis=0)
            gain[p] = best[0] @ weights - value[p]
        for p in range(N):
            self._refresh(p)
        return value, gain

    def strategy(self) -> np.ndarray:
        """Average strategy, one row per child link."""
        out = np.empty_like(self.sums)
        for i in np.flatnonzero(self.player >= 0):
            rows = slice(self.row[i], self.row[i] + self.n_act[i])
            total = self.sums[rows].sum(axis=0)
            out[rows] = np.where(total > 0, self.sums[rows] / np.maximum(total, 1e-30), 1.0 / self.n_act[i])
        return out

    def solution(self) -> "RingSolution":
        return RingSolution(self.stack, self.nodes, self.strategy())


@dataclass
class RingSolution:
    stack: float
    nodes: list[RingNode]
    sigma: np.ndarray  # one row per child link, classes as columns

    def __post_init__(self) -> None:
        self.row = np.concatenate([[0], np.cumsum([len(n.children) for n in self.nodes])[:-1]]).astype(int)

    def strategy(self, node: int) -> np.ndarray:
        return self.sigma[self.row[node]:self.row[node] + len(self.nodes[node].children)]

    def reaches(self) -> np.ndarray:
        """``(nodes, positions, classes)``: chance that each player's own actions lead to each node."""
        out = np.ones((len(self.nodes), N, K), np.float32)
        for i, n in enumerate(self.nodes):
            for a, c in enumerate(n.children):
                out[c] = out[i]
                out[c, n.player] = out[i, n.player] * self.strategy(i)[a]
        return out

    def save(self, path: Path, **meta) -> None:
        np.savez_compressed(path, stack=self.stack, sigma=np.round(self.sigma, 3).astype(np.float16),
                            meta=json.dumps(meta))


@lru_cache(maxsize=4)
def load_ring(stack: int) -> RingSolution:
    with np.load(DATA / f"ring_{stack}.npz") as d:
        sigma = d["sigma"].astype(np.float32)
    nodes = build_ring(float(stack))
    solution = RingSolution(float(stack), nodes, sigma)
    if len(sigma) != sum(len(n.children) for n in nodes):
        raise ValueError(f"ring_{stack}.npz does not match the current tree; rebuild it")
    return solution


def ring_solution(stack_bb: float) -> RingSolution | None:
    """The stored solution nearest in depth (log scale), if any."""
    depths = [int(p.stem.split("_")[1]) for p in DATA.glob("ring_*.npz")]
    if not depths or stack_bb <= 0:
        return None
    return load_ring(min(depths, key=lambda d: abs(np.log(d / stack_bb))))


@dataclass
class RingLine:
    """A real preflop history followed through the solved tree."""

    solution: RingSolution
    position: dict[int, int]  # seat -> index into POSITIONS (negative: earlier than UTG)
    node: int = 0
    path: list[tuple[int, int]] = field(default_factory=list)
    limpers: set[int] = field(default_factory=set)  # seats; the tree treats them as folded
    broken: str = ""  # why the tree no longer describes the hand

    def _take(self, action: int) -> None:
        self.path.append((self.node, action))
        self.node = self.solution.nodes[self.node].children[action]

    def skip_absent(self) -> None:
        """Fold the seats that a table with fewer than six players does not have."""
        seated = set(self.position.values())
        nodes = self.solution.nodes
        while nodes[self.node].player >= 0 and nodes[self.node].player not in seated:
            self._take(0)

    def range(self, seat: int) -> np.ndarray | None:
        """Class weights of a player given its actions so far; None if the tree cannot say."""
        if self.broken or seat in self.limpers or self.position[seat] < 0:
            return None
        reach = np.ones(K)
        for node, action in self.path:
            if self.solution.nodes[node].player == self.position[seat]:
                reach = reach * self.solution.strategy(node)[action]
        return reach


def follow(solution: RingSolution, history, seats: list[int], big_blind: float, max_ratio: float = 1.7) -> RingLine:
    """Walk the preflop actions of ``history``. ``seats``: everyone dealt in, small blind first, button last.

    The line is ``broken`` when the tree has nothing similar: a raise more than ``max_ratio`` times the
    solved size, a cold call of a 3-bet, a limper who continues, a voluntary action from a seat before UTG."""
    from pokerlab.engine.actions import ActionType
    from pokerlab.engine.observations import Street

    n = len(seats)
    place = {s: 4 + k if k < 2 else 3 - (n - 1 - k) for k, s in enumerate(seats)}
    line = RingLine(solution, place)
    scale = 1.0  # real chips in big blinds per tree big blind, at the current bet
    for a in history:
        if a.street != Street.PREFLOP:
            break
        fold = a.type is ActionType.FOLD
        if place[a.seat] < 0:
            if fold:
                continue
            line.broken = "early seat"
        elif a.seat in line.limpers:
            if fold:
                continue
            line.broken = "limper continues"
        if line.broken:
            break
        line.skip_absent()
        node = solution.nodes[line.node]
        if a.type is ActionType.CHECK:
            break
        if node.player != place[a.seat]:
            line.broken = "out of sync"
        elif fold:
            line._take(0)
        elif a.type is ActionType.CALL:
            if node.raises == 0:
                line.limpers.add(a.seat)
                line._take(0)
            elif "call" in node.actions:
                line._take(node.actions.index("call"))
            else:
                line.broken = "cold call"
        else:
            idx = len(node.actions) - 1
            if node.actions[idx] not in ("raise", "allin"):
                line.broken = "raise not in tree"
                break
            solved = node.amounts[idx] * (scale if node.raises else 1.0) + (0 if node.raises else len(line.limpers))
            real = a.amount / big_blind
            if real > max_ratio * solved:
                line.broken = "oversized raise"
                break
            scale = real / node.amounts[idx]
            line._take(idx)
        if line.broken:
            break
    if not line.broken:
        line.skip_absent()
    return line


# --- calibration --------------------------------------------------------------------

def _measure(job) -> tuple[str, dict]:
    from pokerlab.solver.leafmodel import default_model
    from pokerlab.solver.realization import measure_ranges

    key, r_oop, r_ip, pot, behind, flops, seed, use_model = job
    return key, measure_ranges(r_oop, r_ip, pot, behind, 1.0, random.Random(f"ring-{seed}-{key}"), flops=flops,
                               leaf_model=default_model() if use_model else None)


def solve_ring(stack: float, rounds: int = 3, flops: int = 12, iterations: int = 400, step: float = 0.6,
               flop_model: bool = False, workers: int = 8, log=print) -> tuple[RingSolver, list[float]]:
    """Solve, measure realization in every heads-up pot type at its most common line, update, repeat."""
    from pokerlab.simulation.batch import worker_pool
    from pokerlab.solver.realization import move_factors

    combos = np.array([len(class_combos()[c]) for c in CLASSES], float)
    solver, errors = RingSolver(stack), []
    with worker_pool(workers) as pool:
        for k in range(rounds):
            started = time.time()
            solver.iterate(iterations)
            solution = solver.solution()
            reach = solution.reaches()
            best: dict[str, tuple] = {}
            for i, n in enumerate(solver.nodes):
                key = pot_key(n)
                if key:
                    chance = float(np.prod((reach[i] * combos).sum(axis=1) / combos.sum()))
                    if chance > best.get(key, (1e-7,))[0]:
                        best[key] = (chance, i)
            jobs = []
            for key, (_, i) in best.items():
                a, b = (POSITIONS.index(x) for x in key.split("-")[:2])
                bets = solver.nodes[i].bets
                jobs.append((key, reach[i, a], reach[i, b], sum(bets), stack - max(bets), flops, k, flop_model))
            factors, off = dict(solver.factors), []
            for key, m in pool.imap_unordered(_measure, jobs):
                i = best[key][1]
                a, b = (POSITIONS.index(x) for x in key.split("-")[:2])
                factors[key], error = move_factors(factors[key], m, reach[i, a], reach[i, b],
                                                   step / (1 + k / 2))
                off.append(error)
            errors.append(round(float(np.mean(off)), 4))
            solver = RingSolver(stack, factors)
            log(f"  {stack:g}bb round {k + 1}: {len(jobs)} pots, mean |measured - model| share {errors[-1]:.4f} "
                f"({time.time() - started:.0f}s)", flush=True)
    solver.iterate(2 * iterations)
    return solver, errors


def main() -> None:
    parser = argparse.ArgumentParser(description="solve six-handed preflop")
    parser.add_argument("--stacks", type=int, nargs="+", default=[100])
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--flops", type=int, default=12)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--flop-model", action="store_true")
    parser.add_argument("--out", type=Path, default=DATA)
    args = parser.parse_args()
    for stack in args.stacks:
        solver, errors = solve_ring(stack, args.rounds, args.flops, args.iterations, flop_model=args.flop_model,
                                    workers=args.workers)
        solver.solution().save(args.out / f"ring_{stack}.npz", errors=errors, flop_model=args.flop_model)
        print(f"wrote {args.out / f'ring_{stack}.npz'}", flush=True)


if __name__ == "__main__":
    main()
