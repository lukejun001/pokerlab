"""Answering a raise before the flop with three to six players when we know how some of them play.

``solver.resolve`` solves a hand from its first raise on. ``answer`` first does that without any read: the balanced
play. Then every player we have a read on is taken to play the balanced strategy moved by what its record says: so
much looser or tighter, so much wilder or tamer, at every decision, the ones it has already made included (that is
what its range follows from). With the chance ``trust`` it plays like that, otherwise as well as it can, and so
does everybody else (restricted Nash response, as ``solver.safe`` does it for two players).

``usual`` is how we play this spot without a read, if that is not this model's own answer (a stored strategy knows more about
the flop than the model does). Then only the change the reads make in the model is carried over to it, so that no read means
no change.

The limit: a player who knew our new play by heart, and answered it as well as possible, may win at most ``limit`` big
blinds more a hand than it could from our usual play, the others playing balanced. The plays that go beyond it are
mixed with the usual one until they keep to it. That is measured in this model of the hand, for one player at a time. With more
than two players nothing can be promised.

Only our decisions from now on change. What we did before counts as balanced play.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from pokerlab.solver.resolve import Hand, LineSolver, Plan
from pokerlab.solver.ring import K, N, _match, _push

SPOTS = ("nobody has raised", "somebody else has raised", "it has raised itself")  # when a player decides
TRUST = (0.9, 0.45, 0.2, 0.08)  # tried in turn, until one keeps to the limit by itself


@dataclass(frozen=True)
class Read:
    """How far a player is from balanced play, in log odds, before the flop: one number, or one for each of ``SPOTS``."""

    loose: float | tuple[float, float, float]  # how much less often it folds
    wild: float | tuple[float, float, float]  # how much more often it raises
    sure: float = 1.0  # 0 to 1

    def at(self, spot: int) -> tuple[float, float]:
        return tuple(x[spot] if isinstance(x, tuple) else x for x in (self.loose, self.wild))

    def __bool__(self) -> bool:
        return any(any(self.at(spot)) for spot in range(len(SPOTS)))


@njit(cache=True, fastmath=True)
def _learn(p, player, start, n_act, children, row, regrets, sums, free, sigma, reach, values, weight, discount):
    """As ``ring._update``, for players who are free only part of the time: ``free`` is what they do then."""
    for i in range(len(player)):
        if player[i] != p:
            continue
        for h in range(regrets.shape[1]):
            now = np.float32(0)
            for a in range(n_act[i]):
                now += free[row[i] + a, h] * values[children[start[i] + a], h]
            for a in range(n_act[i]):
                r = row[i] + a
                sums[r, h] += np.float32(weight) * reach[p, i, h] * sigma[r, h]
                regrets[r, h] = max(np.float32(discount) * regrets[r, h] + values[children[start[i] + a], h] - now, np.float32(0))


def _shift(rate: float, distance: float) -> float:
    rate = min(max(rate, 0.005), 0.995)
    return 1 / (1 + np.exp(-(np.log(rate / (1 - rate)) + distance)))


class ReadSolver(LineSolver):
    """``LineSolver`` in which decisions can be partly fixed: ``hold`` (rows, 1) is how much, ``fixed`` what they do then."""

    def __init__(self, hand: Hand, ranges: np.ndarray) -> None:
        self.hold = self.fixed = None
        super().__init__(hand, ranges)
        self.owner = np.repeat(self.player, self.n_act)  # whose each row is

    def _refresh(self, p: int) -> None:
        if self.hold is None:
            super()._refresh(p)
            return
        _match(p, self.player, self.n_act, self.row, self.regrets, self._free)
        rows = self.owner == p
        self._sigma[rows] = (1 - self.hold[rows]) * self._free[rows] + self.hold[rows] * self.fixed[rows]
        self._spread(p)

    def _spread(self, p: int) -> None:
        _push(p, *self._links, self.counts, self.prior, self._first, self._sigma, self._reach, self._faced)

    def iterate(self, n: int) -> None:
        if self.hold is None:
            super().iterate(n)
            return
        for _ in range(n):
            self.iterations += 1
            t, past = self.iterations, (self.iterations - 1) ** 1.5
            for p in range(N):
                self._evaluate(p)
                _learn(p, *self._links, self.regrets, self.sums, self._free, self._sigma, self._reach, self._values,
                       (t / 100.0) ** 3, past / (past + 1))
                self._refresh(p)

    def fix(self, hold: np.ndarray, fixed: np.ndarray) -> None:
        self.hold, self.fixed, self._free = hold.astype(np.float32), fixed.astype(np.float32), np.zeros_like(self._sigma)
        for p in range(N):
            self._refresh(p)

    def lean(self, base: "ReadSolver", hold: np.ndarray, fixed: np.ndarray, iterations: int) -> np.ndarray:
        """Go on from ``base``'s solution with these decisions partly fixed; the average play of the new part."""
        self.regrets[:], self.sums[:], self.iterations = base.regrets, 0, base.iterations
        self.fix(hold, fixed)
        self.iterate(iterations)
        return self.strategy()

    def owner_rows(self, p: int) -> np.ndarray:
        return np.flatnonzero(self.owner == p)

    # --- what a set of strategies is worth ---------------------------------------------

    def _set(self, sigma: np.ndarray) -> None:
        self._sigma[:] = sigma
        for p in range(N):
            self._spread(p)

    def arrive(self, sigma: np.ndarray, node: int) -> float:
        """How often a hand comes to ``node``."""
        self._set(sigma)
        q = int(self.player[node])
        others = np.prod([self._faced[p, node] for p in range(N) if p != q], axis=0)
        return float((self.prior * self._reach[q, node] * others).sum() / self.prior.sum())

    def value(self, sigma: np.ndarray, p: int, best: bool = False) -> float:
        """What ``p`` wins a hand under ``sigma``, or with the best answer to it (big blinds)."""
        self._set(sigma)
        v = self._evaluate(p)
        if best:
            v = v.copy()
            for i in range(len(self.nodes) - 1, -1, -1):
                if self.player[i] >= 0:
                    below = v[self.nodes[i].children]
                    v[i] = below.max(axis=0) if self.player[i] == p else below.sum(axis=0)
        return float((self.prior * self.ranges[p] * v[0]).sum() / self.prior.sum())

    def reach_of(self, sigma: np.ndarray, p: int) -> np.ndarray:
        """``(nodes, classes)``: how often ``p``'s own actions lead to each node."""
        out = np.ones((len(self.nodes), K))
        out[0] = self.ranges[p]
        for i, n in enumerate(self.nodes):
            for a, c in enumerate(n.children):
                out[c] = out[i] * sigma[self.row[i] + a] if n.player == p else out[i]
        return out

    def blend(self, one: np.ndarray, two: np.ndarray, share: float, p: int) -> np.ndarray:
        """``p`` plays ``one`` in this share of its hands and ``two`` in the others, as one strategy."""
        out, a, b = one.copy(), self.reach_of(one, p), self.reach_of(two, p)
        for i in np.flatnonzero(self.player == p):
            rows = slice(self.row[i], self.row[i] + self.n_act[i])
            x, y = share * a[i], (1 - share) * b[i]
            out[rows] = np.where(x + y > 1e-12, (x * one[rows] + y * two[rows]) / np.maximum(x + y, 1e-12), two[rows])
        return out


def moved(solver: ReadSolver, sigma: np.ndarray, p: int, read: Read) -> np.ndarray:
    """The balanced strategy ``sigma`` as a player like this would play it: ``p``'s rows moved, first decisions first.

    How often it folds and raises at a decision is that far from how often the balanced player does. Which hands it does it with stays
    in the balanced order."""
    out, prior = sigma.copy(), solver.prior / solver.prior.sum()
    normal, reach = solver.reach_of(sigma, p), np.ones((len(solver.nodes), K))
    reach[0], raised = solver.ranges[p], np.zeros(len(solver.nodes), bool)
    for i, n in enumerate(solver.nodes):
        if n.player == p:
            loose, wild = read.at(2 if raised[i] else min(n.raises, 1))
            rows = np.arange(solver.row[i], solver.row[i] + solver.n_act[i])
            up = np.array([a in ("raise", "allin") for a in n.actions])
            fold = np.array([a == "fold" for a in n.actions])
            was = sigma[rows] @ (prior * normal[i]) / max(float((prior * normal[i]).sum()), 1e-12)
            wants = {}
            if up.any() and not up.all():
                wants["up"] = (up, _shift(was[up].sum(), wild))
            if fold.any() and (~up & ~fold).any():
                wants["fold"] = (fold, _shift(was[fold].sum(), -loose))
            total = sum(w for _, w in wants.values())
            weights = prior * reach[i]
            if wants and weights.sum() > 1e-12:
                x = np.maximum(sigma[rows], 0) + 0.002
                x /= x.sum(axis=0)
                rest = ~np.any([g for g, _ in wants.values()], axis=0)
                goals = [(g, w * min(1.0, 0.98 / total)) for g, w in wants.values()]
                goals.append((rest, max(1 - sum(w for _, w in goals), 0.0)))
                for _ in range(40):
                    for group, want in goals:
                        if group.any():
                            x[group] *= max(want, 1e-3) / max(float((x[group] @ weights).sum() / weights.sum()), 1e-9)
                    x /= x.sum(axis=0)
                out[rows] = x
        for a, c in enumerate(n.children):
            reach[c] = reach[i] * out[solver.row[i] + a] if n.player == p else reach[i]
            raised[c] = raised[i] or n.player == p and n.actions[a] in ("raise", "allin")
    return out


@dataclass
class Answer:
    plan: Plan
    risk: float = 0.0  # the most a player who knows our play wins more than from the usual one, big blinds
    gain: float = 0.0  # what the new play wins more than the usual one if the reads are right, big blinds
    trust: float = 0.0
    whole: tuple | None = None  # with ``keep``: (ranges, usual strategy, this one, our node), to measure it with


def _on(play: dict[str, np.ndarray], actions: list[str]) -> np.ndarray:
    """These odds on the actions the model has here; what it does not have goes to the nearest one."""
    out = np.zeros((len(actions), K))
    nearest = {"fold": ("fold", "call"), "call": ("call", "fold", "raise", "allin"), "raise": ("raise", "allin", "call"), "allin": ("allin", "raise", "call")}
    for name, odds in play.items():
        out[actions.index(next(a for a in nearest[name] if a in actions))] += odds
    return out / np.maximum(out.sum(axis=0), 1e-12)


def answer(hand: Hand, ranges: np.ndarray, reads: dict[int, Read], limit: float, played: np.ndarray | None = None,
           iterations: int | None = None, trust: tuple[float, ...] = TRUST, keep: bool = False,
           usual: dict[str, np.ndarray] | None = None) -> Answer:
    """Our play at the hand's current decision. ``ranges`` as for ``resolve``; ``reads`` by place (0..5), without us.

    ``usual``: how often we take each action here without a read, by hand class (see above); None: as the model does.
    ``played``: the hands we have here after all we did so far. Without it, what we did since ``hand.root`` is solved again too.
    Risk and gain count whenever a hand comes to this decision, and so does ``limit``."""
    base = ReadSolver(hand, np.maximum(ranges, 1e-3))
    now = base.path[-1]
    me = int(base.player[now])
    past = np.zeros((len(base.regrets), 1), bool)  # what we have done already stays as it was
    done = np.zeros_like(base.regrets)
    if me >= 0:
        for node, action in zip(base.path[:-1], base.taken):
            if base.player[node] == me:
                past[base.row[node]:base.row[node] + base.n_act[node]] = True
                done[base.row[node] + action] = 1
        if played is not None and past.any():
            base.ranges[me] = np.maximum(played, 1e-3)
            base.fix(past, done)
    base.iterate(iterations or (200 if len(base.nodes) < 150 else 100))
    balanced = base.strategy()

    def plan(sigma: np.ndarray) -> Plan:
        last, rows = base.nodes[now], slice(base.row[now], base.row[now] + base.n_act[now])
        arrived = np.array([base.reach_of(balanced, p)[now] for p in range(N)])
        return Plan(list(last.actions), list(last.amounts), sigma[rows].copy(), arrived)

    reads = {p: r for p, r in reads.items() if p != me and r.sure > 0}
    if me < 0 or not reads:
        return Answer(plan(balanced))
    known, hold = balanced.copy(), np.zeros((len(balanced), 1))
    for p, read in reads.items():
        rows = base.owner_rows(p)
        known[rows] = moved(base, balanced, p, read)[rows]
        hold[rows] = read.sure
    ours, here = base.owner_rows(me), slice(base.row[now], base.row[now] + base.n_act[now])
    plain = balanced.copy()  # ours without a read
    if usual is not None:
        plain[here] = _on(usual, base.nodes[now].actions)
    against = (1 - hold) * balanced + hold * known  # the others as we take them to be; ours balanced
    often = max(base.arrive(balanced, now), 1e-9)
    others = [p for p in range(N) if p != me and base.nodes[now].live[p]]
    before = {p: base.value(plain, p, best=True) for p in others}
    met = max(base.arrive(against, now), 1e-9)

    def worth(sigma: np.ndarray) -> float:
        mix = against.copy()
        mix[ours] = sigma[ours]
        return base.value(mix, me)

    found, solver, now_worth = Answer(plan(plain)), ReadSolver(hand, base.ranges), worth(plain)

    def risk_of(sigma: np.ndarray) -> float:
        return max(base.value(sigma, p, best=True) - before[p] for p in others) / often

    for t in trust:
        new = balanced.copy()
        new[ours] = solver.lean(base, np.where(past, 1.0, t * hold), known, max(60, base.iterations // 2))[ours]
        new[past[:, 0]] = balanced[past[:, 0]]
        if usual is not None:
            new[here] = np.maximum(plain[here] + new[here] - balanced[here], 0)
            new[here] /= new[here].sum(axis=0)
        risk = risk_of(new)
        alone = risk <= limit
        if not alone:  # a best answer to a mix is worth at most the average of the best answers to its parts
            new = base.blend(new, plain, limit / risk, me)
            risk = risk_of(new)
        gain = (worth(new) - now_worth) / met
        if gain > found.gain:
            found = Answer(plan(new), risk, gain, t, (base.ranges.copy(), plain, new, now) if keep else None)
        if alone:
            break
    return found
