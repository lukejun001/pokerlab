"""flopplay.py SPOT OUT [TURNS ITERATIONS]: what does our flop play itself give up, and which shortcut in the flop solve is to blame?
The yardstick: all 49 turn cards with two rivers each (other rivers than the bot's sample), the bot's bets on flop and turn, a bet, a raise and an all-in up to three pots on the
river, solved long. For every way to solve the flop our flop play is fixed, the rest is the best there is for it, and a perfect opponent answers. Percent of the pot, both seats."""
import json, os, random, sys, time, numpy as np
import pokerlab.solver.deepflop as df
from pokerlab.solver import preflop as pf
from pokerlab.solver.postflop import ComboPayoffs
from pokerlab.solver.ranges import card_mask, expand_classes
from pokerlab.solver.street import DECISION, Sizing, build_street
P, OURS = 1000.0, Sizing(); T1 = dict(bets=(0.75,), raises=(1.0,), max_raises=2); RAISE = Sizing(**T1, all_in=False); FULL = Sizing(**T1, all_in_most=3.0)
# name: (turn cards, rivers, iterations, turn menu, river menu)
WAYS = {"now: 16 turns, 60 iterations": (16, 2, 60, df.TURN_SIZING, df.RIVER_SIZING), "river with a raise": (16, 2, 60, df.TURN_SIZING, RAISE), "that, turn all-in to 3 pots": (16, 2, 60, FULL, RAISE),
        "river raise, two turn sizes": (16, 2, 60, Sizing(bets=(0.33, 0.75), raises=(1.0,), max_raises=2, all_in=False), RAISE), "river raise, 120 iterations": (16, 2, 120, df.TURN_SIZING, RAISE),
        "river raise, 32 turns, 1 river": (32, 1, 60, df.TURN_SIZING, RAISE), "river raise, 24 turns": (24, 2, 60, df.TURN_SIZING, RAISE)}
class Whole(df.DeepFlopSolver):
    """Locked nodes are locked in both players' passes."""
    def _update_current(self, p):
        super()._update_current(p)
        for n in self.locks: self._current[n][:] = self._locked(n, self._current[n])
def other_rivers(board, size):
    unseen = [c for c in range(52) if c not in board]; return np.array(sorted(random.Random(f"yardstick-{tuple(sorted(board))}").sample(unseen, size)))
def solver(cls, board, idx, ranges, s, turns, rivers, turn, river, its, locks=None):
    g = cls(build_street(P, (0., 0.), (s, s), 0, OURS, 100.0), ranges, ComboPayoffs(*idx, board, 100), idx, board, (s, s), turns, rivers, turn_sizing=turn, river_sizing=river); g.locks.update(locks or {}); g.iterate(its); return g
def whole(board, idx, ranges, s, turns, its, locks=None):
    keep, df.river_sample = df.river_sample, other_rivers
    try: return solver(Whole, board, idx, ranges, s, turns, 2, OURS, FULL, its, locks)
    finally: df.river_sample = keep

def spots(first, n):
    sol = pf.solve_preflop(200, iterations=600, lines=pf.measured_realization(200)); tr = sol.tree
    def path(*labels):
        i, out = 0, []
        for l in labels: a = [x.split(":")[0] for x in tr.nodes[i].actions].index(l); out.append((i, a)); i = tr.nodes[i].children[a]
        return out
    lines = [path("raise", "call"), path("raise", "raise", "call"), path("call", "check"), path("raise", "call")]
    for k in range(first, first + n):
        g = np.random.default_rng(9500 + k); board = tuple(int(c) for c in g.choice(52, 3, replace=False)); m = card_mask(board)
        r = [expand_classes(dict(zip(pf.CLASSES, sol.range_after(lines[k % 4], p)))) * m for p in (1, 0)]; r = [np.where(x > 1e-3 * x.max(), x, 0.0) for x in r]
        yield k, board, r, [2., 5., 10., 19.][int(g.integers(4))] * P

if __name__ == "__main__":
    spot, out, turns, long = int(sys.argv[1]), sys.argv[2], *(int(x) for x in (sys.argv[3:5] or (49, 300))); names = list(WAYS); t0 = time.time()
    if os.environ.get("WAYS"): names = [names[int(i)] for i in os.environ["WAYS"].split(",")]
    q, board, full, s = next(iter(spots(spot, 1))); idx = tuple(np.flatnonzero(r) for r in full); ranges = tuple(r[i] for r, i in zip(full, idx))
    g = whole(board, idx, ranges, s, turns, long); val = g.expected_values(); row = {"spot": q, "spr": s / P, "gap": 100 * max(b - e for b, e in zip(g.best_response_values(), val)) / P, "ways": {}}; del g; print(f"yardstick gap {row['gap']:.2f}, {time.time() - t0:.0f}s", flush=True)
    for name in names:
        k, r, its, turn, river = WAYS[name]; t = time.time(); x = solver(df.DeepFlopSolver, board, idx, ranges, s, min(k, turns), r, turn, river, its); spent = time.time() - t; lost = []
        flop = {i: x.average_strategy(i) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION}; mine = x.tree.nodes; del x
        for v in (0, 1):
            h = whole(board, idx, ranges, s, turns, long // 2, {i: (1.0, z) for i, z in flop.items() if mine[i].player != v}); lost.append(100 * (h.best_response_values()[v] - val[v]) / P); del h
        row["ways"][name] = [float(np.mean(lost)), spent]; print(f"{name}: {np.mean(lost):.2f} ({spent:.1f}s), {time.time() - t0:.0f}s", flush=True)
    json.dump([row], open(out, "w"), indent=1)
