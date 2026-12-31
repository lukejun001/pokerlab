"""multiflop.py SPOT OUT [WAYS TURNS LONG]: the solver for pots with several players plays the flop heads-up, where a perfect opponent can be computed: what does it win from our flop play,
and what should the solver expect on the turn? Our flop play is fixed, the rest is the best there is for it. Percent of the pot, both seats. The bot's settings for three players."""
import json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flopplay import FULL, OURS, P, Whole, df, other_rivers, spots
from pokerlab.solver.ahead import NEXT, NEXT_RAISED, AheadSolver
from pokerlab.solver.multiway import MultiSizing
from pokerlab.solver.postflop import ComboPayoffs
from pokerlab.solver.street import DECISION, Sizing, build_street
FLOP, MULTI = Sizing(bets=(0.65,), raises=(1.0,), max_raises=2, all_in_threshold=0.7), MultiSizing(bets=(0.65,), all_in=99.0); one = dict(bets=(0.7,), closed=True)
WAYS = {"now: one bet": (NEXT, 60), "bet, raise, all-in to 3 pots": (NEXT_RAISED, 60), "a bet and a raise": (MultiSizing(**one, raises=(1.0,), max_raises=2, all_in=0.7), 60),
        "one bet, all-in to 3 pots": (MultiSizing(**one, raises=(), max_raises=1, all_in=3.0), 60), "now, 120 iterations": (NEXT, 120)}
def whole(board, idx, ranges, s, turns, its, locks=None):
    keep, df.river_sample = df.river_sample, other_rivers
    try: g = Whole(build_street(P, (0., 0.), (s, s), 0, FLOP, 100.0), ranges, ComboPayoffs(*idx, board, 100), idx, board, (s, s), turns, 2, turn_sizing=OURS, river_sizing=FULL)
    finally: df.river_sample = keep
    g.locks.update(locks or {}); g.iterate(its); return g
if __name__ == "__main__":
    spot, out = int(sys.argv[1]), sys.argv[2]; names = [list(WAYS)[int(i)] for i in sys.argv[3].split(",")] if len(sys.argv) > 3 else list(WAYS); turns, long = (int(x) for x in (sys.argv[4:6] or (49, 300))); t0 = time.time()
    q, board, full, s = next(iter(spots(spot, 1))); idx = tuple(np.flatnonzero(r) for r in full); ranges = tuple(r[i] for r, i in zip(full, idx))
    g = whole(board, idx, ranges, s, turns, long); val = g.expected_values(); row = {"spot": q, "spr": s / P, "gap": 100 * max(b - e for b, e in zip(g.best_response_values(), val)) / P, "ways": {}}; nodes = g.tree.nodes; del g; print(f"yardstick gap {row['gap']:.2f}, {time.time() - t0:.0f}s", flush=True)
    for name in names:
        menu, its = WAYS[name]; t = time.time(); x = AheadSolver(board, list(full), (P / 2, P / 2), (P / 2 + s, P / 2 + s), 0, 0, MULTI, 100.0, min_weight=1e-9, runs=6, next_sizing=menu); x.iterate(its); spent = time.time() - t
        assert len(nodes) == len(x.nodes) and all(abs(a.bets[p] + P / 2 - b.paid[p]) < 1.01 for a, b in zip(nodes, x.nodes) for p in (0, 1)), "other trees"
        ours = {i: x.strategy(i)[:, idx[n.player]] for i, n in enumerate(nodes) if n.kind == DECISION}; lost = []; del x
        for v in (0, 1): h = whole(board, idx, ranges, s, turns, long // 2, {i: (1.0, z) for i, z in ours.items() if nodes[i].player != v}); lost.append(100 * (h.best_response_values()[v] - val[v]) / P); del h
        row["ways"][name] = [float(np.mean(lost)), spent]; print(f"{name}: {np.mean(lost):.2f} ({spent:.1f}s), {time.time() - t0:.0f}s", flush=True)
    json.dump([row], open(out, "w"), indent=1)
