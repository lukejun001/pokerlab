"""turnplay2.py SPOTS FIRST OUT [RIVERS] [WAYS, by number, as 0,3]: what does our turn play itself give up, and which shortcut in the turn solve is to blame?
Second round (turnplay2_rule.txt). Spots and yardstick as in cross.py (the whole turn and river with the bot's sizes on both streets, solved long). For every way to solve the turn: our turn play is
fixed, the rest is the best there is for it, and a perfect opponent answers. Percent of the pot, averaged over both seats. ``time``: seconds of one core."""
import json, os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross import OURS, P, Whole, whole, spots
from pokerlab.solver.lookahead import LookaheadSolver
from pokerlab.solver.postflop import ComboPayoffs
from pokerlab.solver.street import DECISION, Sizing, build_street
CAP = 3.0; ONE = dict(bets=(0.75,), raises=(), max_raises=1); RAISE = dict(bets=(0.75,), raises=(1.0,), max_raises=2)
WAYS = {"one size and a raise": (100, Sizing(**RAISE, all_in=False)), "that and all-in to 3 pots": (100, Sizing(**RAISE, all_in_most=CAP)), "that and all-in to 1.5 pots": (100, Sizing(**RAISE, all_in_most=1.5)),
        "one size, all-in to 3 pots": (100, Sizing(**ONE, all_in_most=CAP)), "two sizes, raise, all-in to 3": (100, Sizing(bets=(0.33, 1.0), raises=(1.0,), max_raises=2, all_in_most=CAP)),
        "first way, 200 iterations": (200, Sizing(**RAISE, all_in=False))}
def turn_solve(board, ranges, s, k, its, river):
    idx = tuple(np.flatnonzero(r > 0) for r in ranges); tree = build_street(P, (0., 0.), (s, s), 0, OURS, 100.0)
    x = LookaheadSolver(tree, tuple(r[i] for r, i in zip(ranges, idx)), ComboPayoffs(*idx, board, 60), idx, board, (s, s), river_sizing=river, river_cards=k); t = time.time(); x.iterate(its); return x, time.time() - t
if __name__ == "__main__":
    n, first, out, k = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 12; rows, t0 = [], time.time()
    if len(sys.argv) > 5: WAYS = {w: WAYS[w] for w in [list(WAYS)[int(i)] for i in sys.argv[5].split(",")]}
    for q, board, ranges, s in spots(first, n):
        g = whole(board, ranges, s, k, 400); val = g.expected_values(); row = {"spot": q, "spr": s / P, "gap": 100 * max(b - e for b, e in zip(g.best_response_values(), val)) / P, "ways": {}}
        for name, (its, river) in WAYS.items():
            x, spent = turn_solve(board, ranges, s, k, its, river); lost = []
            for v in (0, 1):
                h = whole(board, ranges, s, k, 200, {i: (1.0, x.average_strategy(i)) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION and m.player != v}); lost.append(100 * (h.best_response_values()[v] - val[v]) / P)
            row["ways"][name] = [float(np.mean(lost)), spent]
        rows.append(row); json.dump(rows, open(out, "w"), indent=1); print(q, f"spr {s / P:.0f} gap {row['gap']:.2f}", {a: f"{b[0]:.2f} ({b[1]:.1f}s)" for a, b in row["ways"].items()}, f"{time.time() - t0:.0f}s", flush=True)
    for name in WAYS:
        v, t = np.array([r["ways"][name][0] for r in rows]), np.mean([r["ways"][name][1] for r in rows]); print(f"{name:28s} {v.mean():.2f}" + (f" +- {v.std(ddof=1) / len(v) ** .5:.2f}" if len(v) > 1 else "") + f", {t:.1f}s")
