"""flopturn_gate.py SPOT OUT [TURNS RIVERS ITERATIONS FLOPTURNS]: the step from flop to turn (flopturn_gate_rule.txt).
What does a player win who knows our answers on the flop, on every turn card and after, if our turn solve meets hands that should not be there?
Our flop is the thorough one: every turn card, two rivers each, 150 iterations. When the card falls the turn is solved anew. The yardstick has TURNS turn cards with RIVERS rivers
each, not the ones of the flop solve, and the turn solves use those same rivers, so only the step flop -> turn is judged, as in flop_to_turn/flopturn.py, whose machinery this uses.
  flop only : our flop play is the bot's, the rest the best there is for it
  fixed     : the flop's ranges taken for granted (the bot today)
  gate      : every hand the other player had before the flop may come along, if the turn pays it more than the flop solution did on this card (solver/gate.py, turn_gate)
  raw gate  : the same without putting the few rivers of the flop solution right
  wide      : the expected range plus 5 percent of every hand it had before the flop
Percent of the pot on the flop, per seat."""
import contextlib, gc, json, os, pathlib, random, sys, time, numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "flop_to_turn"))
import flopturn as ft
import pokerlab.solver.deepflop as df
import pokerlab.solver.gate as gt
import pokerlab.solver.lookahead as la
from pokerlab.solver.postflop import ComboPayoffs, SpotSolution
from pokerlab.solver.street import DECISION, build_street
P, OURS = ft.P, ft.OURS; USUAL, PUT_RIGHT = la.river_sample, la.check_down

def other_rivers(board, size):
    mine = set(USUAL(board, 2).tolist()); unseen = [c for c in range(52) if c not in board and c not in mine]
    return np.array(sorted(random.Random(f"yardstick-{tuple(sorted(board))}").sample(unseen, size)))

@contextlib.contextmanager
def yardstick_rivers():
    la.river_sample = df.river_sample = other_rivers
    try: yield
    finally: la.river_sample = df.river_sample = USUAL

def whole(*a):
    with yardstick_rivers(): return ft.whole(*a)

if __name__ == "__main__":
    df.use_threads(2) if hasattr(df, "use_threads") else __import__("pokerlab.solver.cores", fromlist=["x"]).use_threads(2)
    spot, out, (K, R, long, seen) = int(sys.argv[1]), sys.argv[2], (int(x) for x in (sys.argv[3:7] or (16, 6, 200, 49))); methods = os.environ.get("METHODS", "fixed,gate,raw gate,wide").split(","); t0 = time.time()
    say = lambda *a: print(*a, f"{time.time() - t0:.0f}s, peak {ft.peak():.2f} GB", flush=True)
    q, board, full, s = next(iter(ft.spots(spot, 1))); idx = tuple(np.flatnonzero(r) for r in full); ranges = tuple(r[i] for r, i in zip(full, idx))
    g = whole(board, idx, ranges, s, K, R, long); val, top = g.expected_values(), g.best_response_values(); gap = 100 * max(b - e for b, e in zip(top, val)) / P
    with yardstick_rivers():  # the machinery agrees with the solver's own best response
        T = ft.Turns(g, idx, board, s, R); mine = {i: g.average_strategy(i) for i, m in enumerate(g.tree.nodes) if m.kind == DECISION}; reach = ft.reaches(g.tree, ranges, mine)
        off = max(abs(ft.best(g, v, mine, reach, lambda i, c: T.back(v, c, ft.copied(T, i, c, reach[i])._values(0, v, reach[i][1 - v][T.alive(int(c))[1 - v]], True))) - top[v]) for v in (0, 1)) if os.environ.get("CHECK") else 0.0
    assert off < 1e-3 * P, off
    g.after = []; gc.collect(); say(f"yardstick gap {gap:.2f}, machinery off by {off:.4f},")
    x = df.DeepFlopSolver(build_street(P, (0., 0.), (s, s), 0, OURS, 100.0), ranges, ComboPayoffs(*idx, board, 100), idx, board, (s, s), seen, 2); x.planned = 150; x.iterate(150 if long >= 100 else long)
    flop = {i: x.average_strategy(i) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION}; reach = ft.reaches(x.tree, ranges, flop); mine = SpotSolution(x, idx, board, (s, s), True, full)
    for t in x.after: t.regrets = t.sigma = t.reach = t.values = t.sub_regrets = None  # only its average play is needed
    gc.collect(); say("flop solved,"); only = []
    for v in () if os.environ.get("FLOPONLY") == "0" else (0, 1):
        h = whole(board, idx, ranges, s, K, R, long // 2, {i: (1.0, z) for i, z in flop.items() if x.tree.nodes[i].player != v}); only.append(100 * (h.best_response_values()[v] - val[v]) / P); del h; gc.collect()
    row = {"spot": q, "spr": s / P, "gap": gap, "ends": len(g.leaves), "flop only": only, "ways": {}}; say("flop only", np.round(only, 2)); first = {}
    for m in methods:
        t, lost = time.time(), []
        for v in (0, 1):
            def after(i, c):
                c, k = int(c), T.alive(int(c)); ru = reach[i][1 - v][k[1 - v]]
                if m == "fixed" and (i, c) in first: return first.pop((i, c))
                r = list(reach[i])
                if m == "wide": r[v] = r[v] + 0.05 * ranges[v]
                with yardstick_rivers(): y = T.make(gt.GatedTurn if "gate" in m else la.LookaheadSolver, i, c, r)
                if "gate" in m:
                    gate = gt.turn_gate(mine, i, v, full[v], c); on = tuple(a[b] for a, b in zip(idx, k))
                    if m == "raw gate": gt.LookaheadSolver = type("Raw", (la.LookaheadSolver,), {"__init__": lambda self, *a, even=False, **kw: la.LookaheadSolver.__init__(self, *a, **kw)})
                    try: y.let_in(v, ranges[v][k[v]], gate.worth(on[1 - v], ru, on[v]))
                    finally: gt.LookaheadSolver = la.LookaheadSolver
                y.iterate(100)
                if m == "fixed": first[i, c] = T.back(1, c, y._values(0, 1, reach[i][0][k[0]], True))  # one solve serves both seats
                return T.back(v, c, y._values(0, v, ru, True))
            lost.append(100 * (ft.best(g, v, flop, reach, after) - val[v]) / P)
        row["ways"][m] = [float(np.mean(lost)), time.time() - t, lost]; say(f"{m}: {np.mean(lost):.2f}", np.round(lost, 2), f"{time.time() - t:.0f}s,")
    json.dump([row], open(out, "w"), indent=1)
