"""preflop_duel.py STACK NEW.json FIRST N OUT   |   preflop_duel.py score FILES...
Two preflop strategies play each other from both seats: the one solved with the new calibration (NEW.json) and today's (the stored one, or the constant model where nothing is stored).
Pots that see a flop are worth what the flop solve gives both ranges, on fresh flops, turns and rivers played out as at the table; the equity on the same cards is taken off again and
replaced by the exact one, so that the luck of the cards cancels. Both games use the same flops. One line of numbers for each flop; the error comes from leaving out one flop at a time."""
import json, os, random, sys, time, numpy as np
from pokerlab.solver import preflop as pf
from pokerlab.solver.deepflop import DeepFlopSolver
from pokerlab.solver.postflop import solve_spot
from pokerlab.solver.ranges import expand_classes
from pokerlab.solver.street import Sizing, build_street
DEEP = tuple(int(x) for x in os.environ.get("DEEP", "16,2,60").split(",")); QUIET = Sizing(bets=(), raises=(), all_in=False); BB = 100.0

def walk(sb, bb):
    """Every end of the hand when ``sb``'s strategy sits in the small blind and ``bb``'s in the big blind: (name, node, both ranges, who folded)."""
    tree, out, todo = sb.tree, [], [(0, np.ones(169), np.ones(169), [], None)]
    while todo:
        i, a, b, path, last = todo.pop(); n = tree.nodes[i]
        if n.kind != "decision": out.append((pf.leaf_signature(tree, path), n, a, b, last)); continue
        play = (sb, bb)[n.player].solver.average_strategy(i)
        for k, c in enumerate(n.children): todo.append((c, a * play[k] if n.player == 0 else a, b * play[k] if n.player else b, path + [(i, k)], n.player))
    return sorted(out, key=lambda x: x[0])

def flop(name, node, a, b, f, behind):
    """(what the small blind wins from play beyond its equity, how many pairs of hands), in pots, on flop number f of this line."""
    board = tuple(random.Random(f"duel-{f}-{name}").sample(range(52), 3)); pot = float(sum(node.bets)); st = (behind, behind)
    r = tuple(expand_classes(dict(zip(pf.CLASSES, x))) for x in (b, a)); spot = solve_spot(board, r, pot, (0., 0.), st, 0, Sizing(), BB, iterations=DEEP[2], min_weight=0.005, deep=DEEP[:2]); sv = spot.solver
    down = DeepFlopSolver(build_street(pot, (0., 0.), st, 0, QUIET, BB), sv.ranges, sv.payoffs, spot.combos, board, st, *DEEP[:2], turn_sizing=QUIET, river_sizing=QUIET); own, other = sv.ranges[1], sv.ranges[0]
    return float(own @ (sv._values(0, 1, other, False) - down._values(0, 1, other, False))) / pot, float(own @ sv.payoffs.mass(1, other))

def games(stack, new):
    today = os.environ.get("TODAY")  # a calibration that has already replaced the stored one
    now = json.load(open(today))["stacks"][str(round(stack))]["classes"] if today else pf.measured_realization(stack) if str(round(stack)) in pf._realization_data() else None
    x, y = pf.solve_preflop(stack, lines=new), pf.solve_preflop(stack, lines=now); return {"new in the small blind": walk(x, y), "new in the big blind": walk(y, x)}, (x, y)

def exact(ends):
    """The small blind's average result in chips with every flop pot at its equity, and what a flop pot of each line weighs."""
    counts, e = pf.pair_counts(), pf.class_equity(); total, all_pairs, weight = 0.0, counts.sum(), {}
    for name, n, a, b, last in ends:
        m = float(a @ counts @ b)
        if n.kind == "fold": total += m * (-n.bets[0] if last == 0 else n.bets[1])
        else:
            total += float(a @ (counts * e) @ b) * sum(n.bets) - m * n.bets[0]
            if not n.all_in and m / all_pairs > 1e-6: weight[name] = m * sum(n.bets) / all_pairs
    return total / all_pairs, weight

if __name__ == "__main__" and sys.argv[1] != "score":
    stack, first, count, out = float(sys.argv[2 - 1]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; t0 = time.time()
    g, sols = games(stack, json.load(open(sys.argv[2]))["stacks"][str(round(stack))]["classes"]); ex = {k: exact(v) for k, v in g.items()}
    apart = float(np.average(np.abs(np.subtract(*(s.solver.average_strategy(0) for s in sols))).sum(0) / 2, weights=[len(pf.class_combos()[c]) for c in pf.CLASSES]))
    res = {"stack": stack, "exact": {k: v[0] for k, v in ex.items()}, "weight": {k: v[1] for k, v in ex.items()}, "first decision differs": apart, "flops": {}}
    for f in range(first, first + count):
        res["flops"][f] = {k: {name: flop(name, n, a, b, f, stack * BB - max(n.bets)) for name, n, a, b, _ in ends if name in ex[k][1]} for k, ends in g.items()}
        json.dump(res, open(out, "w")); print(f"flop {f}, {time.time() - t0:.0f}s", flush=True)
elif __name__ == "__main__":
    rs = [json.load(open(f)) for f in sys.argv[2:]]; r0 = rs[0]; assert all(r["stack"] == r0["stack"] and all(abs(r["exact"][k] - r0["exact"][k]) < .05 for k in r0["exact"]) for r in rs); flops = {f: v for r in rs for f, v in r["flops"].items()}
    def duel(use):
        v = {k: r0["exact"][k] + sum(w * sum(flops[f][k][n][0] for f in use) / sum(flops[f][k][n][1] for f in use) for n, w in r0["weight"][k].items()) for k in r0["exact"]}
        return (v["new in the small blind"] - v["new in the big blind"]) / 2 / BB * 100  # bb per 100 hands, both seats
    ids = sorted(flops, key=int); d = duel(ids); j = np.array([duel([x for x in ids if x != f]) for f in ids]); n = len(ids); e = float(np.sqrt((n - 1) / n * ((j - j.mean()) ** 2).sum()))
    print(f"{r0['stack']:g}bb, {n} flops for each line: the new calibration wins {d:+.2f} +- {e:.2f} bb/100 ({d / max(e, 1e-9):+.1f} SE); the first decision differs on {100 * r0['first decision differs']:.0f}% of hands")
    print("verdict:", "NOT COMPLETE" if n < 96 else "the new one replaces today's" if d > 2 * e else "today's stays")
