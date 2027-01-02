"""cross.py SPOTS FIRST [RIVERS]: what does a player win who knows our answers and picks its best play over the turn AND the river?
Our play is the bot's: the turn from one solve, then at every river card a new solve with the ranges the turn left (both fixed).
The whole game (RIVERS river cards, the bot's sizes on both streets) solved long is the yardstick. Percent of the pot at the turn.
  turn only : our turn play is the bot's, our river play the best there is for it: what the turn solve itself gives up
  as played : our river play is the bot's too. The difference is the price of starting the river with fixed ranges"""
import sys, time, numpy as np
from pokerlab.solver import preflop as pf
from pokerlab.solver.lookahead import LookaheadSolver
from pokerlab.solver.postflop import ComboPayoffs, solve_spot
from pokerlab.solver.ranges import COMBOS, card_mask, expand_classes
from pokerlab.solver.street import DECISION, FOLD, LEAF, Sizing, StreetSolver, build_street
from pokerlab.strategies.gto import UNLIKELY
P, OURS = 1000.0, Sizing(); C = np.array(COMBOS)

class Whole(LookaheadSolver):
    """The two-street game; locked nodes are locked in both players' passes."""
    def _update_current(self, p):
        super()._update_current(p)
        for n in self.locks: self._current[n][:] = self._locked(n, self._current[n])

def whole(board, ranges, s, k, its, locks=None):
    idx = tuple(np.flatnonzero(r > 0) for r in ranges); tree = build_street(P, (0., 0.), (s, s), 0, OURS, 100.0)
    g = Whole(tree, tuple(r[i] for r, i in zip(ranges, idx)), ComboPayoffs(*idx, board, 60), idx, board, (s, s), river_sizing=OURS, river_cards=k)
    if locks: g.locks.update(locks)
    g.iterate(its); g.combos, g.board = idx, tuple(board); return g

def full(sol, node):
    """Everybody's play at a node; hands the solve left out play like the average of the range (the bot always keeps its own hand)."""
    out = sol.full_strategy(node); p = sol.tree.nodes[node].player; w = sol.solver.ranges[p]; a = sol.solver.average_strategy(node)
    gone = np.ones(1326, bool); gone[sol.combos[p]] = False
    if not sol.others: out[:, gone] = ((a * w).sum(1) / max(w.sum(), 1e-12))[:, None]
    return out

def reaches(tree, ranges, sigma):
    """Both ranges at every node, by the bot's own rule for actions that never happen."""
    out = [None] * len(tree.nodes); out[0] = tuple(ranges)
    for i, n in enumerate(tree.nodes):
        for a, c in enumerate(n.children):
            r = list(out[i]); u = r[n.player] * sigma[i][a]; r[n.player] = u if u.sum() > 1e-9 * r[n.player].sum() else r[n.player]; out[c] = tuple(r)
    return out

def best(g, v, turn, river):
    """v's best response over both streets. turn[node] = (actions, 1326); river(leaf, card) = {node: strategy} for the other player."""
    u = 1 - v; tree = g.tree; iu, iv = g.combos[u], g.combos[v]
    def value(i, reach):
        n = tree.nodes[i]
        if n.kind == DECISION:
            if n.player == v: return np.max([value(c, reach) for c in n.children], axis=0)
            return sum(value(c, reach * turn[i][a][iu]) for a, c in enumerate(n.children))
        if n.kind == FOLD or n.all_in: return g._terminal(n, v, reach)
        total = np.zeros(len(iv)); sub = g.subtrees[i]
        for c in g.cards:
            keep = [(C[g.combos[p]] != c).all(1) for p in (0, 1)]; idx = [g.combos[p][keep[p]] for p in (0, 1)]
            rng = [None, None]; rng[u] = reach[keep[u]]; rng[v] = np.ones(keep[v].sum())
            s = StreetSolver(sub, tuple(rng), ComboPayoffs(*idx, g.board + (int(c),))); s.locks.update({m: (1.0, x[:, idx[u]]) for m, x in river(i, int(c)).items() if sub.nodes[m].player == u})
            total[keep[v]] += s._values(0, v, rng[u], True)
        return total * g.weight[v] - n.bets[v] * g.payoffs.mass(v, reach)
    return float(g.ranges[v] @ value(0, g.ranges[u])) / g.pair_mass()

def own_river(g):
    """The river play stored in a two-street solution, as ``best`` wants it."""
    start = dict(zip(g.leaves, g.sub.roots)); at = {int(c): k for k, c in enumerate(g.cards)}
    def river(leaf, c):
        k, out = at[c], {}
        for m, n in enumerate(g.subtrees[leaf].nodes):
            if n.kind != DECISION: continue
            q, row = n.player, g.sub.row[start[leaf] + m]; w = g._sub_sums[q][k, row:row + len(n.actions), :g.river.count[q][k]].astype(float); t = w.sum(0)
            x = np.full((len(n.actions), 1326), 1 / len(n.actions)); x[:, g.combos[q][g.river.live[q][k, :w.shape[1]]]] = np.where(t > 0, w / np.where(t > 0, t, 1), 1 / len(n.actions)); out[m] = x
        return out
    return river

def peak():
    import ctypes; b = (ctypes.c_size_t * 10)(); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(b), 80); return b[1] / 2 ** 30  # peak working set

def spots(first, n):
    sol = pf.solve_preflop(200, iterations=600, lines=pf.measured_realization(200)); tr = sol.tree
    def path(*labels):
        i, out = 0, []
        for l in labels: a = [x.split(":")[0] for x in tr.nodes[i].actions].index(l); out.append((i, a)); i = tr.nodes[i].children[a]
        return out
    lines = [path("raise", "call"), path("raise", "raise", "call"), path("call", "check"), path("raise", "call")]
    for k in range(first, first + n):
        g = np.random.default_rng(9000 + k); board = tuple(int(c) for c in g.choice(52, 4, replace=False)); m = card_mask(board)
        r0, r1 = (expand_classes(dict(zip(pf.CLASSES, sol.range_after(lines[k % 4], p)))) * m * np.where(g.random(1326) < .45, 1., .05) for p in (1, 0))
        yield k, board, (r0, r1), [2., 5., 10., 20.][int(g.integers(4))] * P

def bot_turn(board, ranges, s, k): return solve_spot(board, ranges, P, (0., 0.), (s, s), 0, OURS, 100.0, iterations=100, min_weight=0.0, drop=UNLIKELY, lookahead=True, river_cards=k, others=True)

def bot_river(board, tree, reach, s, solve=None):
    """The bot's river: a new solve with the ranges the turn play left."""
    done = {}
    def river(leaf, c):
        if (leaf, c) not in done:
            n = tree.nodes[leaf]; r = tuple(x * card_mask(board + (c,)) for x in reach[leaf])
            y = solve_spot(board + (c,), r, P + sum(n.bets), (0., 0.), (s - n.bets[0], s - n.bets[1]), 0, OURS, 100.0, iterations=300, min_weight=1e-3)
            done[leaf, c] = {m: full(y, m).astype(np.float32) for m, q in enumerate(y.tree.nodes) if q.kind == DECISION}
        return done[leaf, c]
    return river

if __name__ == "__main__":
    n, first, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 12; rows = []; t0 = time.time(); long = 400
    for q, board, ranges, s in spots(first, n):
        t = [time.time()]; g = whole(board, ranges, s, k, long); val = g.expected_values(); gap = 100 * max(b - e for b, e in zip(g.best_response_values(), val)) / P; t.append(time.time())
        x = bot_turn(board, ranges, s, k); turn = {i: full(x, i) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION}; reach = reaches(x.tree, ranges, turn); river = bot_river(board, x.tree, reach, s)
        if q == first:  # the machinery against the solver's own best response
            mine = {i: np.zeros((len(m.actions), 1326)) for i, m in enumerate(g.tree.nodes) if m.kind == DECISION}
            for i in mine: mine[i][:, g.combos[g.tree.nodes[i].player]] = g.average_strategy(i)
            print("check", [round(100 * best(g, v, mine, own_river(g)) / P, 3) for v in (0, 1)], "solver says", [round(100 * b / P, 3) for b in g.best_response_values()], flush=True)
        row = {}
        for v in (0, 1):
            h = whole(board, ranges, s, k, long // 2, {i: (1.0, turn[i][:, g.combos[1 - v]]) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION and m.player != v})
            row[v] = (100 * (h.best_response_values()[v] - val[v]) / P, 100 * (best(g, v, turn, river) - val[v]) / P)
        t.append(time.time()); rows.append((row, s / P, gap)); print(f"{q} spr {s / P:.0f} yardstick gap {gap:.2f}", {("first" if 1 - v == 0 else "last") + " to act is us": tuple(round(z, 2) for z in row[v]) for v in (1, 0)}, f"{t[1] - t[0]:.0f}+{t[2] - t[1]:.0f}s, {len(g.leaves)} river starts, peak {peak():.2f} GB", flush=True)
    say = lambda v: f"{np.mean(v):.2f}+-{np.std(v, ddof=1) / len(v) ** .5:.2f}" if len(v) > 1 else str(v)
    for name, vs in (("we act first", (1,)), ("we act last", (0,)), ("both", (0, 1))):
        a, b = (np.array([np.mean([r[0][v][j] for v in vs]) for r in rows]) for j in (0, 1)); print(f"{name}: turn only {say(a)}, as played {say(b)}, price of the river solves {say(b - a)}  (% of the pot, one SE, {len(rows)} spots, {time.time() - t0:.0f}s)")
