"""flopturn.py SPOTS FIRST TURNS RIVERS METHOD...: what does a player win who knows our answers on the flop, on every turn card and after?
Our flop is the bot's (solved with 16 turn cards and 2 rivers each). When the turn card falls the bot solves the turn anew, with
the ranges its flop solution left. The game used as the yardstick has TURNS turn cards with RIVERS rivers each, the bot's bets on
flop and turn and its one river bet; our river play is the one inside the turn solve, so only the step flop -> turn is judged.
  flop only : our flop play is the bot's, the rest the best there is for it
  fixed     : the bot today, the flop's ranges taken for granted
  replay    : the turn as it comes out when it is trained along with the flop solve (both ranges as they were in every iteration
              of that solve, for a card that need not be in its sample)
  gate      : the turn solved with the expected range plus every hand the other player had before the flop, which comes along only
              if the turn pays it more than ``replay`` does
  mini      : the turn from a small game with this one turn card, in which our flop play is given and the other player still chooses its own
  wide:W    : the turn solved for a wider range of the other player: what the flop left plus W times every hand it had before
  minigate  : as gate, with what ``mini`` pays instead of ``replay``
Percent of the pot on the flop. The first spot also checks the machinery against the solver's own best response."""
import ctypes, sys, time, numpy as np
import pokerlab.solver.deepflop as df
from pokerlab.solver import compiled as ck, preflop as pf
from pokerlab.solver.lookahead import LookaheadSolver
from pokerlab.solver.postflop import ComboPayoffs, solve_spot
from pokerlab.solver.ranges import COMBOS, card_mask, expand_classes
from pokerlab.solver.street import DECISION, FOLD, Sizing, build_street
P, OURS = 1000.0, Sizing(); C = np.array(COMBOS)

class Recorded(df.DeepFlopSolver):
    """The bot's flop solver, which also notes both players' reach at the ends of the flop in every pass."""
    def __init__(self, *a, **k): super().__init__(*a, **k); self.seen = []
    def _terminals(self, p, reach_o, reach_p, values, skip=()):
        if self._mode == ck.TRAIN:
            r = [None, None]; r[p], r[1 - p] = reach_p[self.leaves].astype(np.float32), reach_o[self.leaves].astype(np.float32); self.seen.append(tuple(r))
        super()._terminals(p, reach_o, reach_p, values, skip)

class Whole(df.DeepFlopSolver):
    """The yardstick; locked nodes are locked in both players' passes."""
    def _update_current(self, p):
        super()._update_current(p)
        for n in self.locks: self._current[n][:] = self._locked(n, self._current[n])

class Replay(LookaheadSolver):
    """A turn trained with the ranges of a recorded flop solve, pass by pass."""
    def play(self, seen):
        for k in range(0, len(seen), 2):
            self.iterations += 1
            for p in (0, 1): self.ranges = seen[k + p]; self._update_current(p); self._traverse(p)
        return self

class Gated(LookaheadSolver):
    def start(self, q, extra, worth): self.q, self.extra, self.worth = q, extra, worth; self.come = np.ones_like(extra); self.a, self.b = np.zeros_like(extra), np.zeros_like(extra); return self
    def _traverse(self, p):
        base, q = self.ranges, self.q; met = base[q] + self.extra * self.come; self.ranges = (met, base[1]) if q == 0 else (base[0], met)
        super()._traverse(p); self.ranges = base
        if p == q:
            v, d = self._values_buffer[p][0], self._schedule()[1]; now = self.come * v + (1 - self.come) * self.worth
            self.a = np.maximum(d * self.a + v - now, 0); self.b = np.maximum(d * self.b + self.worth - now, 0); t = self.a + self.b
            self.come = np.where(t > 0, self.a / np.where(t > 0, t, 1), 1.0)

def whole(board, idx, ranges, s, turns, rivers, its, locks=None):
    tree = build_street(P, (0., 0.), (s, s), 0, OURS, 100.0)
    g = Whole(tree, ranges, ComboPayoffs(*idx, board, 100), idx, board, (s, s), turns, rivers, turn_sizing=OURS)
    if locks: g.locks.update(locks)
    g.iterate(its); return g

def reaches(tree, ranges, sigma):
    out = [None] * len(tree.nodes); out[0] = tuple(ranges)
    for i, n in enumerate(tree.nodes):
        for a, c in enumerate(n.children): r = list(out[i]); r[n.player] = r[n.player] * sigma[i][a]; out[c] = tuple(r)
    return out

def best(g, v, flop, reach, after):
    """v's best response over the whole hand. after(leaf, card) = values of v's hands (all of idx[v]) on this turn card, our reach given."""
    u, tree = 1 - v, g.tree; ends = {}
    for i in g.leaves: ends[i] = sum(after(i, c) for c in g.turns) * g.weight[v] - tree.nodes[i].bets[v] * g.payoffs.mass(v, reach[i][u])
    def value(i):
        n = tree.nodes[i]
        if n.kind == DECISION: x = [value(c) for c in n.children]; return np.max(x, axis=0) if n.player == v else sum(x)
        return ends[i] if i in ends else g._terminal(n, v, reach[i][u])
    return float(g.ranges[v] @ value(0)) / g.pair_mass()

class Turns:
    """Builds turn solvers for one spot: the leaf's pot, only hands that do not hold the card."""
    def __init__(self, g, idx, board, s, rivers): self.g, self.idx, self.board, self.s, self.rivers, self.pay = g, idx, tuple(board), s, rivers, {}
    def alive(self, c): return [(C[i] != c).all(1) for i in self.idx]
    def make(self, cls, leaf, c, r):
        c = int(c); k = self.alive(c); on = tuple(i[m] for i, m in zip(self.idx, k)); n = self.g.tree.nodes[leaf]; behind = tuple(self.s - b for b in n.bets)
        if c not in self.pay: self.pay[c] = ComboPayoffs(*on, self.board + (c,), 48)
        return cls(build_street(P + sum(n.bets), (0., 0.), behind, 0, OURS, 100.0), tuple(np.asarray(x, float)[m] for x, m in zip(r, k)), self.pay[c], on, self.board + (c,), behind, river_cards=self.rivers)
    def back(self, v, c, x): out = np.zeros(len(self.idx[v])); out[self.alive(int(c))[v]] = x; return out

def copied(T, leaf, c, r):
    """A turn solver that holds the yardstick's own play after ``leaf`` on card ``c``."""
    g = T.g; t = g.after[g.turns.index(c)]; s = T.make(LookaheadSolver, leaf, c, r); s.iterations = 1; k = T.alive(int(c)); root = t.flat.roots[g.leaves.index(leaf)]
    for i, n in enumerate(s.tree.nodes):
        if n.kind == DECISION: a = t.flat.row[root + i]; s.strategy_sum[i][:] = t.sums[n.player][a:a + len(n.actions)][:, k[n.player]]
    first = {int(o): j for j, o in enumerate(t.open)}
    for j, i in enumerate(s.leaves):
        here, there = s.sub.roots[j], t.sub.roots[first[int(root + i)]]
        for m, n in enumerate(s.subtrees[i].nodes):
            if n.kind == DECISION:
                a, b, w = s.sub.row[here + m], t.sub.row[there + m], len(n.actions); h = s._sub_sums[n.player].shape[2]; s._sub_sums[n.player][:, a:a + w] = t.sub_sums[n.player][:, b:b + w, :h]
    return s

def peak():
    b = (ctypes.c_size_t * 10)(); k = ctypes.windll.kernel32; k.GetCurrentProcess.restype = ctypes.c_void_p
    k.K32GetProcessMemoryInfo(ctypes.c_void_p(k.GetCurrentProcess()), ctypes.byref(b), 80); return b[1] / 2 ** 30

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
    n, first, K, R = map(int, sys.argv[1:5]); methods = sys.argv[5:] or ["fixed", "replay", "gate"]; rows = []; t0 = time.time(); df.DeepFlopSolver = Recorded; long = 120
    for q, board, full, s in spots(first, n):
        t = time.time(); idx = tuple(np.flatnonzero(r) for r in full); ranges = tuple(r[i] for r, i in zip(full, idx))
        g = whole(board, idx, ranges, s, K, R, long); val, top = g.expected_values(), g.best_response_values(); T = Turns(g, idx, board, s, R); t1 = time.time()
        if q == first:
            mine = {i: g.average_strategy(i) for i, m in enumerate(g.tree.nodes) if m.kind == DECISION}; reach = reaches(g.tree, ranges, mine)
            print("check", [round(100 * best(g, v, mine, reach, lambda i, c: T.back(v, c, copied(T, i, c, reach[i])._values(0, v, reach[i][1 - v][T.alive(int(c))[1 - v]], True))) / P, 3) for v in (0, 1)],
                  "solver says", [round(100 * b / P, 3) for b in top], flush=True)
        g.after = []  # its play is not needed any more, and it is most of the memory
        x = solve_spot(board, tuple(full), P, (0., 0.), (s, s), 0, OURS, 100.0, iterations=60, samples=100, min_weight=0.0, deep=(16, 2)); seen = x.solver.seen
        assert all((a == b).all() for a, b in zip(x.combos, idx)) and len(x.tree.nodes) == len(g.tree.nodes)
        flop = {i: x.solver.average_strategy(i) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION}; reach = reaches(x.tree, ranges, flop); got = {}; t2 = time.time()
        for v in (0, 1):
            h = whole(board, idx, ranges, s, K, R, long // 2, {i: (1.0, z) for i, z in flop.items() if x.tree.nodes[i].player != v}); got["flop only", v] = 100 * (h.best_response_values()[v] - val[v]) / P; del h
        t3 = time.time(); cache = {}
        def turn(kind, v, i, c):
            """v's best response values on turn card c after leaf i, for one way to play the turn."""
            one = kind in ("gate", "mini", "minigate") or kind.startswith("wide"); key = (kind, v if one else None, i, c); k = T.alive(int(c)); ru = reach[i][1 - v][k[1 - v]]
            if kind == "mini": return mini(v, c)[i]
            if key not in cache:
                if kind == "fixed": y = T.make(LookaheadSolver, i, c, reach[i]); y.iterate(100)
                elif kind.startswith("wide"): r = list(reach[i]); r[v] = r[v] + float(kind[5:]) * ranges[v]; y = T.make(LookaheadSolver, i, c, r); y.iterate(100)
                elif kind == "replay":
                    j = x.solver.leaves.index(i); y = T.make(Replay, i, c, reach[i]).play([tuple(a[j][m].astype(float) for a, m in zip(r, k)) for r in seen]); y.ranges = tuple(a[m] for a, m in zip(reach[i], k))
                else: w = turn("mini" if kind == "minigate" else "replay", v, i, c); y = T.make(Gated, i, c, reach[i]).start(v, ranges[v][k[v]], w[k[v]]); y.iterate(100)
                cache[key] = [T.back(z, c, y._values(0, z, reach[i][1 - z][k[1 - z]], True)) if not one or z == v else None for z in (0, 1)]
            return cache[key][v]
        small = {}
        def mini(v, c):
            if (v, c) not in small:
                keep, df.turn_sample = df.turn_sample, lambda b, k: (int(c),)
                h = whole(board, idx, ranges, s, 1, R, 60, {i: (1.0, z) for i, z in flop.items() if x.tree.nodes[i].player != v}); df.turn_sample = keep
                m, u, k = Turns(h, idx, board, s, R), 1 - v, T.alive(int(c)); m.pay = T.pay  # only the values stay in memory
                small[v, c] = {i: T.back(v, c, copied(m, i, c, reach[i])._values(0, v, reach[i][u][k[u]], True)) for i in g.leaves}
            return small[v, c]
        spent = {}
        for m in methods:
            a = time.time()
            for v in (0, 1): got[m, v] = 100 * (best(g, v, flop, reach, lambda i, c: turn(m, v, i, c)) - val[v]) / P
            spent[m] = round(time.time() - a); print(q, m, tuple(round(got[m, v], 2) for v in (0, 1)), spent[m], "s", flush=True)
        rows.append(got); hit = len(set(map(int, g.turns)) & set(map(int, x.solver.turns)))
        print(f"{q} spr {s / P:.0f} yardstick gap {100 * max(b - e for b, e in zip(top, val)) / P:.2f}", {m: tuple(round(got[m, v], 2) for v in (0, 1)) for m in ["flop only", *methods]},
              f"{t1 - t:.0f}+{t2 - t1:.0f}+{t3 - t2:.0f}s, {spent}, {len(g.leaves)} ends, {hit} of {K} cards in the flop's sample, peak {peak():.2f} GB", flush=True)
    say = lambda a: f"{np.mean(a):.2f}+-{np.std(a, ddof=1) / len(a) ** .5:.2f}" if len(a) > 1 else f"{a[0]:.2f}"
    mean = {m: np.array([(r[m, 0] + r[m, 1]) / 2 for r in rows]) for m in ["flop only", *methods]}
    print(f"mean of both seats, {len(rows)} spots, % of the pot, one SE, {time.time() - t0:.0f}s:", {m: say(a) for m, a in mean.items()}, "minus flop only:", {m: say(mean[m] - mean["flop only"]) for m in methods})
