"""asplayed.py SPOT OUT [RIVERS]: what does a player win who knows our answers on the turn and on every river card, and plays both as well as possible? Percent of the pot,
average of both seats, for four versions of us: the turn solve that expects one river bet ("old") or a bet and a raise ("new"), and the river taking the ranges for granted ("fixed")
or allowing for hands that should not be there ("gate", the bot today). Rule: asplayed_rule.txt."""
import json, os
import sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cross import *
from pokerlab.solver.street import StreetSolver

class Gate(StreetSolver):
    """A river solve in which hands of player ``v`` may leave for the value ``out`` instead of playing."""
    def start(self, v, base, extra, out):
        self.v, self.base, self.extra, self.out = v, base, extra, out; self.rin, self.rout = np.zeros_like(out), np.zeros_like(out); self.come = np.ones_like(out); self._mix(); return self
    def _mix(self):
        r = list(self.ranges); r[self.v] = self.base + self.extra * self.come; self.ranges = tuple(r)
    def iterate(self, n=1):
        for _ in range(n):
            self.iterations += 1
            for p in (0, 1):
                self._update_current(p); self._traverse(p)
                if p == self.v:
                    val = self._values_buffer[p][0]; now = self.come * val + (1 - self.come) * self.out; d = self._schedule()[1]
                    self.rin = np.maximum(d * self.rin + val - now, 0); self.rout = np.maximum(d * self.rout + self.out - now, 0); t = self.rin + self.rout
                    self.come = np.where(t > 0, self.rin / np.where(t > 0, t, 1), 1.0); self._mix()

def stored(x, board):
    """The river play inside the bot's turn solution; hands it left out play like the average."""
    g = x.solver; g.combos, g.board = x.combos, tuple(board); inner = own_river(g); done = {}
    def river(leaf, c):
        if (leaf, c) not in done:
            out = inner(leaf, c)
            for m, s in out.items():
                q = g.subtrees[leaf].nodes[m].player; gone = np.ones(1326, bool); gone[x.combos[q]] = False; w = g.ranges[q]; s[:, gone] = ((s[:, x.combos[q]] * w).sum(1) / w.sum())[:, None]
            done[leaf, c] = out
        return done[leaf, c]
    return river

def gate_river(board, x, reach, ranges, s, v, A, B, its=300):
    u = 1 - v; inner = stored(x, board); done = {}
    def river(leaf, c):
        n = x.tree.nodes[leaf]; live = np.flatnonzero(card_mask(board + (c,))); ru = reach[leaf][u][live]; use = np.flatnonzero(ru > 1e-3 * ru.max()); iu = live[use]
        iv = live[ranges[v][live] > 0]; idx = (iu, iv) if u == 0 else (iv, iu); pay = ComboPayoffs(*idx, board + (c,)); ones = np.ones(len(iv)); rng = lambda b: (reach[leaf][u][iu], b) if u == 0 else (b, reach[leaf][u][iu])
        small = StreetSolver(x.solver.subtrees[leaf], rng(ones), pay); small.locks.update({m: (1.0, z[:, iu]) for m, z in inner(leaf, c).items() if small.tree.nodes[m].player == u})
        out = small._values(0, v, reach[leaf][u][iu], True)
        tree = build_street(P + sum(n.bets), (0., 0.), (s - n.bets[0], s - n.bets[1]), 0, OURS, 100.0); base = A * reach[leaf][v][iv]; extra = B * ranges[v][iv]
        g = Gate(tree, rng(base + extra), pay).start(v, base, extra, out); g.iterate(its); res = {}
        for m, q in enumerate(tree.nodes):
            if q.kind == DECISION and q.player == u:
                a = g.average_strategy(m); w = reach[leaf][u][iu]; z = np.repeat(((a * w).sum(1) / w.sum())[:, None], 1326, 1); z[:, iu] = a; res[m] = z
        return res
    return river

RIVER = {"old": Sizing(bets=(0.75,), raises=(), max_raises=1, all_in=False), "new": Sizing(bets=(0.75,), raises=(1.0,), max_raises=2, all_in=False)}
if __name__ == "__main__":
    spot, out, k, t0 = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 12, time.time(); q, board, ranges, s = next(iter(spots(spot, 1)))
    g = whole(board, ranges, s, k, 400); val = g.expected_values(); row = {"spot": q, "spr": s / P, "gap": 100 * max(b - e for b, e in zip(g.best_response_values(), val)) / P, "ways": {}}; g._sub_regrets = g._sub_sums = g._regrets = None
    for which, menu in RIVER.items():
        x = solve_spot(board, ranges, P, (0., 0.), (s, s), 0, OURS, 100.0, iterations=100, min_weight=0.0, drop=UNLIKELY, lookahead=True, river_cards=k, others=True, river_sizing=menu)
        turn = {i: full(x, i) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION}; reach = reaches(x.tree, ranges, turn)
        for name in ("fixed", "gate"):
            t, lost, river = time.time(), [], bot_river(board, x.tree, reach, s) if name == "fixed" else None
            for v in (0, 1): lost.append(100 * (best(g, v, turn, river or gate_river(board, x, reach, ranges, s, v, 1.0, 1.0)) - val[v]) / P)
            row["ways"][f"{which} turn, {name}"] = [float(np.mean(lost)), time.time() - t]
    json.dump([row], open(out, "w"), indent=1); print(q, f"spr {s / P:.0f} gap {row['gap']:.2f}", {a: round(b[0], 2) for a, b in row["ways"].items()}, f"{time.time() - t0:.0f}s")
