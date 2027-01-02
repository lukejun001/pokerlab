"""whole_hand.py SPOT OUT [TURNS RIVERS]: how much does a perfect opponent win from us over a whole heads-up hand from the flop on, with us playing as at the table?
The bot solves the flop; when a turn card falls it solves the turn afresh, and on every river card the river. The opponent knows all of these answers and plays flop, turn and river as well as possible.
Cost of a seat = what the best play wins in that seat against us, less what we win there against ourselves, in percent of the pot on the flop. Nobody could win anything that way from a player in
equilibrium, and no yardstick solution is needed.
The world has TURNS turn cards with RIVERS river cards each, for us and for the opponent, so that nobody gains by knowing the sample. At the table a flop solve looks at two rivers for each of its turn cards,
98 runouts in all (32 without thorough=true); here it looks at as many of the world's as leave the mean over the runouts as uncertain as that (``flop_rivers``). What a small world leaves out: that the default
flop solve sees only 16 of the 49 turn cards, and that what a gate on the turn promises rests on two rivers for that one card (flopturn_gate.py has both).
env WAYS: numbers, comma separated. env CHECK=1: our own machinery against the solver's best response on the turn (must agree)."""
import contextlib, gc, json, os, pathlib, random, sys, time, numpy as np
HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "flop_to_turn"), str(HERE)]
import flopturn as ft
import cross
import flopturn_gate as fg
import pokerlab.solver.deepflop as df
import pokerlab.solver.gate as gt
import pokerlab.solver.lookahead as la
from pokerlab.solver.postflop import ComboPayoffs, SpotSolution, solve_spot
from pokerlab.solver.ranges import card_mask
from pokerlab.solver.street import DECISION, FOLD, StreetSolver, build_street
from pokerlab.strategies.gto import UNLIKELY
P, OURS = ft.P, ft.OURS
TODAY = dict(turns=16, flop=60, planned=False, turn=100, menu=None, river=300, gate=False)
WAYS = {"today": {}, "thorough": dict(turns=49, flop=150, planned=True, turn=300, menu=OURS, river=1000), "thorough, gate on the turn": dict(turns=49, flop=150, planned=True, turn=300, menu=OURS, river=1000, gate=True),
        "thorough, but today's flop": dict(turn=300, menu=OURS, river=1000)}


def peak():
    if os.name == "nt": return ft.peak()
    import resource; return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** (30 if sys.platform == "darwin" else 20)


@contextlib.contextmanager
def rivers(sample):
    """Every solver built inside takes its river cards from ``sample(board, size)``."""
    kept = la.river_sample, df.river_sample; la.river_sample = df.river_sample = sample
    try: yield
    finally: la.river_sample, df.river_sample = kept


def flop_rivers(turns, K, R):
    """How many of the R rivers of each of K turn cards: (1 / r - 1 / R) / K = (1 / 2 - 1 / 48) / turns."""
    return max(1, min(R, round(1 / (1 / R + K * (1 / 2 - 1 / 48) / turns))))


class Hand:
    """One flop and our play on it. Ranges are 1326 weights."""
    def __init__(self, board, full, s, way, K, R):
        self.board, self.full, self.s, self.way, self.R = tuple(board), full, s, {**TODAY, **way}, R; w = self.way; self.solves, self.spent = [0, 0], [0.0, 0.0]
        self.idx = tuple(np.flatnonzero(r) for r in full); ranges = tuple(r[i] for r, i in zip(full, self.idx))
        few = flop_rivers(w["turns"], K, R); self.sample = lambda b, size: np.array(sorted(random.Random(f"flop-{tuple(sorted(b))}").sample(list(fg.other_rivers(b, R)), size)))
        t = time.time()
        with rivers(self.sample): self.x = x = df.DeepFlopSolver(build_street(P, (0., 0.), (s, s), 0, OURS, 100.0), ranges, ComboPayoffs(*self.idx, self.board, 100), self.idx, self.board, (s, s), K, few)
        if w["planned"]: x.planned = w["flop"]
        x.iterate(w["flop"]); self.flop = {i: x.average_strategy(i) for i, m in enumerate(x.tree.nodes) if m.kind == DECISION}; self.reach = ft.reaches(x.tree, ranges, self.flop)
        self.mine = SpotSolution(x, self.idx, self.board, (s, s), True, full); self.flop_time = time.time() - t
    def wide(self, q, r): out = np.zeros(1326); out[self.idx[q]] = r; return out

    def solve(self, i, c, u, own_river):
        """Our play as seat ``u`` on turn card ``c`` after flop end ``i`` and on every river after it, as at the table: (judge, tree, its turn play, its river play, the turn solution)."""
        v, w, n, b4 = 1 - u, self.way, self.x.tree.nodes[i], self.board + (int(c),); live4 = card_mask(b4); pot, behind = P + sum(n.bets), tuple(self.s - b for b in n.bets); t = time.time()
        r = [self.wide(q, self.reach[i][q]) * live4 for q in (0, 1)]; gate = gt.turn_gate(self.mine, i, v, self.full[v], int(c), even=False) if w["gate"] else None
        if gate:  # its promise is worked out on the rivers the flop solution knows
            promise = gate.worth
            def worth(*a):
                with rivers(self.sample): return promise(*a)
            gate.worth = worth
        with rivers(fg.other_rivers):
            y = solve_spot(b4, tuple(r), pot, (0., 0.), behind, 0, OURS, 100.0, iterations=w["turn"], min_weight=0.0, drop=0.0 if own_river else UNLIKELY, lookahead=True, river_cards=self.R, others=True,
                           river_sizing=OURS if own_river else w["menu"], gate=gate)
        self.solves[0] += 1; self.spent[0] += time.time() - t; tree = y.tree; play = {j: y.full_strategy(j) for j, m in enumerate(tree.nodes) if m.kind == DECISION}; reach = cross.reaches(tree, r, play); river = {}
        if own_river: y.solver.combos, y.solver.board = y.combos, b4; return play, cross.own_river(y.solver), y
        came = y.given[v] if y.extra is None else np.maximum(y.given[v], y.extra)
        for j in y.solver.leaves:
            if reach[j][u].sum() <= 1e-9 * self.full[u].sum(): continue
            for card in map(int, y.solver.cards):
                t = time.time(); m = tree.nodes[j]; dead = card_mask(b4 + (card,))
                z = solve_spot(b4 + (card,), tuple(q * dead for q in reach[j]), pot + sum(m.bets), (0., 0.), tuple(b - a for a, b in zip(m.bets, behind)), 0, OURS, 100.0, iterations=w["river"], min_weight=1e-3, gate=gt.river_gate(y, j, v, came, card))
                river[j, card] = {k: cross.full(z, k).astype(np.float32) for k, q in enumerate(z.tree.nodes) if q.kind == DECISION and q.player == u}; self.solves[1] += 1; self.spent[1] += time.time() - t
        return play, lambda j, card: river.get((j, card), {}), y

    def turn(self, i, c, own_river=False):
        """(best, as played): for each seat what its hands (all of idx[v]) win from here on, in chips times the weight of the other's hands they can face, with its best play or our own, against our play."""
        n, b4 = self.x.tree.nodes[i], self.board + (int(c),); live4 = card_mask(b4); pot, behind = P + sum(n.bets), tuple(self.s - b for b in n.bets); r = [self.wide(q, self.reach[i][q]) * live4 for q in (0, 1)]
        none = [np.zeros(len(self.idx[v])) for v in (0, 1)]
        if min(r[q].sum() / self.full[q].sum() for q in (0, 1)) <= 1e-9 and max(r[q].sum() / self.full[q].sum() for q in (0, 1)) <= 1e-9: return none, none
        hands = [j[live4[j]] for j in self.idx]  # a judge in which every hand of both players is present
        with rivers(fg.other_rivers): judge = la.LookaheadSolver(build_street(pot, (0., 0.), behind, 0, OURS, 100.0), tuple(r[q][hands[q]] for q in (0, 1)), ComboPayoffs(*hands, b4, 48), tuple(hands), b4, behind, river_cards=self.R, river_sizing=OURS)
        ours = [self.solve(i, c, u, own_river) if r[u].sum() > 1e-9 * self.full[u].sum() else None for u in (0, 1)]; tree = judge.tree; out = []
        for best in (True, False):
            got = []
            for v in (0, 1):
                u = 1 - v
                if ours[u] is None or (not best and ours[v] is None): got.append(none[v]); continue
                play, mine, y = ours[u]; own = None if best else ours[v]; assert (judge.cards == y.solver.cards).all() and len(tree.nodes) == len(y.tree.nodes)
                def value(j, w):  # w: weight of our hands (1326) that got here
                    m = tree.nodes[j]
                    if m.kind == DECISION and m.player == v: x = [value(k, w) for k in m.children]; return np.max(x, axis=0) if best else sum(a * own[0][j][k][hands[v]] for k, a in enumerate(x))
                    if m.kind == DECISION: return sum(value(k, w * play[j][a]) for a, k in enumerate(m.children))
                    wu = w[hands[u]]
                    if m.kind == FOLD or m.all_in: return judge._terminal(m, v, wu)
                    total = np.zeros(len(hands[v]))
                    if wu.sum() <= 1e-9 * self.full[u].sum(): return total
                    for card in map(int, judge.cards):
                        b5 = b4 + (card,); dead = card_mask(b5); on = [h[dead[h]] for h in hands]; ranges = [None, None]; ranges[u], ranges[v] = w[on[u]], np.ones(len(on[v]))
                        last = StreetSolver(judge.subtrees[j], tuple(ranges), ComboPayoffs(*on, b5)); last.locks.update({k: (1.0, z[:, on[u]]) for k, z in mine(j, card).items() if last.tree.nodes[k].player == u})
                        if not best: last.locks.update({k: (1.0, z[:, on[v]]) for k, z in own[1](j, card).items() if last.tree.nodes[k].player == v})
                        total[dead[hands[v]]] += last._values(0, v, ranges[u], best)
                    return total * judge.weight[v] - m.bets[v] * judge.payoffs.mass(v, wu)
                x = np.zeros(len(self.idx[v])); x[live4[self.idx[v]]] = value(0, r[u]); got.append(x)
            out.append(got)
        if own_river: self.reference = [y.solver._values(0, v, r[1 - v][y.combos[1 - v]], b) for b in (True, False) for v in (0, 1)], [live4[self.idx[v]] & (r[v][self.idx[v]] > 0) for v in (0, 1)]
        return out

    def cost(self):
        """Per seat: (what the best play wins, what we win ourselves), chips."""
        x, tree = self.x, self.x.tree; ends = {i: [self.turn(i, c) for c in x.turns] for i in x.leaves}; out = []
        for v in (0, 1):
            u, got = 1 - v, []
            for kind in (0, 1):
                def value(i):
                    n = tree.nodes[i]
                    if n.kind == DECISION:
                        a = [value(c) for c in n.children]
                        return sum(a) if n.player == u else np.max(a, axis=0) if kind == 0 else sum(z * self.flop[i][k] for k, z in enumerate(a))
                    if i in ends: return sum(e[kind][v] for e in ends[i]) * x.weight[v] - n.bets[v] * x.payoffs.mass(v, self.reach[i][u])
                    return x._terminal(n, v, self.reach[i][u])
                got.append(float(x.ranges[v] @ value(0)) / x.pair_mass())
            out.append(got)
        return out


if __name__ == "__main__":
    spot, out, (K, R) = int(sys.argv[1]), sys.argv[2], (int(a) for a in (sys.argv[3:5] or (2, 3))); names = [list(WAYS)[int(i)] for i in os.environ.get("WAYS", "0,3,1,2").split(",")]; t0 = time.time()
    q, board, full, s = next(iter(ft.spots(spot, 1))); row = {"spot": q, "spr": s / P, "world": [K, R], "ways": {}}; print(f"spot {q}: {s / P:.0f} pots behind, {K} turn cards with {R} rivers each", flush=True)
    for name in names:
        t = time.time(); h = Hand(board, full, s, WAYS[name], K, R)
        if os.environ.get("CHECK") and not h.way["gate"]:  # with a gate each seat has a solve of its own: no single solution to compare with
            for i in h.x.leaves[:3]:
                a = h.turn(i, h.x.turns[0], own_river=True); wants, at = h.reference
                for k, (want, (kind, v)) in enumerate(zip(wants, ((0, 0), (0, 1), (1, 0), (1, 1)))):
                    d = np.abs(a[kind][v][at[v]] - want).max(); print("check", i, "best" if kind == 0 else "as played", v, f"largest difference {d:.4f} of {np.abs(want).max():.1f}", flush=True); assert d <= 1e-5 * np.abs(want).max() + 0.1  # single precision
            h.solves, h.spent = [0, 0], [0.0, 0.0]
        wins = h.cost(); seats = [100 * (b - a) / P for b, a in wins]
        row["ways"][name] = {"cost": float(np.mean(seats)), "seats": seats, "wins": wins, "flop": h.flop_time, "solves": h.solves, "seconds": h.spent, "all": time.time() - t}
        print(f"{name}: {np.mean(seats):.2f} percent of the pot a seat {np.round(seats, 2)}, as played the seats win {np.round([100 * a / P for _, a in wins], 2)}, flop {h.flop_time:.0f}s, {h.solves[0]} turns {h.spent[0]:.0f}s, "
              f"{h.solves[1]} rivers {h.spent[1]:.0f}s, all {time.time() - t:.0f}s, peak {peak():.2f} GB", flush=True)
        del h; gc.collect()
    json.dump([row], open(out, "w"), indent=1)
