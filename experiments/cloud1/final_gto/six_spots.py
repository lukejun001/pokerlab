"""six_spots.py HANDS: where the money of six-handed hands goes, by the stored strategy as the bot plays it (actions under 4 percent left out), 100bb, no rake.
deal(number) plays hand ``number`` before the flop: what came of it, and for a flop the board, pot, stacks behind (big blinds), places and the ranges the bot works with.
spots(first, n): the first n flops with two players from hand 1,000,000 * first on, each as often as it comes up."""
import random, sys, numpy as np
from functools import lru_cache
from pokerlab.solver.blueprint import CALL, FOLD, FOLDED_OUT, SHOWDOWN
from pokerlab.solver.preflop import CLASSES
from pokerlab.solver.ranges import COMBOS, card_mask, combo_classes, expand_classes
from pokerlab.strategies.blueprint import DEFAULT, load_blueprint
ORDER = (4, 5, 0, 1, 2, 3)  # who acts first after the flop: small blind, big blind, then the button last
B = load_blueprint(str(DEFAULT)); T = B.tree; STACK = float(B.spec["stack"])
KIND = {tuple(sorted(c)): CLASSES.index(k) for c, k in zip(COMBOS, combo_classes())}

@lru_cache(None)
def raw(node): return B.strategy(node)

@lru_cache(None)
def play(node): x = raw(node); x = np.where(x < 0.04, 0, x); return (x / x.sum(1, keepdims=True)).cumsum(1)

def deal(number):
    g = random.Random(f"six-{number}"); deck = g.sample(range(52), 15); hands = [KIND[tuple(sorted(deck[2 * p:2 * p + 2]))] for p in range(6)]; node, path, live = 0, [], set(range(6))
    while T.player[node] >= 0 and T.street[node] == 0:
        p = int(T.player[node]); k = min(int(np.searchsorted(play(node)[hands[p]], g.random(), side="right")), T.count[node] - 1); edge = T.start[node] + k; path.append((node, k))
        if T.action[edge] == FOLD: live.discard(p)
        node = int(T.child[edge])
    paid = np.array(T.paid[node], float); out = dict(number=number, live=[p for p in ORDER if p in live], pot=float(paid.sum()), paid=paid)
    if T.player[node] == FOLDED_OUT or len(live) == 1: return {**out, "end": "fold"}
    if T.player[node] == SHOWDOWN or paid.max() >= STACK: return {**out, "end": "all-in"}
    raises = len({float(T.to[T.start[n] + k]) for n, k in path if T.action[T.start[n] + k] not in (FOLD, CALL)})
    return {**out, "end": "flop", "board": tuple(deck[12:15]), "path": path, "behind": STACK - float(paid.max()), "raises": raises}

def ranges(spot):
    got = []
    for p in spot["live"]:
        r = np.ones(len(CLASSES))
        for node, k in spot["path"]:
            if T.player[node] == p: r = r * raw(node)[:, k]
        x = expand_classes(dict(zip(CLASSES, r))) * card_mask(spot["board"]); got.append(np.where(x > 1e-3 * x.max(), x, 0.0))
    return got

def spots(first, n):
    k = 1_000_000 * first
    while n:
        d = deal(k); k += 1
        if d["end"] == "flop" and len(d["live"]) == 2: n -= 1; yield d

def by_money(first, n):
    """n flops with two players, each with a chance in proportion to its pot: the mean cost in percent of the pot, times a player's pots per 100 hands, is bb per 100 hands."""
    g = random.Random(f"money-{first}")
    for d in spots(first, 10 ** 9):
        if g.random() < d["pot"] / (2 * STACK):
            yield d; n -= 1
            if not n: return

if __name__ == "__main__":
    n = int(sys.argv[1]); rows = [deal(-1 - k) for k in range(n)]; total = sum(d["pot"] for d in rows)
    def line(name, x):
        if x: seats = sum(len(d["live"]) for d in x); print(f"{name:34} {100 * len(x) / n:5.1f}% of hands, a player is in {100 * seats / 6 / n:5.1f}%, pot {np.mean([d['pot'] for d in x]):5.1f} bb, {100 * sum(d['pot'] for d in x) / total:4.1f}% of the money; a player's pots per 100 hands {100 * sum(len(d['live']) * d['pot'] for d in x) / 6 / n:6.1f} bb")
    flop = [d for d in rows if d["end"] == "flop"]
    line("no flop: folded", [d for d in rows if d["end"] == "fold"]); line("no flop: all-in", [d for d in rows if d["end"] == "all-in"]); line("flop, two players", [d for d in flop if len(d["live"]) == 2])
    for r in sorted({d["raises"] for d in flop}): line(f"   two players, {r} raises", [d for d in flop if len(d["live"]) == 2 and d["raises"] == r])
    for k in range(3, 7): line(f"flop, {k} players", [d for d in flop if len(d["live"]) == k])
    x = [d["behind"] / d["pot"] for d in flop if len(d["live"]) == 2]; print("stacks behind / pot, two players: 10, 50, 90 percent", np.round(np.percentile(x, [10, 50, 90]), 1))
