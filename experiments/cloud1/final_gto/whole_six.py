"""whole_six.py SPOT OUT TURNS RIVERS: whole_hand.py on hands that really come up six-handed (six_spots.by_money: real pot, stacks and ranges, drawn in proportion to the money in the pot).
Percent of the pot on the flop that a perfect opponent, who knows all our answers, wins from us on flop, turn and river together; bb100 = that times MONEY, a player's two-player flop pots in bb per 100 hands.
The opponent bets the sizes the bot knows. env WAYS as in whole_hand.py."""
import gc, json, os, sys, time, numpy as np
import whole_hand as wh
from six_spots import by_money, ranges
MONEY = 116.7  # six_spots.py 30000
spot, out, K, R = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); names = [list(wh.WAYS)[int(i)] for i in os.environ.get("WAYS", "0,2").split(",")]
d = list(by_money(1, spot) if spot < 900 else by_money(9, spot - 899))[-1]; full = ranges(d); s, bb = wh.P * d["behind"] / d["pot"], wh.P / d["pot"]
def sized(f, at):
    def g(*a, **k): assert a[at] == 100.0; return f(*a[:at], bb, *a[at + 1:], **k)
    return g
wh.build_street, wh.solve_spot = sized(wh.build_street, 5), sized(wh.solve_spot, 7)
row = {"spot": spot, "hand": d["number"], "seats": d["live"], "raises": d["raises"], "pot": d["pot"], "behind": d["behind"], "board": [int(c) for c in d["board"]], "world": [K, R], "ways": {}}
print(f"spot {spot}: seats {d['live']}, {d['raises']} raises, pot {d['pot']:.1f} bb, {d['behind']:.1f} behind, {[int((r > 0).sum()) for r in full]} hands, {K} turn cards with {R} rivers each", flush=True)
for name in names:
    t = time.time(); h = wh.Hand(d["board"], full, s, wh.WAYS[name], K, R); wins = h.cost(); seats = [100 * (b - a) / wh.P for b, a in wins]
    row["ways"][name] = {"cost": float(np.mean(seats)), "seats": seats, "wins": wins, "solves": h.solves, "all": time.time() - t}
    print(f"{name}: {np.mean(seats):.2f} percent of the pot a seat {np.round(seats, 2)}, {h.solves[0]} turns, {h.solves[1]} rivers, {time.time() - t:.0f}s, peak {wh.peak():.2f} GB", flush=True); del h; gc.collect()
json.dump([row], open(out, "w"), indent=1)
