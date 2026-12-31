"""score_exam.py EXPERIMENT.json FILES...: what LBR wins from gto."""
import json, math, sys
C = json.load(open(sys.argv[1], encoding="utf-8"))["configs"]; got = {}
for f in sys.argv[2:]:
    for l in open(f, encoding="utf-8"):
        if l.startswith('{"experiment"'): d = json.loads(l); got.setdefault((d["config"], d["chunk"]), d)
plan = sum(math.ceil(c["hands"] / c["chunk_size"]) for c in C)
for i, c in enumerate(C):
    v = [-100 * d["agents"]["Hero"]["adjusted_deal_sum_bb"] / d["agents"]["Hero"]["adjusted_deals"] for (g, _), d in got.items() if g == i]
    if len(v) > 1: m = sum(v) / len(v); e = math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1) / len(v)); print(f"LBR{' deep' if c['lineup'][1]['params']['deep'] else ''}: wins {m:+.1f} +- {e:.1f} bb/100 (one SE, {len(v)} blocks): {'A HOLE' if m > 2 * e else 'no clear win'}")
print("COMPLETE" if len(got) == plan else f"NOT COMPLETE: {len(got)} of {plan}", ", problems", sum(len(d["problems"]) for d in got.values()))
