"""matches.py make | score FILES...: the matches between the stored strategies, and their verdict by rule.txt."""
import json, math, os, sys
TINY = bool(os.environ.get("TINY"))  # only to rehearse
PATHS = {"today": None, "200 groups": "experiments/mac4/out/blueprint_200.npz", "80 groups": "experiments/mac4/out/blueprint_80.npz"}
PAIRS = [("200 groups", "today"), ("80 groups", "today"), ("200 groups", "80 groups")]
def player(name, seat): return {"type": "Experimental", "id": f"{name} {seat}", "params": {"strategy": "blueprint", "strategy_params": {"path": PATHS[name]} if PATHS[name] else {}}}
BASE = {"players": 6, "starting_stack_bb": 100, "rake": {"percentage": 0, "cap": None}, "duplicate": True, "luck_adjust": "choices"}
if sys.argv[1] == "make":
    cs = [{**BASE, "seed": 6400, "hands": 4 if TINY else 20000, "chunk_size": 2 if TINY else 500, "lineup": [player(n, k) for n in pair for k in range(3)]} for pair in PAIRS]
    cs += [{**BASE, "seed": 6500, "hands": 4 if TINY else 4000, "chunk_size": 2 if TINY else 200, "lineup": [{**player(n, 0), "id": "Hero"}, *({"type": t} for t in ("TAG", "LAG", "Nit", "CallingStation", "Maniac"))]} for n in PATHS]
    json.dump({"name": "stored-strategies", "configs": cs}, open(sys.argv[2], "w"), indent=1); sys.exit()
got = {}
for f in sys.argv[2:]:
    for l in open(f, encoding="utf-8"):
        if l.startswith('{"experiment"'): d = json.loads(l); got.setdefault((d["config"], d["chunk"]), d)
need = [2] * 6 if TINY else [40] * 3 + [20] * 3; have = [sum(1 for g, _ in got if g == i) for i in range(6)]
value = lambda a: 100 * a["adjusted_deal_sum_bb"] / a["adjusted_deals"]
def stat(x): m = sum(x) / len(x); return m, math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1) / len(x))
won = {}
for i, (a, b) in enumerate(PAIRS):
    v = [sum(value(d["agents"][f"{a} {k}"]) for k in range(3)) / 3 for (g, _), d in sorted(got.items()) if g == i]
    if len(v) > 1: won[a, b] = m, e = stat(v); print(f"{a} against {b}, three seats each: {m:+.2f} +- {e:.2f} bb/100 ({m / e:+.1f} SE, {len(v)} blocks)")
hero = {n: {c: value(d["agents"]["Hero"]) for (g, c), d in got.items() if g == 3 + i} for i, n in enumerate(PATHS)}; diff = {}
for n in PATHS:
    if len(hero[n]) > 1: print(f"{n} against the five built-in opponents: {stat(list(hero[n].values()))[0]:+.1f} bb/100")
for n in list(PATHS)[1:]:
    c = sorted(hero[n].keys() & hero["today"].keys())
    if len(c) > 1: diff[n] = m, e = stat([hero[n][x] - hero["today"][x] for x in c]); print(f"   {n} minus today: {m:+.1f} +- {e:.1f}")
if have != need: print(f"NOT COMPLETE: blocks {have} of {need}. No verdict."); sys.exit(1)
best = max(("200 groups", "80 groups"), key=lambda n: won[n, "today"][0]); (m, e), (m2, e2) = won[best, "today"], diff[best]
print(f"candidate: {best}; ahead of today's by more than 2 SE: {m > 2 * e}; not behind against the built-in ones: {m2 >= -2 * e2}"); print("verdict:", f"{best} PASSES, on to the test with the whole bot" if m > 2 * e and m2 >= -2 * e2 else "today's stays")
print("problems", sum(len(d["problems"]) for d in got.values()))
