"""strategies.py make KIND OUT NEW OLD | score KIND FILES...: matches between stored strategies by strategies_rule.txt. KIND: whole, rake, or a depth (200, 45, 20, 10).
NEW and OLD are strategy files; OLD may be ``stored`` for the one that comes with the bot."""
import json, math, os, sys
TINY = bool(os.environ.get("TINY")); job, kind = sys.argv[1], sys.argv[2]; depth = int(kind) if kind.isdigit() else 100  # TINY: only to rehearse
BUILTIN = ("TAG", "LAG", "Nit", "CallingStation", "Maniac")
def stat(x): m = sum(x) / len(x); return m, math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1) / len(x))
if job == "make":
    out, paths = sys.argv[3], {"new": sys.argv[4], "old": f"pokerlab/solver/data/blueprint_{depth}.npz" if sys.argv[5] == "stored" else sys.argv[5]}
    assert all(os.path.exists(p) for p in paths.values()), paths
    player = lambda n, k, **more: {"type": "Experimental", "id": f"{n} {k}", "params": {"strategy": "blueprint", "strategy_params": {"path": paths[n], **more}}}
    base = {"players": 6, "starting_stack_bb": depth, "rake": {"percentage": 0.05, "cap": 150} if kind == "rake" else {"percentage": 0, "cap": None}, "duplicate": True, "luck_adjust": "choices", "small_blind": 25, "big_blind": 50}
    deals = lambda n, chunk: {"hands": 4, "chunk_size": 2} if TINY else {"hands": n, "chunk_size": chunk}
    if kind == "whole": cs = [{**base, **deals(1000, 10), "seed": 6600, "lineup": [{**player(n, 0, exploit=True, multiway=1), "id": "Hero"}, *({**player("old", k), "id": f"Seat{k}"} for k in range(1, 6))]} for n in ("new", "old")]
    else:
        cs = [{**base, **deals(20000 if kind == "rake" else 10000, 500), "seed": 6700 + depth, "lineup": [player(n, k) for n in ("new", "old") for k in range(3)]}]
        if kind == "rake": cs += [{**base, **deals(4000, 200), "seed": 6500, "lineup": [{**player(n, 0), "id": "Hero"}, *({"type": t} for t in BUILTIN)]} for n in ("new", "old")]
    json.dump({"name": f"stored-{kind}", "configs": cs}, open(out, "w"), indent=1); sys.exit()
got = {}
for f in sys.argv[3:]:
    for l in open(f, encoding="utf-8"):
        if l.startswith('{"experiment"'): d = json.loads(l); got.setdefault((d["config"], d["chunk"]), d)
need = {"whole": [100, 100], "rake": [40, 20, 20]}.get(kind, [20]); need = [2] * len(need) if TINY else need; have = [sum(1 for g, _ in got if g == i) for i in range(len(need))]
value = lambda a: 100 * a["adjusted_deal_sum_bb"] / a["adjusted_deals"]; hero = lambda g: {c: value(d["agents"]["Hero"]) for (h, c), d in got.items() if h == g}
def paired(a, b): x, y = hero(a), hero(b); return stat([x[c] - y[c] for c in sorted(x.keys() & y.keys())])
print("problems", sum(len(d["problems"]) for d in got.values()))
if have != need: print(f"NOT COMPLETE: blocks {have} of {need}. No verdict."); sys.exit(1)
if kind == "whole":
    m, e = paired(0, 1); print(f"the whole bot on the new strategy {stat(list(hero(0).values()))[0]:+.1f}, on the old one {stat(list(hero(1).values()))[0]:+.1f} bb/100; difference {m:+.1f} +- {e:.1f}"); print("verdict:", "PASSES, no harm" if m >= -2 * e else "DOES HARM, the old one stays")
else:
    m, e = stat([sum(value(d["agents"][f"new {k}"]) for k in range(3)) / 3 for (g, _), d in sorted(got.items()) if g == 0]); ok = m > 2 * e; print(f"new against old, three seats each: {m:+.2f} +- {e:.2f} bb/100")
    if kind == "rake": m, e = paired(1, 2); print(f"against the five built-in opponents: {m:+.1f} +- {e:.1f} more than the old one"); ok = ok and m >= -2 * e
    print("verdict:", "PASSES" if ok else "the old one stays")
