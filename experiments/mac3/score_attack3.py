"""score_attack3.py EXPERIMENT.json FILES...: the third attack by its rule (attack3_rule.txt). No verdict before every block is in."""
import json, math, sys
C = json.load(open(sys.argv[1], encoding="utf-8"))["configs"]; got, marks = {}, set()
for f in sys.argv[2:]:
    for l in open(f, encoding="utf-8"):
        if l.startswith('{"experiment"'): d = json.loads(l); marks.add(d["mark"]); got.setdefault((d["config"], d["chunk"]), d)
assert len(marks) == 1, marks
ARMS = ["gto", "2%", "5%", "10%"]; blocks = lambda c: math.ceil(c["hands"] / c["chunk_size"]); plan = sum(map(blocks, C))
if len(got) < plan: print(f"NOT COMPLETE: {len(got)} of {plan} blocks. No verdict before all are in."); sys.exit(1)
def val(i, k): a = got[i, k]["agents"]["Hero"]; return 100 * a["adjusted_deal_sum_bb"] / a["adjusted_deals"]
rows = []
for i in range(0, len(C), 4):
    v = C[i]["lineup"][1]; kind = {"Unknown": "hidden", "Experimental": "gto"}.get(v["type"]) or ("insider" if v["params"]["trap"]["type"] == "LBR" else "switcher")
    ks = sorted(k for g, k in got if g == i); rows.append((kind, [[val(i + a, k) for k in ks] for a in range(4)]))
mean = lambda x: sum(x) / len(x)
def compare(a, b, kinds):
    """b minus a over these opponents, and its error."""
    r = [x for x in rows if x[0] in kinds]; d = [[y - x for x, y in zip(v[a], v[b])] for _, v in r]; m = [mean(x) for x in d]
    if kinds == {"hidden"}: e = math.sqrt(sum((x - mean(m)) ** 2 for x in m) / (len(m) - 1) / len(m))
    else: every = [x for x in rows if x[0] != "hidden"]; dd = [[y - x for x, y in zip(v[a], v[b])] for _, v in every]; w = sum(sum((y - mean(x)) ** 2 for y in x) for x in dd) / sum(len(x) - 1 for x in dd); e = math.sqrt(sum(w / len(x) for x in d)) / len(d)
    return mean(m), e
for title, kinds in (("50 hidden players", {"hidden"}), ("five baiters", {"switcher", "insider"}), ("insiders", {"insider"}), ("pure GTO", {"gto"})):
    r = [x for x in rows if x[0] in kinds]; print(title + ": " + ", ".join(f"{n} {mean([mean(v[a]) for _, v in r]):+.1f}" for a, n in enumerate(ARMS)))
    for a in (1, 2, 3): m, e = compare(0, a, kinds); print(f"   {ARMS[a]:>4} minus gto {m:+6.1f} +- {e:.1f} ({m / e:+.1f} SE)")
    for a in (2, 3): m, e = compare(1, a, kinds); print(f"   {ARMS[a]:>4} minus 2%  {m:+6.1f} +- {e:.1f} ({m / e:+.1f} SE)")
sound = {}
for a in (1, 2, 3): (m, e), (b, f) = compare(0, a, {"hidden"}), compare(0, a, {"switcher", "insider"}); sound[a] = m > 2 * e and b >= -2 * f; print(f"limit {ARMS[a]}: {'SOUND' if sound[a] else 'NOT SOUND'}")
for a in (2, 3): m, e = compare(1, a, {"hidden"}); print(f"limit {ARMS[a]}: {'BETTER than 2%' if sound[a] and m > 2 * e else 'not better than 2%'}")
print(f"{len(got)} blocks, problems {sum(len(d['problems']) for d in got.values())}, {sum(d['seconds'] for d in got.values()) / 3600:.1f} core hours")
