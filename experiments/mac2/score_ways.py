"""score_ways.py choose|confirm|show TIMES GAP CANDIDATE.txt FILES: a comparison of ways by its rule. ``choose``: the lowest cost among the ways that take at most TIMES as long as the first;
its number goes to CANDIDATE.txt. ``confirm``: better than the first by more than two standard errors? Spots whose long solve is still more than GAP off are listed apart."""
import json, os, sys, numpy as np
stage, times, most, out, files = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5:]; want = int(os.environ.get("SPOTS", 24))
rows = sorted((r for f in files for r in json.load(open(f))), key=lambda r: r["spot"]); ways = list(rows[0]["ways"]); now = ways[0]; apart, rows = [r for r in rows if r["gap"] > most], [r for r in rows if r["gap"] <= most]
cost, secs, se = {w: np.array([r["ways"][w][0] for r in rows]) for w in ways}, {w: np.mean([r["ways"][w][1] for r in rows]) for w in ways}, lambda x: x.std(ddof=1) / len(x) ** .5
print(f"{len(rows)} spots, percent of the pot")
for w in ways: d = cost[now] - cost[w]; print(f"  {w:32s} {cost[w].mean():5.2f} +- {se(cost[w]):.2f}   {secs[w]:6.1f}s ({secs[w] / secs[now]:.1f}x)" + (f"   better than the first by {d.mean():+.2f} +- {se(d):.2f}" if w != now else ""))
for r in apart: print(f"  apart, spot {r['spot']}: the long solve is still {r['gap']:.2f} off;", ", ".join(f"{w} {r['ways'][w][0]:.2f}" for w in ways))
if len(rows) + len(apart) < want: print(f"NOT COMPLETE: {len(rows) + len(apart)} of {want} spots, no verdict"); sys.exit(1)
if stage == "choose":
    best = min((w for w in ways if secs[w] <= times * secs[now]), key=lambda w: cost[w].mean()); print("candidate:", best)
    if os.path.exists(out): os.remove(out)
    if best != now: open(out, "w").write(str(ways.index(best)))
elif stage == "confirm": d = cost[now] - cost[ways[1]]; print("verdict:", f"{ways[1]} replaces today's way" if d.mean() > 2 * se(d) else "today's way stays")
elif "new turn, gate" in ways:
    for text, a, b in (("the new turn solve wins back, with the gate", "old turn, gate", "new turn, gate"), ("the gate wins back, with the new turn solve", "new turn, fixed", "new turn, gate")): d = cost[a] - cost[b]; print(f"{text}: {d.mean():+.2f} +- {se(d):.2f}")
