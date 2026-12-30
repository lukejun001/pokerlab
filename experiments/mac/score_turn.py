"""score_turn.py choose|confirm FILES: the turn comparison by its rule (turnplay_rule.txt). ``choose`` writes the candidate's number to out/candidate.txt."""
import json, os, sys, numpy as np
stage, files = sys.argv[1], sys.argv[2:]; here = os.path.dirname(os.path.abspath(__file__)); out = os.path.join(here, "out", "candidate.txt")
want = 24; rows = sorted((r for f in files for r in json.load(open(f))), key=lambda r: r["spot"]); ways = list(rows[0]["ways"]); now = ways[0]
apart = [r for r in rows if r["gap"] > 0.5]; rows = [r for r in rows if r["gap"] <= 0.5]
cost = {w: np.array([r["ways"][w][0] for r in rows]) for w in ways}; secs = {w: np.mean([r["ways"][w][1] for r in rows]) for w in ways}
se = lambda x: x.std(ddof=1) / len(x) ** .5
print(f"{len(rows)} spots, percent of the pot a perfect opponent wins from our turn play")
for w in ways:
    d = cost[now] - cost[w]; print(f"  {w:28s} {cost[w].mean():5.2f} +- {se(cost[w]):.2f}   {secs[w]:6.1f}s ({secs[w] / secs[now]:.1f}x)" + (f"   better than now by {d.mean():+.2f} +- {se(d):.2f}" if w != now else ""))
for r in apart: print(f"  apart, spot {r['spot']}: the long solve is still {r['gap']:.2f} off;", ", ".join(f"{w} {r['ways'][w][0]:.2f}" for w in ways))
if len(rows) + len(apart) < want: print(f"NOT COMPLETE: {len(rows) + len(apart)} of {want} spots, no verdict"); sys.exit(1)
if stage == "choose":
    best = min((w for w in ways if secs[w] <= 3 * secs[now]), key=lambda w: cost[w].mean()); print("candidate:", best)
    if os.path.exists(out): os.remove(out)
    if best != now: open(out, "w").write(str(ways.index(best)))
else:
    d = cost[now] - cost[ways[1]]; print("verdict:", f"{ways[1]} replaces today's way" if d.mean() > 2 * se(d) else "today's way stays")
