"""report.py [FOLDER]: one line for every finished solve, short enough for a log, and a checksum over all of them. With the lines alone the test can be judged elsewhere."""
import hashlib, json, pathlib, sys
OUT = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else pathlib.Path(__file__).resolve().parent / "out"; lines = []
SHORT = {"today": "today", "thorough, gate on the turn": "gate", "thorough, but today's flop": "flop", "thorough": "long"}
for f in sorted(OUT.glob("*.json")):
    if not f.with_suffix(".done").exists(): continue
    r = json.loads(f.read_text())[0]; row = {"id": f.stem, "world": r["world"], **{k: r[k] for k in ("hand", "pot", "spr") if k in r}}
    row["ways"] = {SHORT[w]: [*(round(s, 4) for s in x["seats"]), round(x["all"])] for w, x in r["ways"].items()}  # percent of the pot for each seat, seconds
    lines.append("RESULT " + json.dumps(row, separators=(",", ":")))
print("\n".join(lines)); print("CHECK", len(lines), hashlib.sha256("\n".join(lines).encode()).hexdigest()[:16])
for f in sorted(OUT.glob("*.failed")): print("FAILED", f.stem, (f.with_suffix(".txt").read_text().strip().splitlines() or ["-"])[-1][:300])
