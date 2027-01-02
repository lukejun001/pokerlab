"""run.py SHARE: one share (a, b, c or d) of the start-to-finish test, four solves at a time, in the background. Finished ones are kept, so it can be started again.
run.py wait: waits up to eight minutes, shows what is new, and says ALL DONE, STILL RUNNING or STOPPED.
run.py trial: the trial hand, which must give the same figures as on the first computer."""
import json, os, pathlib, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent.parent; OUT = HERE / "out"; OUT.mkdir(exist_ok=True)
SHARES = {s: [("large", k) for k in (2 * i + 1, 2 * i + 2)] + ([("hand", 3022), ("hand", 3023)] if s == "a" else []) + [("small", k) for k in range(8 * i + 1, 8 * i + 9)] for i, s in enumerate("abcd")}
WORLD = {"small": ("2", "3"), "large": ("6", "4"), "hand": ("2", "3"), "trial": ("2", "3")}
WANT = {"today": 5.82, "thorough, gate on the turn": 1.94}
ENV = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1", **{k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}

def solve(job):
    kind, k = job; o = OUT / f"{kind}-{k}"
    if o.with_suffix(".done").exists(): return
    script, ways = ("whole_hand.py", "0,3,1,2") if kind == "hand" else ("whole_six.py", "0,2")
    with open(o.with_suffix(".txt"), "w") as f: code = subprocess.run([sys.executable, str(HERE / "final_gto" / script), str(k), str(o.with_suffix(".json")), *WORLD[kind]], env={**ENV, "WAYS": ways}, cwd=HERE / "final_gto", stdout=f, stderr=subprocess.STDOUT).returncode
    if code == 0: o.with_suffix(".done").touch()
    else: o.with_suffix(".failed").write_text(str(code))

what = sys.argv[1]
if what == "trial":
    t = time.time(); solve(("trial", 900)); print((OUT / "trial-900.txt").read_text(), f"{time.time() - t:.0f}s")
    got = {w: x["cost"] for w, x in json.loads((OUT / "trial-900.json").read_text())[0]["ways"].items()}; same = all(abs(got[w] - v) < 0.02 for w, v in WANT.items())
    print("TRIAL MATCHES" if same else "TRIAL DIFFERS", {w: round(v, 4) for w, v in got.items()}, "wanted", WANT); sys.exit(not same)
elif what == "wait":
    share = (OUT / "share").read_text().strip(); jobs = [OUT / f"{a}-{b}" for a, b in SHARES[share]]; count = lambda: sum(j.with_suffix(".done").exists() or j.with_suffix(".failed").exists() for j in jobs); was, end = count(), time.time() + 480
    def alive():
        try: os.kill(int((OUT / "pid").read_text()), 0); return "run.py" in pathlib.Path(f"/proc/{(OUT / 'pid').read_text()}/cmdline").read_text()
        except (OSError, ValueError): return False
    while time.time() < end and count() < len(jobs) and alive(): time.sleep(5)
    for j in jobs: print(j.name, "done" if j.with_suffix(".done").exists() else "FAILED" if j.with_suffix(".failed").exists() else "running" if j.with_suffix(".txt").exists() else "waiting")
    print(f"{count()} of {len(jobs)} (was {was}):", "ALL DONE" if count() == len(jobs) else "STILL RUNNING" if alive() else "STOPPED")
elif what in SHARES:
    (OUT / "share").write_text(what)
    for f in OUT.glob("*.failed"): f.unlink()
    p = subprocess.Popen([sys.executable, str(HERE / "run.py"), "go", what], start_new_session=True, stdin=subprocess.DEVNULL, stdout=open(OUT / "go.log", "w"), stderr=subprocess.STDOUT); (OUT / "pid").write_text(str(p.pid)); print("started", what, len(SHARES[what]), "solves")
elif what == "go":
    with ThreadPoolExecutor(4) as pool: list(pool.map(solve, SHARES[sys.argv[2]]))
