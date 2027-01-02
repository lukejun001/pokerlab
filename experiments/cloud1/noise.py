"""noise.py: why does the trial hand differ between two computers? The same hand several times on one computer: unchanged, and with every weight in both ranges moved by about one part in a billion, which
means nothing for poker. If that moves the figures as much as the other computer does, the difference is rounding. In two sets of packages: /tmp/old (the versions of the first computer) and /tmp/venv (the newest)."""
import json, os, pathlib, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent; OUT = HERE / "noise"; OUT.mkdir(exist_ok=True)
if sys.argv[1] == "one":
    import numpy as np
    sys.path.insert(0, str(HERE / "final_gto")); import six_spots
    seed, out, kept = int(sys.argv[2]), sys.argv[3], six_spots.ranges
    if seed:
        g = np.random.default_rng(seed); six_spots.ranges = lambda d: [r * (1 + 1e-9 * g.standard_normal(r.shape)) for r in kept(d)]
    sys.argv = ["whole_six.py", "900", out, "2", "3"]; exec(compile((HERE / "final_gto/whole_six.py").read_text(), "whole_six.py", "exec"), {"__name__": "__main__"})
else:
    env = {**os.environ, "PYTHONPATH": str(HERE.parent.parent), "WAYS": "0,2", **{k: "1" for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}}
    jobs = [("old", 0, 1), ("old", 0, 2), ("new", 0, 1), ("old", 1, 1), ("old", 2, 1), ("old", 3, 1), ("old", 4, 1), ("new", 1, 1)]
    def run(job):
        which, seed, k = job; o = OUT / f"{which}-{seed}-{k}"
        p = subprocess.run([{"old": "/tmp/old", "new": "/tmp/venv"}[which] + "/bin/python", str(HERE / "noise.py"), "one", str(seed), f"{o}.json"], env=env, cwd=HERE / "final_gto", capture_output=True, text=True)
        if p.returncode: return f"NOISE {which} seed {seed}: FAILED {p.stderr.strip().splitlines()[-1:]}"
        w = json.loads(pathlib.Path(f"{o}.json").read_text())[0]["ways"]; a, b = w["today"], w["thorough, gate on the turn"]
        return f"NOISE {which} {'moved ' + str(seed) if seed else 'same ' + str(k)}: today {a['cost']:.3f} {[round(x, 2) for x in a['seats']]} gate {b['cost']:.3f} {[round(x, 2) for x in b['seats']]}"
    with ThreadPoolExecutor(4) as pool:
        for line in pool.map(run, jobs): print(line, flush=True)
    print("NOISE DONE")
