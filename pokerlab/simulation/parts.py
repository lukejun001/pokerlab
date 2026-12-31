"""One experiment in parts, so that several computers can share it.

An experiment is a JSON file of simulation configs (the same fields as a YAML preset):

    {"name": "reading", "configs": [{"hands": 2000, "chunk_size": 100, "lineup": [...]}, ...]}

``python -m pokerlab part 2/4 --experiment FILE`` plays the second quarter of all its
chunks and prints one JSON line for each: no other files, no network, and the same cards
on any computer, because a chunk is seeded only by its config and its place in it. (Another
kind of processor rounds differently, so a mixed decision can fall the other way there.) Every
line carries the experiment's fingerprint, so results of different versions cannot be
mixed up. ``--sum FILES`` adds up the saved lines of all parts.
"""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from pokerlab.analysis.statistics import AgentStats
from pokerlab.simulation.batch import _job, chunk_plan, worker_pool
from pokerlab.simulation.configurations import SimulationConfig

SUMS = ("hands", "net", "net_sq_bb", "duplicate_deals", "duplicate_sum_bb", "duplicate_sq_bb", "adjusted_hands",
        "adjusted_sum_bb", "adjusted_sq_bb", "adjusted_deals", "adjusted_deal_sum_bb", "adjusted_deal_sq_bb")


def load(path: str | Path) -> tuple[str, str, list[SimulationConfig]]:
    """``(name, fingerprint, configs)`` of an experiment file."""
    text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    mark = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:12]
    return data["name"], mark, [SimulationConfig(**c) for c in data["configs"]]


def _play(task) -> dict:
    index, config, chunk = task
    result = _job((config, *chunk, None))
    return {"config": index, "chunk": chunk[0], "seconds": round(result.elapsed, 1), "big_blind": config.big_blind,
            "agents": {k: {f: getattr(a, f) for f in SUMS} for k, a in result.stats.agents.items()},
            "problems": result.stats.table.error_samples,
            "diagnostics": {k: v for k, v in result.diagnostics.items() if v}}


def play_part(path: str | Path, part: int, parts: int, workers: int = 1) -> Iterable[dict]:
    """The results of every chunk in this part, as they finish."""
    if not 1 <= part <= parts:
        raise ValueError(f"part {part} of {parts} does not exist")
    name, mark, configs = load(path)
    # The configs take turns, so that a run cut short has played about as much of each.
    tasks = sorted(((i, c, chunk) for i, c in enumerate(configs) for chunk in chunk_plan(c.hands, c.chunk_size)),
                   key=lambda t: (t[2][0], t[0]))
    tasks = tasks[part - 1::parts]
    if workers == 1:
        results = map(_play, tasks)
        yield from ({"experiment": name, "mark": mark, **r} for r in results)
        return
    with worker_pool(min(workers, max(1, len(tasks)))) as pool:
        for r in pool.imap_unordered(_play, tasks):
            yield {"experiment": name, "mark": mark, **r}


def add_up(lines: Iterable[str]) -> list[dict]:
    """Totals per config and agent from the printed lines (others are skipped); a chunk played twice counts once."""
    marks, seen = set(), set()
    totals: dict[tuple[int, str], AgentStats] = {}
    chunks, blinds = defaultdict(int), {}
    for line in lines:
        if not line.startswith('{"experiment"'):
            continue
        r = json.loads(line)
        marks.add(r["mark"])
        if len(marks) > 1:
            raise ValueError("these results come from different experiments")
        if (r["config"], r["chunk"]) in seen:
            continue
        seen.add((r["config"], r["chunk"]))
        chunks[r["config"]] += 1
        blinds[r["config"]] = r["big_blind"]
        for name, sums in r["agents"].items():
            mine = totals.setdefault((r["config"], name), AgentStats(name, name))
            for f, v in sums.items():
                setattr(mine, f, getattr(mine, f) + v)
    out = []
    for (i, name), a in sorted(totals.items()):
        s = a.summary(blinds[i])
        fair = s["adjusted_bb100"] is not None
        out.append({"config": i, "chunks": chunks[i], "agent": name, "hands": a.hands,
                    "bb100": s["adjusted_bb100"] if fair else s["net_bb100"],
                    "ci95": 1.96 * ((s["adjusted_bb100_std_error"] if fair else s["bb100_std_error"]) or 0.0)})
    return out
