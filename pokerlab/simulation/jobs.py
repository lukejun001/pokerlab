"""Offline work for a second computer, listed in a file.

That computer is given one fixed command, ``python -m pokerlab job``, which does what
``experiments/second-pc.json`` says:

    {"steps": [["part", "1/1", "--experiment", "experiments/x.json"], ...], "show": ["results/y.json"]}

Every step is a PokerLab command from ``OFFLINE``: nothing here uses the network, and files are
only written under ``results/``. The output is the printed text; ``show`` prints JSON results too.
"""

from __future__ import annotations

import json
from pathlib import Path

OFFLINE = ("part", "attack", "realization")


def check(data: dict) -> list[list[str]]:
    """The steps, if all of them are allowed."""
    for name, *args in data["steps"]:
        if name not in OFFLINE:
            raise ValueError(f"{name!r} is not offline work; allowed: {', '.join(OFFLINE)}")
        if any(a.startswith("--o") and a != "--out" for a in args):
            raise ValueError("write the output as two words: --out results/...")
        paths = [args[i + 1] for i, a in enumerate(args[:-1]) if a == "--out"]
        if name == "realization" and not paths:
            raise ValueError("realization needs --out results/...")
        for path in [*paths, *data.get("show", [])]:
            if Path(path).is_absolute() or Path(path).parts[0] != "results" or ".." in Path(path).parts:
                raise ValueError(f"{path}: results go under results/")
    return data["steps"]


def run_file(path: str | Path) -> int:
    from pokerlab import cli
    from pokerlab.solver import realization

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    for name, *args in check(data):
        code = realization.main(args) if name == "realization" else cli.main([name, *args])
        if code:
            return code
    for shown in data.get("show", []):
        print(json.dumps({"file": shown, "data": json.loads(Path(shown).read_text(encoding="utf-8"))}), flush=True)
    return 0
