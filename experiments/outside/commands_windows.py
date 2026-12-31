"""commands_windows.py EXTERNAL: writes the two commands that start the bots locked in (external/g5/command.json, external/sharingan/command.json)."""
import json
import pathlib
import shutil
import sys

ext, here = pathlib.Path(sys.argv[1]).resolve(), pathlib.Path(__file__).resolve().parent
name = lambda p: str(p).replace("\\", "/")
shutil.copy(here / "locked_windows.py", ext)  # beside the bots, so that the commands do not depend on which branch is checked out
lock = [name(sys.executable), name(ext / "locked_windows.py")]
g5, sh = ext / "g5", ext / "sharingan"
(g5 / "command.json").write_text(json.dumps([*lock, "--read", name(g5 / "bin"), "--folder", name(g5 / "bin"), "--memory", "1200", "--",
                                             name(shutil.which("dotnet")), name(g5 / "bin/G5Bridge.dll")], indent=1), encoding="utf-8")
(sh / "command.json").write_text(json.dumps([*lock, "--read", name(sh / "bin"), "--read", name(sh / "weights"), "--folder", name(sh / "bin"), "--memory", "4000", "--",
                                             name(sh / "bin/lines.exe"), "--no-auth", "--blueprint", name(sh / "weights/B-local-2e10.plcp"), "--buckets", name(sh / "weights/tables/buckets-200"),
                                             "--sizing", "local", "--no-search", "--model-id", "sharingan-B"], indent=1), encoding="utf-8")
print("commands written")
