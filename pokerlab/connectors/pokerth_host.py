"""Run a private PokerTH table on this computer, with pokerlab bots at it.

The game is PokerTH's own, unchanged: its server (Ubuntu's ``pokerth-server`` package, in a small WSL system called
``pokerth``) and its web page (a pinned release in ``external/pokerth/web``, run with Node). This module only starts
and stops them; README, "Play at a PokerTH table", has the one-time setup.

Both listen on this computer only and end when this program does. The web page answers only browsers that opened the
link with the table's key (``pokerth_gate.cjs``).
"""

from __future__ import annotations

import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import quote

from pokerlab.connectors.pokerth import PORT, Bot, Client, PokerTHError, Room

GATE = Path(__file__).with_name("pokerth_gate.cjs")
WEB = Path("external/pokerth/web")
# The server goes to the background by itself, so the shell stays until its input ends, and then stops the server.
SERVE = f"""
D=$HOME/run; mkdir -p $HOME/.pokerth $D/log $D/cache
cat > $HOME/.pokerth/config.xml <<X
<?xml version="1.0" encoding='utf-8'?>
<PokerTH><Configuration>
<ServerPort value="{PORT}"/><ServerBruteForceProtection value="0"/>
<AppDataDir value="/usr/share/games/pokerth/"/><LogDir value="$D/log/"/><CacheDir value="$D/cache/"/>
</Configuration></PokerTH>
X
rm -f $D/pid
trap 'kill $(cat $D/pid)' EXIT
trap exit HUP INT TERM
/usr/games/pokerth_dedicated_server --log-level 0 --pid-file $D/pid
cat > /dev/null
"""


def listening(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


class Host:
    """Everything a table needs. ``close`` stops all of it."""

    def __init__(self, bots: dict[str, object], *, name: str = "PokerLab", seats: int = 6, stack_bb: int = 100,
                 think: int = 60, port: int = 8780, web: Path = WEB, distro: str = "pokerth",
                 out: Path | None = None) -> None:
        self.name, self.key, self.running = name, secrets.token_urlsafe(15), []
        node = shutil.which("node")
        if not node or not (web / "proxy.js").is_file():
            raise PokerTHError(f"PokerTH's web page is not set up in {web} (see README, \"Play at a PokerTH table\")")
        if listening(PORT):
            raise PokerTHError(f"port {PORT} is taken: a PokerTH table is already open")
        try:
            server = self._start(["wsl.exe", "-d", distro, "--exec", "sh", "-s"])
            server.stdin.write(SERVE.encode())
            server.stdin.flush()
            self._until(lambda: listening(PORT), server, "PokerTH's server")
            self.port = next(p for p in range(port, port + 20) if not listening(p))
            page = self._start([node, "-r", str(GATE), "proxy.js"], cwd=web, env={
                **os.environ, "PORT": str(self.port), "TABLE_KEY": self.key, "ADMIN_ENABLED": "0",
                "RATE_LIMIT_DISABLED": "1", "PROXY_MAX_WS_PER_IP": "0"})  # through a tunnel everybody has one address
            self._until(self._page_works, page, "PokerTH's web page")
            self.bots = [Bot(Client(n), make, out) for n, make in bots.items()]
            for b in self.bots:
                b.agent = b.make()
            self.room = Room(name, self.bots, seats, stack_bb, think)
        except BaseException:
            self.close()
            raise
        self.threads = [threading.Thread(target=t.run, daemon=True) for t in (*self.bots, self.room)]
        for t in self.threads:
            t.start()

    def _start(self, command: list[str], **options) -> subprocess.Popen:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   **options)
        self.running.append(process)
        return process

    def _until(self, ready, process: subprocess.Popen, what: str, patience: float = 40.0) -> None:
        end = time.monotonic() + patience
        while not ready():
            if process.poll() is not None or time.monotonic() > end:
                raise PokerTHError(f"{what} did not start (see README, \"Play at a PokerTH table\")")
            time.sleep(0.3)

    def _page_works(self) -> bool:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{self.port}/", timeout=2).close()
        except urllib.error.HTTPError as exc:
            return exc.code == 403  # the gate is up, and it is ours: nobody gets in without the key
        except OSError:
            return False
        return False

    def link(self, address: str | None = None) -> str:
        """What a player opens: it lets the browser in, and takes it to the table once a name is typed."""
        address = address or f"http://127.0.0.1:{self.port}"
        return f"{address}/?key={self.key}#join={quote(self.name)}&s=127.0.0.1:{PORT}&tls=0"

    @property
    def open(self) -> bool:
        return all(t.is_alive() for t in self.threads) and all(p.poll() is None for p in self.running)

    def close(self) -> None:
        if hasattr(self, "room"):
            self.room.close()
        for b in getattr(self, "bots", []):
            b.client.close()
        for process in reversed(self.running):
            try:
                process.stdin.close()  # both end when their input does
                process.wait(8)
            except (OSError, subprocess.TimeoutExpired):
                process.kill()
