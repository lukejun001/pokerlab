"""Serves a ``Table`` to browsers, on this computer or through a Cloudflare quick tunnel.

Only the standard library. The page holds no secrets: it reads the table's key
from the part of the address after ``#``, which browsers never send to a server,
and proves who it is with it in the body of every request. The host's address has
a second key, which alone allows seating and removing players.

Browsers wait for news with requests that stay open for up to ``HOLD`` seconds
(quick tunnels do not carry server-sent events).

The server listens on 127.0.0.1 only. ``share`` asks ``cloudflared`` for a public
address that leads to it, valid until the program ends.
"""

from __future__ import annotations

import contextlib
import json
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from pokerlab.table.game import Table, TableError

HOLD = 20.0
LIMIT = 4096  # bytes in a request
BROWSERS = 60  # requests handled at a time
PAGE = Path(__file__).with_name("page.html")
TUNNEL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")


def same(a: object, b: str) -> bool:
    return isinstance(a, str) and secrets.compare_digest(a.encode(), b.encode())


def whole(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def answer(table: Table, path: str, ask: dict) -> dict:
    """One request of a browser. ``ask`` comes from the network: check everything."""
    if not same(ask.get("key"), table.key):
        raise PermissionError
    host, token = same(ask.get("host"), table.host), ask.get("token")
    token = token if isinstance(token, str) else None
    if path == "/api/state":
        table.view(token)  # a sign of life, also for a browser that keeps waiting
        since = whole(ask.get("since"))
        table.wait(-1 if since is None else since, HOLD)
        return table.view(token, host)
    if path == "/api/join":
        if table.find(token) is None:
            _, token = table.join(str(ask.get("name", "")))
        return {"token": token}
    if path in ("/api/add", "/api/remove"):
        if not host:
            raise PermissionError
        if path == "/api/add":
            table.add_bot(str(ask.get("kind")))
        else:
            table.leave(whole(ask.get("seat")))
        return {}
    seat = table.find(token)
    if seat is None:
        raise TableError("You are not at the table.")
    if path == "/api/act":
        table.act(seat, whole(ask.get("number")), str(ask.get("kind")), whole(ask.get("amount")))
    elif path == "/api/sit":
        table.sit_out(seat, bool(ask.get("out")))
    elif path == "/api/leave":
        table.leave(seat)
    else:
        raise LookupError
    return {}


def handler(table: Table) -> type[BaseHTTPRequestHandler]:
    room = threading.BoundedSemaphore(BROWSERS)

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        timeout = 60  # seconds a silent connection is kept
        server_version, sys_version = "pokerlab", ""

        def log_message(self, *args) -> None:
            pass

        def send(self, code: int, body: bytes, kind: str, **headers: str) -> None:
            self.send_response(code)
            for k, v in {"Content-Type": kind, "Content-Length": str(len(body)), "Cache-Control": "no-store",
                         "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                         **{k.replace("_", "-"): v for k, v in headers.items()}}.items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def say(self, code: int, what: dict) -> None:
            self.send(code, json.dumps(what).encode(), "application/json")

        def drop(self, size: int) -> None:
            """Take a little of what we will not read off the line: closing on it would cut the answer off as well."""
            left = min(size, 16 * LIMIT)
            self.connection.settimeout(1)
            with contextlib.suppress(OSError):
                while left > 0 and (part := self.rfile.read1(left)):
                    left -= len(part)

        def do_GET(self) -> None:
            if self.path.split("?")[0] != "/":
                return self.say(404, {"error": "There is nothing here."})
            nonce = secrets.token_urlsafe(12)
            page = PAGE.read_text(encoding="utf-8").replace("NONCE", nonce)
            self.send(200, page.encode(), "text/html; charset=utf-8", Content_Security_Policy=(
                f"default-src 'none'; style-src 'nonce-{nonce}'; script-src 'nonce-{nonce}'; connect-src 'self'; "
                "img-src data:; base-uri 'none'; form-action 'none'; frame-ancestors 'none'"))

        def do_POST(self) -> None:
            try:
                size = int(self.headers.get("Content-Length", ""))
            except ValueError:
                size = -1
            if not 0 <= size <= LIMIT:
                self.close_connection = True
                self.say(413, {"error": "That request is too large."})
                return self.drop(size)
            body = self.rfile.read(size)
            if not room.acquire(blocking=False):
                return self.say(503, {"error": "Too many people are watching this table."})
            try:
                ask = json.loads(body)
                if not isinstance(ask, dict):
                    raise ValueError
                self.say(200, answer(table, self.path, ask))
            except PermissionError:
                self.say(403, {"error": "This link does not fit this table. Ask the host for a new one."})
            except TableError as exc:
                self.say(400, {"error": str(exc)})
            except LookupError:
                self.say(404, {"error": "There is nothing here."})
            except ValueError:
                self.say(400, {"error": "That request makes no sense."})
            finally:
                room.release()

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows it would let two tables share a port

    def handle_error(self, request, client_address) -> None:
        pass  # a browser that went away


def serve(table: Table, port: int) -> Server:
    """Start answering browsers in the background, on ``port`` or one of the next ten."""
    for p in range(port, port + 11) if port else (0,):
        try:
            server = Server(("127.0.0.1", p), handler(table))
            break
        except OSError as exc:
            error = exc
    else:
        raise error
    threading.Thread(target=server.serve_forever, daemon=True).start()
    table.invite = f"http://127.0.0.1:{server.server_port}/#{table.key}"
    return server


def known(name: str) -> bool:
    """Whether the internet can look up this new address yet. Asks Cloudflare's resolver directly: asking the usual
    way too early would make this computer and its network remember that the address does not exist."""
    request = urllib.request.Request(f"https://cloudflare-dns.com/dns-query?name={name}&type=A",
                                     headers={"Accept": "application/dns-json", "User-Agent": "python"})
    try:
        with urllib.request.urlopen(request, timeout=8) as r:
            return bool(json.loads(r.read()).get("Answer"))
    except (OSError, ValueError):
        return False


def open_tunnel(port: int, command: str = "cloudflared", patience: float = 30.0) -> tuple[subprocess.Popen, str]:
    """Open a public address for a port of this computer and wait until it works: the running tunnel, and the address."""
    program = shutil.which(command)
    if not program:
        raise RuntimeError("cloudflared is not installed: https://developers.cloudflare.com/cloudflare-one/"
                           "connections/connect-networks/downloads/")
    tunnel = subprocess.Popen([program, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, stdin=subprocess.DEVNULL,
                              text=True, encoding="utf-8", errors="replace")
    found: list[str] = []
    lines: list[str] = []

    def read() -> None:
        for line in tunnel.stderr:  # keep reading: a full pipe would stop the tunnel
            lines[:] = [*lines[-4:], line.strip()]
            if not found and (hit := TUNNEL.search(line)):
                found.append(hit.group())

    threading.Thread(target=read, daemon=True).start()
    end = time.monotonic() + patience
    while not found and tunnel.poll() is None and time.monotonic() < end:
        time.sleep(0.1)
    if not found:
        tunnel.terminate()
        raise RuntimeError("cloudflared gave no address: " + " | ".join(lines))
    end = time.monotonic() + patience  # it takes ten seconds or so until the address can be found
    while not (ready := known(found[0].split("//")[1])) and time.monotonic() < end:
        time.sleep(1)
    time.sleep(2 if ready else 0)
    return tunnel, found[0]


def share(table: Table, port: int, command: str = "cloudflared", patience: float = 30.0) -> subprocess.Popen:
    """Open a public address for the table. Returns the running tunnel."""
    tunnel, address = open_tunnel(port, command, patience)
    with table.changed:
        table.invite = f"{address}/#{table.key}"
        table._bump()
    return tunnel
