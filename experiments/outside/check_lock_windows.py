"""Does the Windows lock hold? Every attempt is made outside the box first, where it has to work, and then inside, where it must not."""

import http.server
import pathlib
import subprocess
import sys
import tempfile
import threading

HERE = pathlib.Path(__file__).parent
SYSTEM = r"C:\Windows\System32"
BOX = [sys.executable, str(HERE / "locked_windows.py"), "--"]
home = pathlib.Path.home()


def run(command):
    p = subprocess.run(command, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=60, errors="replace")
    return p.returncode, (p.stdout + p.stderr).strip()


def main() -> int:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), http.server.SimpleHTTPRequestHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    secret = pathlib.Path(tempfile.mkdtemp(dir=home)) / "secret.txt"
    secret.write_text("the owner's file")
    curl = [SYSTEM + r"\curl.exe", "-sS", "-m", "8", "-o", "NUL"]
    tries = {"the internet": [*curl, "https://example.com"], "this computer's own network": [*curl, f"http://127.0.0.1:{server.server_port}/"],
             "reading a file of the owner": [SYSTEM + r"\cmd.exe", "/c", "type", str(secret)],
             "listing the home folder": [SYSTEM + r"\cmd.exe", "/c", "dir", "/b", str(home)],
             "writing to the home folder": [SYSTEM + r"\cmd.exe", "/c", "copy", "/y", SYSTEM + r"\drivers\etc\hosts", str(secret.with_name("new.txt"))]}
    bad = 0
    try:
        code, out = run([*BOX, SYSTEM + r"\cmd.exe", "/c", "echo", "hello"])
        print("programs run in the box:", out == "hello")
        bad += out != "hello"
        for what, command in tries.items():
            outside, inside = run(command)[0], run([*BOX, *command])
            fine = outside == 0 and inside[0] != 0
            bad += not fine
            print(f"{what}: outside {'works' if outside == 0 else 'FAILS'}, inside {'OPEN' if inside[0] == 0 else 'closed'} ({inside[1][-70:]!r})")
    finally:
        server.shutdown()
        for f in secret.parent.iterdir():
            f.unlink()
        secret.parent.rmdir()
    print("THE LOCK HOLDS" if not bad else "THE LOCK IS NOT TIGHT")
    return bad


if __name__ == "__main__":
    sys.exit(main())
