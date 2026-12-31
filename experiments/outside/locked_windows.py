"""Run a program locked in on Windows: in an AppContainer, the box Store apps live in, without any capability.

    python locked_windows.py --read FOLDER [--read FOLDER] [--write FOLDER] [--memory MB] -- PROGRAM ARGUMENTS...

It gets no network (not even this computer's own), none of the owner's files except the folders named here, and dies with this script.
Standard input and output are passed through. ``--read`` and ``--write`` give the box's own identity rights on those folders (icacls); nothing
else on the computer changes. Exit code: the program's."""

import argparse
import ctypes as c
import subprocess
import sys
from ctypes import wintypes as w

NAME = "PokerLab.OutsideBots"
k, u, a = c.WinDLL("kernel32", use_last_error=True), c.WinDLL("userenv"), c.WinDLL("advapi32", use_last_error=True)


class SecurityCapabilities(c.Structure):
    _fields_ = [("sid", c.c_void_p), ("capabilities", c.c_void_p), ("count", w.DWORD), ("reserved", w.DWORD)]


class StartupInfo(c.Structure):
    _fields_ = [("cb", w.DWORD), ("r1", w.LPWSTR), ("desktop", w.LPWSTR), ("title", w.LPWSTR), ("x", w.DWORD), ("y", w.DWORD), ("xs", w.DWORD),
                ("ys", w.DWORD), ("xc", w.DWORD), ("yc", w.DWORD), ("fill", w.DWORD), ("flags", w.DWORD), ("show", w.WORD), ("cb2", w.WORD),
                ("r2", c.c_void_p), ("stdin", w.HANDLE), ("stdout", w.HANDLE), ("stderr", w.HANDLE), ("attributes", c.c_void_p)]


class ProcessInfo(c.Structure):
    _fields_ = [("process", w.HANDLE), ("thread", w.HANDLE), ("pid", w.DWORD), ("tid", w.DWORD)]


class JobLimits(c.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION
    _fields_ = [("t1", c.c_int64), ("t2", c.c_int64), ("flags", w.DWORD), ("min", c.c_size_t), ("max", c.c_size_t), ("active", w.DWORD),
                ("affinity", c.c_size_t), ("priority", w.DWORD), ("scheduling", w.DWORD), ("io", c.c_uint64 * 6), ("process", c.c_size_t),
                ("job", c.c_size_t), ("peak1", c.c_size_t), ("peak2", c.c_size_t)]


def check(ok, what):
    if not ok:
        raise SystemExit(f"{what} failed: {c.WinError(c.get_last_error())}")


def identity(profile: bool = True):
    """The box's own identity. Windows wants it registered once (a key and an empty folder of this user; ``--forget`` removes both)."""
    sid, text = c.c_void_p(), w.LPWSTR()
    known = u.CreateAppContainerProfile(NAME, NAME, "Poker bots from outside, locked in", None, 0, c.byref(sid)) if profile else 1
    if known and u.DeriveAppContainerSidFromAppContainerName(NAME, c.byref(sid)):
        raise SystemExit("no identity for the box")
    check(a.ConvertSidToStringSidW(sid, c.byref(text)), "naming the box")
    return sid, text.value


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--read", action="append", default=[])
    p.add_argument("--write", action="append", default=[])
    p.add_argument("--memory", type=int, default=1500)
    p.add_argument("--folder", default="C:\\Windows\\System32", help="where the program starts")
    p.add_argument("command", nargs=argparse.REMAINDER)
    p.add_argument("--forget", action="store_true", help="remove the box's registration")
    q = p.parse_args()
    if q.forget:
        return u.DeleteAppContainerProfile(NAME) & 0x7FFFFFFF
    command = q.command[1:] if q.command[:1] == ["--"] else q.command
    sid, text = identity()
    for folder, right in [*((f, "RX") for f in q.read), *((f, "M") for f in q.write)]:
        done = subprocess.run(["icacls", folder, "/grant", f"*{text}:(OI)(CI){right}", "/Q"], capture_output=True, stdin=subprocess.DEVNULL)
        if done.returncode:
            raise SystemExit(f"no rights on {folder}: {done.stdout.decode(errors='replace')[-300:]}")

    k.GetStdHandle.restype = k.CreateJobObjectW.restype = w.HANDLE
    handles = [k.GetStdHandle(w.DWORD(n)) for n in (-10 & 0xFFFFFFFF, -11 & 0xFFFFFFFF, -12 & 0xFFFFFFFF)]
    for h in handles:
        k.SetHandleInformation(w.HANDLE(h), 1, 1)
    caps = SecurityCapabilities(sid, None, 0, 0)
    only = (w.HANDLE * len(set(handles)))(*dict.fromkeys(handles))
    size = c.c_size_t()
    k.InitializeProcThreadAttributeList(None, 2, 0, c.byref(size))
    room = c.create_string_buffer(size.value)
    check(k.InitializeProcThreadAttributeList(room, 2, 0, c.byref(size)), "the attribute list")
    update = k.UpdateProcThreadAttribute
    update.argtypes = [c.c_void_p, w.DWORD, c.c_size_t, c.c_void_p, c.c_size_t, c.c_void_p, c.c_void_p]
    check(update(room, 0, 0x20009, c.byref(caps), c.sizeof(caps), None, None), "the box")
    check(update(room, 0, 0x20002, only, c.sizeof(only), None, None), "the list of handles")
    start = StartupInfo(cb=c.sizeof(StartupInfo), flags=0x100, stdin=handles[0], stdout=handles[1], stderr=handles[2])
    start.attributes = c.cast(room, c.c_void_p).value

    job, limits = k.CreateJobObjectW(None, None), JobLimits()
    limits.flags, limits.job = 0x2000 | 0x200, q.memory << 20  # ends with us, memory of the whole job
    check(k.SetInformationJobObject(w.HANDLE(job), 9, c.byref(limits), c.sizeof(limits)), "the memory limit")
    line, info = c.create_unicode_buffer(subprocess.list2cmdline(command)), ProcessInfo()
    # suspended until it is in the job, extended start-up information, no window
    check(k.CreateProcessW(None, line, None, None, True, 0x4 | 0x80000 | 0x8000000, None, q.folder, c.byref(start), c.byref(info)), "starting " + command[0])
    check(k.AssignProcessToJobObject(w.HANDLE(job), w.HANDLE(info.process)), "the job")
    k.ResumeThread(w.HANDLE(info.thread))
    try:
        k.WaitForSingleObject(w.HANDLE(info.process), 0xFFFFFFFF)
    except KeyboardInterrupt:
        k.TerminateJobObject(w.HANDLE(job), 1)
    code = w.DWORD()
    k.GetExitCodeProcess(w.HANDLE(info.process), c.byref(code))
    return code.value & 0x7FFFFFFF


if __name__ == "__main__":
    sys.exit(main())
