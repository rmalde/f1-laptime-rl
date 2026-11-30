"""Child process that hosts untrusted policy code. Speaks JSON lines over stdin/stdout.

Protocol (one JSON object per line):
  parent -> {"init": {"track": ..., "car": ...}}       child -> {"ok": true} | {"error": "..."}
  parent -> {"obs": {...}}                              child -> {"a": [steer, throttle, brake]} | {"error": "..."}
The policy's own prints go to stderr, so they can't corrupt the protocol stream.
"""

import json
import linecache
import os
import sys
import traceback

try:
    import ctypes  # noqa: F401  # loaded before the I/O guard, which then blocks its use
except ImportError:
    pass


def _deny_io() -> None:
    """Make the prompt's "no file, network, or subprocess access" hold inside this process.

    A PEP 578 audit hook stops the standard library's file, socket and process APIs, plus
    ctypes and gc object walks, which could reach around it. Reads stay allowed under the
    Python installation, so policies can still import the standard library and numpy.
    Audit hooks are a guard, not a security boundary (a few C calls such as os.stat,
    os.mkfifo and os.mknod raise no event), so the rlimits and uid drop in sim.py stay
    the boundary.
    """
    roots = tuple({p.rstrip("/") + "/" for p in (sys.prefix, sys.base_prefix, sys.exec_prefix,
                                                   sys.base_exec_prefix) for p in (p, os.path.realpath(p))})
    # Builtins are bound here so a policy can't defeat the hook by monkeypatching them.
    type_, str_, int_, any_, deny = type, str, int, any, PermissionError
    blocked = ("socket.", "subprocess.", "os.system", "os.exec", "os.spawn", "os.posix_spawn",
               "os.fork", "os.forkpty", "pty.", "ctypes.", "gc.get_", "sqlite3.", "mmap.",
               "os.remove", "os.rmdir", "os.rename", "os.mkdir", "os.link", "os.symlink",
               "os.truncate", "os.chmod", "os.chown", "os.chflags", "os.utime", "os.setxattr",
               "os.removexattr", "shutil.")
    # C modules whose process and file calls raise no audit event of their own
    unaudited = ("_posixsubprocess", "_posixshmem", "_dbm", "_gdbm")
    write_flags = os.O_WRONLY | os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_TRUNC

    def readable(path) -> bool:
        if type_(path) is not str_ or not path.startswith("/") or ".." in path.split("/"):
            return False
        return any_((path + "/").startswith(r) for r in roots)

    def hook(event, args):
        if event.startswith(blocked):
            ok = False
        elif event == "open":
            path, mode, flags = args
            writes = (mode is None and flags & write_flags) or (
                type_(mode) is str_ and any_(c in mode for c in "wax+"))
            ok = type_(path) is int_ or (not writes and readable(path))
        elif event in ("os.listdir", "os.scandir"):
            ok = readable(args[0])
        elif event == "import":
            ok, event = args[0] not in unaudited, f"import {args[0]}"
        else:
            return
        if not ok:
            raise deny(f"{event} blocked: policies have no file, network, or subprocess access")

    sys.addaudithook(hook)


def main() -> None:
    proto_out = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # anything the policy prints lands on stderr
    sys.stdout = sys.stderr
    path = sys.argv[1]

    def send(obj):
        proto_out.write(json.dumps(obj) + "\n")
        proto_out.flush()

    policy = None
    for line in sys.stdin:
        msg = json.loads(line)
        try:
            if "init" in msg:
                ns = {"__name__": "policy_module"}
                with open(path) as f:
                    code = compile(f.read(), "policy.py", "exec")
                for src in ("policy.py", __file__):  # cache now so tracebacks keep source lines
                    linecache.getlines(src)
                _deny_io()
                exec(code, ns)
                if "Policy" not in ns:
                    raise RuntimeError("policy code does not define class Policy")
                policy = ns["Policy"](msg["init"]["track"], msg["init"]["car"])
                send({"ok": True})
            else:
                a = policy.act(msg["obs"])
                send({"a": [float(a[0]), float(a[1]), float(a[2])]})
        except BaseException:
            send({"error": traceback.format_exc(limit=6)[-2000:]})


if __name__ == "__main__":
    main()
