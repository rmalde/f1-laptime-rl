"""The prompt tells policies they have no file, network, or subprocess access. Check that holds.

  python tests/test_sandbox.py      (or: pytest tests/)
"""

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "runtime"))

from f1env import sim  # noqa: E402
from f1env.sim import run_lap  # noqa: E402

SIM_SOURCE = str(Path(sim.__file__).resolve())
WRITE_TARGET = Path(tempfile.gettempdir()) / "f1_policy_write_test"

# Each snippet runs in Policy.__init__; without the guard every one of them succeeds.
FORBIDDEN = {
    "read the evaluator": f"open({SIM_SOURCE!r}).read()",
    "list the evaluator's folder": f"import os; os.listdir({str(Path(SIM_SOURCE).parent)!r})",
    "write a file": f"open({str(WRITE_TARGET)!r}, 'w').write('x')",
    "open a socket": "import socket; socket.socket().close()",
    "run a subprocess": "import subprocess; subprocess.run(['true'])",
    "run a shell command": "import os; os.system('true')",
    "call C directly": "import ctypes; ctypes.CDLL(None)",
}

POLICY = """
class Policy:
    def __init__(self, track, car):
        {action}

    def act(self, obs):
        return 0.0, 1.0, 0.0
"""

# README lap times: the guard must not change them.
REFERENCE_LAPS = {
    "examples/opus_5_5_best_85.9s.py": 85.943,
    "examples/qwen_rl_step31_75.8s.py": 75.803,
    "examples/qwen_rl_step94_76.1s.py": 76.062,
    "examples/qwen_untrained_174.6s.py": 174.637,
    "policies/baseline_aggressive.py": 86.400,
    "policies/baseline_centerline.py": 87.226,
    "policies/baseline_cautious.py": 92.409,
}


def _run(action: str) -> dict:
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "policy.py"
        path.write_text(POLICY.format(action=action))
        return run_lap(path, record_trace=False)


def test_forbidden_actions_fail():
    allowed = []
    for name, action in FORBIDDEN.items():
        r = _run(action)
        WRITE_TARGET.unlink(missing_ok=True)
        if not (r["reason"] == "policy_error" and "blocked" in r["detail"]):
            allowed.append((name, r["reason"]))
    assert not allowed, allowed


def test_allowed_imports_still_work():
    r = _run("import bisect, heapq, math, numpy as np; np.linalg.norm(np.ones(3))")
    assert r["reason"] == "crash", (r["reason"], r["detail"][-300:])  # full throttle, no steering


def test_reference_laps_unchanged():
    for rel, lap in REFERENCE_LAPS.items():
        r = run_lap(ROOT / rel, record_trace=False)
        assert r["finished"] and round(r["lap_time"], 3) == lap, (rel, r["reason"], r["lap_time"])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
