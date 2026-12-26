"""Parsers of bench/env.py on captured command output (no subprocess, runs on Linux)."""

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
_spec = importlib.util.spec_from_file_location("bench_env", ROOT / "bench" / "env.py")
env = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(env)

THERM_QUIET = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
Note: No CPU power status has been recorded
"""

THERM_LIMITED = """Note: No thermal warning level has been recorded
Note: No performance warning level has been recorded
2026-12-18 10:00:00 -0500 CPU Power notify
\tCPU_Scheduler_Limit \t= 100
\tCPU_Available_CPUs \t= 8
\tCPU_Speed_Limit \t= 72
"""

VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                    58151.
Pages active:                                 360675.
Pageins:                                   307385474.
Pageouts:                                    3031930.
Swapins:                                    88747925.
Swapouts:                                  104050767.
"""


def test_swapusage():
    s = "vm.swapusage: total = 4096.00M  used = 3488.75M  free = 607.25M  (encrypted)"
    assert env.parse_swapusage(s) == {"total_mb": 4096.0, "used_mb": 3488.75, "free_mb": 607.25}
    assert env.parse_swapusage("total = 1.50G  used = 0.25G  free = 1.25G") == {
        "total_mb": 1536.0, "used_mb": 256.0, "free_mb": 1280.0,
    }  # fmt: skip
    assert env.parse_swapusage("") is None


def test_therm_quiet_and_limited():
    q = env.parse_therm(THERM_QUIET)
    assert q["limits"] == {} and q["throttled"] is False
    lim = env.parse_therm(THERM_LIMITED)
    assert lim["limits"] == {
        "CPU_Scheduler_Limit": 100, "CPU_Available_CPUs": 8, "CPU_Speed_Limit": 72,
    }  # fmt: skip
    assert lim["throttled"] is True
    unl = env.parse_therm(THERM_LIMITED.replace("= 72", "= 100"))
    assert unl["throttled"] is False


def test_therm_warning_level_counts_as_throttled():
    text = "Thermal warning level set to 1.\nNote: No performance warning level has been recorded\n"
    assert env.parse_therm(text)["throttled"] is True


def test_vm_stat():
    v = env.parse_vm_stat(VM_STAT)
    assert v["page_size"] == 16384
    assert v["pageouts"] == 3031930 and v["swapouts"] == 104050767
    assert v["pageins"] == 307385474 and v["swapins"] == 88747925
    assert env.parse_vm_stat("") is None


def test_power():
    batt = "Now drawing from 'AC Power'\n -InternalBattery-0 (id=1)\t100%; charged; present: true\n"
    assert env.parse_power(batt, " lowpowermode         0\n") == {
        "source": "AC Power", "battery_percent": 100, "low_power_mode": False,
    }  # fmt: skip
    p = env.parse_power("Now drawing from 'Battery Power'\n -InternalBattery-0 (id=1)\t57%;", "")
    assert p == {"source": "Battery Power", "battery_percent": 57, "low_power_mode": None}
    assert env.parse_power("", " lowpowermode 1")["low_power_mode"] is True


def test_lid():
    text = '      "AppleClamshellCausesSleep" = Yes\n      "AppleClamshellState" = {}\n'
    assert env.parse_lid(text.format("No")) is False
    assert env.parse_lid(text.format("Yes")) is True
    assert env.parse_lid("") is None and env.parse_lid(None) is None


def test_capture_never_raises_without_tools(monkeypatch):
    # On a machine without sysctl, pmset or git every probe degrades to None.
    monkeypatch.setattr(env, "sh", lambda *cmd: None)
    snap = env.snapshot()
    assert set(snap) >= {"loadavg", "swap", "therm", "vm"}
    assert snap["swap"] is None and snap["therm"] is None and snap["lid_closed"] is None
    info = env.static_info()
    assert info["git_sha"] is None and info["chip"] is None
    assert "python" in info
