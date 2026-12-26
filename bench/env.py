"""Environment capture for benchmark results.

Two parts:

  static_info()  what does not change during a run: git sha and dirty flag, Python, MLX and
                 mlx-lm versions, macOS version, chip, RAM, model revisions are added by callers
  snapshot()     what can change between points: load average, swap use, pageouts and swapouts
                 (`vm_stat`), thermal limits (`pmset -g therm`), power source, low power mode, and
                 whether a laptop's lid is closed

Every probe degrades to None when its command is missing (Linux CI, a sandbox), so callers can
record whatever is available and never crash on it. The parsers are pure functions over the
command text and are tested on captured output.

    uv run python bench/env.py        # prints one JSON object with both parts
"""

from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_UNIT_MB = {"K": 1 / 1024, "M": 1.0, "G": 1024.0, "T": 1024.0 * 1024.0}


def sh(*cmd: str) -> str | None:
    """Stdout of a command, or None if it is missing or fails."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.stdout if r.returncode == 0 else None


# parsers
def parse_swapusage(text: str | None) -> dict | None:
    """`sysctl vm.swapusage` -> total, used and free in MB."""
    if not text:
        return None
    out = {}
    for key in ("total", "used", "free"):
        m = re.search(rf"{key}\s*=\s*([\d.]+)([KMGT])", text)
        if m is None:
            return None
        out[f"{key}_mb"] = round(float(m.group(1)) * _UNIT_MB[m.group(2)], 2)
    return out


def parse_therm(text: str | None) -> dict | None:
    """`pmset -g therm` -> the reported limits and whether any of them throttles.

    Throttled means a speed or scheduler limit below 100, or a thermal or performance warning
    level that was set (the quiet output says "No ... warning level has been recorded")."""
    if text is None:
        return None
    limits = {k: int(v) for k, v in re.findall(r"(CPU_\w+)\s*=\s*(\d+)", text)}
    warned = any(
        "warning level" in line.lower() and "no " not in line.lower()
        for line in text.splitlines()
    )
    slowed = any(v < 100 for k, v in limits.items() if k.endswith("_Limit"))
    return {"limits": limits, "throttled": bool(warned or slowed), "raw": text.strip()}


def parse_vm_stat(text: str | None) -> dict | None:
    """`vm_stat` -> page size and the cumulative pagein, pageout, swapin and swapout counts."""
    if not text:
        return None
    m = re.search(r"page size of (\d+) bytes", text)
    out: dict = {"page_size": int(m.group(1)) if m else None}
    for key in ("Pageins", "Pageouts", "Swapins", "Swapouts"):
        mm = re.search(rf"^{key}:\s+(\d+)\.", text, re.MULTILINE)
        out[key.lower()] = int(mm.group(1)) if mm else None
    return out


def parse_power(batt: str | None, settings: str | None) -> dict:
    """`pmset -g batt` and `pmset -g` -> power source, battery percent, low power mode."""
    src = re.search(r"drawing from '([^']+)'", batt or "")
    pct = re.search(r"(\d+)%", batt or "")
    lpm = re.search(r"lowpowermode\s+(\d)", settings or "")
    return {
        "source": src.group(1) if src else None,
        "battery_percent": int(pct.group(1)) if pct else None,
        "low_power_mode": (lpm.group(1) == "1") if lpm else None,
    }


def parse_lid(text: str | None) -> bool | None:
    """`ioreg -r -k AppleClamshellState -d 1` -> whether the lid is closed (None: no lid)."""
    m = re.search(r'"AppleClamshellState" = (Yes|No)', text or "")
    return m.group(1) == "Yes" if m else None


# capture
def lid_closed() -> bool | None:
    return parse_lid(sh("ioreg", "-r", "-k", "AppleClamshellState", "-d", "1"))


def _version(pkg: str) -> str | None:
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _strip(s: str | None) -> str | None:
    return s.strip() if s is not None else None


def static_info() -> dict:
    sha = _strip(sh("git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"))
    dirty = sh("git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no")
    mem = _strip(sh("sysctl", "-n", "hw.memsize"))
    return {
        "git_sha": sha or None,
        "git_dirty": bool(dirty.strip()) if dirty is not None else None,
        "python": platform.python_version(),
        "mlx": _version("mlx"),
        "mlx_lm": _version("mlx-lm"),
        "macos": platform.mac_ver()[0] or None,
        "chip": _strip(sh("sysctl", "-n", "machdep.cpu.brand_string")) or None,
        "ram_bytes": int(mem) if mem and mem.isdigit() else None,
        "cpu_count": os.cpu_count(),
    }


def snapshot() -> dict:
    try:
        load = [round(x, 2) for x in os.getloadavg()]
    except OSError:
        load = None
    return {
        "time_unix": round(time.time(), 3),
        "loadavg": load,
        "swap": parse_swapusage(sh("sysctl", "vm.swapusage")),
        "vm": parse_vm_stat(sh("vm_stat")),
        "therm": parse_therm(sh("pmset", "-g", "therm")),
        "power": parse_power(sh("pmset", "-g", "batt"), sh("pmset", "-g")),
        "lid_closed": lid_closed(),
    }


def swap_growth_mb(before: dict, after: dict) -> float | None:
    """Swap used at `after` minus at `before`, in MB (None if either is unknown)."""
    a, b = (before or {}).get("swap"), (after or {}).get("swap")
    if not a or not b:
        return None
    return round(b["used_mb"] - a["used_mb"], 2)


if __name__ == "__main__":
    json.dump({"static": static_info(), "snapshot": snapshot()}, sys.stdout, indent=1)
    print()
