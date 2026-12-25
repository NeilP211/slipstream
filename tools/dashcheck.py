"""Fail if any tracked text file contains an em dash or an en dash.

The two characters are built with chr() so this file does not trip its own check.
Usage: python tools/dashcheck.py [paths...]   (default: every file git tracks)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

BANNED = {chr(0x2014): "U+2014", chr(0x2013): "U+2013"}
BANNED_BYTES = {ch.encode(): code for ch, code in BANNED.items()}


def tracked_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        check=True,
        capture_output=True,
    ).stdout
    return [Path(p) for p in out.decode().split("\0") if p]


def scan(path: Path) -> list[str]:
    try:
        data = path.read_bytes()
    except (FileNotFoundError, IsADirectoryError):
        return []
    if b"\0" in data or not any(b in data for b in BANNED_BYTES):  # a NUL byte means binary
        return []
    hits = []
    for i, line in enumerate(data.split(b"\n"), start=1):
        for b, code in BANNED_BYTES.items():
            if b in line:
                hits.append(f"{path}:{i}: {code}")
    return hits


def main(argv: list[str]) -> int:
    files = [Path(a) for a in argv] if argv else tracked_files()
    hits = [h for f in files for h in scan(f)]
    for h in hits:
        print(h)
    print(f"dashcheck: {len(files)} files scanned, {len(hits)} lines with a banned dash")
    return 1 if hits else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
