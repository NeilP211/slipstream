"""Check that every number in the README prose comes from a results file.

    uv run python bench/figures/check_readme_numbers.py [--results results/quiet]
        [--docs README.md docs/RESULTS.md]

A prose number passes when some numeric value in the results JSON (any leaf, or a dict key that
parses as a number) equals it at the precision it is written with: "435.2" matches values in
[435.15, 435.25]. A unit after the number scales the value first: "%" multiplies by 100,
"ms" by 1e3, "us" by 1e6, "MiB" divides bytes by 2^20, "GiB" by 2^30, and "MB", "GB", "KB"
accept the decimal or the binary divisor. Every unit also accepts the unscaled value, for
fields already stored in that unit (`median_ms`, `peak_mlx_memory_mb`).

Not checked, because they are not measurements: fenced code blocks, inline code, HTML
comments, link targets and URLs, ISO dates, version strings (0.32.5), and numbers glued to a
letter or to another number (Qwen3-0.6B, B8, p99, 1x1024, 899c855). A number written as a
range with a hyphen (2-3) is skipped as well.

Exit 0 when every number matches, 1 when any does not (each is printed with its line), 2 when a
document or the results folder is missing.
"""

from __future__ import annotations

import argparse
import bisect
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

UNIT_SCALES: dict[str | None, tuple[float, ...]] = {
    None: (1.0,),
    "x": (1.0,),
    "s": (1.0,),
    "tok/s": (1.0,),
    "req/s": (1.0,),
    "%": (100.0, 1.0),
    "ms": (1e3, 1.0),
    "us": (1e6, 1.0),
    "KiB": (2.0**-10, 1.0),
    "MiB": (2.0**-20, 1.0),
    "GiB": (2.0**-30, 1.0),
    "KB": (1e-3, 2.0**-10, 1.0),
    "MB": (1e-6, 2.0**-20, 1.0),
    "GB": (1e-9, 2.0**-30, 1.0),
}
_UNITS = "|".join(re.escape(u) for u in sorted((u for u in UNIT_SCALES if u), key=len,
                                               reverse=True))  # fmt: skip
NUM_RE = re.compile(
    r"(?<![\w.,/-])(?P<sign>-)?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    rf"(?:\s?(?P<unit>{_UNITS}))?"
    r"(?![\w]|\.\d|,\d|-\d)"
)
# Spans replaced by spaces before numbers are read (newlines kept, so line numbers hold).
STRIP_RES = [
    re.compile(r"^```.*?^```", re.S | re.M),  # fenced code
    re.compile(r"<!--.*?-->", re.S),  # HTML comments
    re.compile(r"`[^`\n]*`"),  # inline code
    re.compile(r"\]\([^)\s]*\)"),  # link targets
    re.compile(r"<https?://[^>\s]*>"),  # autolinks
    re.compile(r"https?://\S+"),  # bare URLs
    re.compile(r"\b\d{4}-\d{2}-\d{2}\b"),  # ISO dates
    re.compile(r"\b\d+(?:\.\d+){2,}\b"),  # versions
]


@dataclass(frozen=True)
class Num:
    text: str
    value: float
    decimals: int
    unit: str | None
    line: int


@dataclass(frozen=True)
class Miss:
    path: str
    num: Num


def _blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


def prose(text: str) -> str:
    for rx in STRIP_RES:
        text = rx.sub(_blank, text)
    return text


def extract_numbers(text: str) -> list[Num]:
    text = prose(text)
    out = []
    for m in NUM_RE.finditer(text):
        raw = m.group("num")
        digits = raw.replace(",", "")
        decimals = len(digits.split(".")[1]) if "." in digits else 0
        value = float(digits) * (-1 if m.group("sign") else 1)
        shown = ("-" if m.group("sign") else "") + raw
        line = text.count("\n", 0, m.start()) + 1
        out.append(Num(shown, value, decimals, m.group("unit"), line))
    return out


def _walk(obj, out: list[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, int | float):
        out.append(float(obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            try:
                out.append(float(k))
            except ValueError:
                pass
            _walk(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _walk(v, out)


def collect_values(results: Path) -> list[float]:
    vals: list[float] = []
    for p in sorted(results.rglob("*.json")):
        _walk(json.loads(p.read_text()), vals)
    return [v for v in vals if v == v and abs(v) != float("inf")]


class ValueIndex:
    """Sorted copies of the values, one per scale, so each prose number is two bisections."""

    def __init__(self, values: list[float]):
        scales = {s for ss in UNIT_SCALES.values() for s in ss}
        self.by_scale = {s: sorted(v * s for v in values) for s in scales}

    def match(self, num: Num) -> bool:
        tol = 0.5 * 10.0**-num.decimals * (1 + 1e-9) + 1e-12
        for s in UNIT_SCALES[num.unit]:
            arr = self.by_scale[s]
            i = bisect.bisect_left(arr, num.value - tol)
            if i < len(arr) and arr[i] <= num.value + tol:
                return True
        return False


def check(docs: list[Path], results: Path) -> tuple[list[Miss], int]:
    idx = ValueIndex(collect_values(results))
    misses, checked = [], 0
    for doc in docs:
        for num in extract_numbers(doc.read_text()):
            checked += 1
            if not idx.match(num):
                misses.append(Miss(str(doc), num))
    return misses, checked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "quiet")
    ap.add_argument("--docs", type=Path, nargs="+",
                    default=[ROOT / "README.md", ROOT / "docs" / "RESULTS.md"])  # fmt: skip
    a = ap.parse_args(argv)
    missing = [p for p in [a.results, *a.docs] if not p.exists()]
    if missing:
        for p in missing:
            print(f"missing: {p}")
        return 2
    misses, checked = check(a.docs, a.results)
    for m in misses:
        unit = f" {m.num.unit}" if m.num.unit else ""
        print(f"{m.path}:{m.num.line}: {m.num.text}{unit} is not a value in {a.results}")
    print(f"checked {checked} numbers in {len(a.docs)} files against {a.results}: "
          f"{len(misses)} not found")  # fmt: skip
    return 1 if misses else 0


if __name__ == "__main__":
    sys.exit(main())
