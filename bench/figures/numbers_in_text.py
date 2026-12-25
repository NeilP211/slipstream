"""Find the numbers in the prose of a Markdown document.

Not reported, because they are not measurements: fenced code blocks, inline code, HTML comments,
link targets and URLs, ISO dates, version strings (0.32.5), and numbers glued to a letter or to
another number (Qwen3-0.6B, B8, p99, 1x1024, 899c855). A number written as a range with a hyphen
(2-3) is skipped as well.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

UNITS = ("x", "s", "tok/s", "req/s", "%", "ms", "us", "KiB", "MiB", "GiB", "KB", "MB", "GB")
_UNITS = "|".join(re.escape(u) for u in sorted(UNITS, key=len, reverse=True))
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
    unit: str | None
    line: int
    start: int  # offset in the text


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
        shown = (m.group("sign") or "") + m.group("num")
        line = text.count("\n", 0, m.start()) + 1
        out.append(Num(shown, m.group("unit"), line, m.start("num")))
    return out
