"""Check README.md, docs/RESULTS.md and the results in docs/FOLLOWUP.md against the result files,
number by number.

    uv run python bench/figures/check_readme_numbers.py [--results DIR] [--followup DIR]

`claims.py` (registered study) and `claims_followup.py` (follow-up) compute every table row and
every sentence with a number from the results. The check fails when one of these texts is not in
its document (a number, a unit or the wording around it is different), and when the document has
a number that no such text covers. The design part of docs/FOLLOWUP.md is a plan and is not read.

Exit 0 when the documents agree with the results, 1 when they do not, 2 when a file is missing.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "figures"))
import claims  # noqa: E402
import claims_followup  # noqa: E402
from numbers_in_text import extract_numbers  # noqa: E402


def expected(quiet: Path, followup: Path) -> dict[str, list[str]]:
    """{document: texts that must be in it}, from both result sets."""
    out = claims.claims(quiet)
    for name, texts in claims_followup.claims(followup).items():
        out.setdefault(name, []).extend(texts)
    return out


def document(name: str) -> str:
    """The text to check. The design part of docs/FOLLOWUP.md is blanked, lines kept."""
    text = (ROOT / name).read_text()
    if name == "docs/FOLLOWUP.md":
        at = text.index("\n## Results (")
        text = re.sub(r"[^\n]", " ", text[:at]) + text[at:]
    return text


def find(expected: str, text: str) -> list[tuple[int, int]]:
    """Where `expected` stands in `text`, whatever the line breaks."""
    rx = r"\s+".join(re.escape(w) for w in expected.split())
    # no digit may follow or precede, so that 2.0 is not found in 12.05
    return [m.span() for m in re.finditer(rf"(?<![\d.]){rx}(?!\d|\.\d)", text)]


def problems(text: str, expected: list[str]) -> list[str]:
    spans, out = [], []
    for e in expected:
        hits = find(e, text)
        spans += hits
        if not hits:
            out.append(f"not in the document: {e}")
    for n in extract_numbers(text):
        if not any(a <= n.start < b for a, b in spans):
            out.append(f"line {n.line}: {n.text}{' ' + n.unit if n.unit else ''} has no source")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "quiet")
    ap.add_argument("--followup", type=Path, default=ROOT / "results" / "followup")
    a = ap.parse_args(argv)
    for f in (a.results / "derived.json", a.followup / "summary.json"):
        if not f.is_file():
            print(f"missing: {f}")
            return 2
    bad, checked = 0, {}
    for name, texts in expected(a.results, a.followup).items():
        text = document(name)
        checked[name] = len(extract_numbers(text))
        for p in problems(text, texts):
            print(f"{name}: {p}")
            bad += 1
    print(f"checked {sum(checked.values())} numbers ("
          + ", ".join(f"{name} {n}" for name, n in checked.items())
          + f") against {a.results} and {a.followup}: {bad} problems")  # fmt: skip
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
