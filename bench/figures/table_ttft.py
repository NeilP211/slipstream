"""T5: time to first token without HTTP (B2): against prompt length on an idle engine and under
8 decoding sequences, and for a batch of prompts of uneven length.

    uv run python bench/figures/table_ttft.py --results results/provisional --out DIR

Every cell is the median over the repetitions, with the range behind it.
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl

SECTIONS = [("idle", "idle"), ("under_load", "8 decoding")]
ENGINES = ["slipstream", "mlx_lm"]


def cell(vals: list[float]) -> str:
    if not vals:
        return "n/a"
    mid = fl.fmt(fl.median(vals), 3)
    return mid if len(vals) == 1 else f"{mid} ({fl.fmt(min(vals), 3)} to {fl.fmt(max(vals), 3)})"


def _by_engine(points: dict[str, dict]) -> list[tuple[str, list[dict]]]:
    rs = [p["result"] for p in points.values()]
    return [(e, [r for r in rs if r["engine"] == e]) for e in ENGINES
            if any(r["engine"] == e for r in rs)]  # fmt: skip


def prompt_rows(points: dict[str, dict]) -> tuple[list[str], list[list[str]]]:
    """(prompt lengths, rows of [state, engine, configuration, one cell per length])."""
    groups = _by_engine(points)
    lens = sorted({n for _, rs in groups for r in rs for c in r["idle"].values() for n in c},
                  key=int)  # fmt: skip
    rows = []
    for key, label in SECTIONS:
        for engine, rs in groups:
            for conf in rs[0][key]:
                rows.append([label, engine, conf,
                             *(cell([r[key][conf][n]["ttft_s"] for r in rs if n in r[key][conf]])
                               for n in lens)])  # fmt: skip
    return lens, rows


def ragged_rows(points: dict[str, dict]) -> list[list[str]]:
    groups = _by_engine(points)
    shapes = list(groups[0][1][0]["ragged"]) if groups else []
    return [[s, engine, cell([r["ragged"][s]["batch_s"] for r in rs]),
             cell([min(r["ragged"][s]["per_request_s"]) for r in rs])]
            for s in shapes for engine, rs in groups]  # fmt: skip


def make(results: Path, out: Path) -> list[Path]:
    pts = fl.load_points(results, "b2")
    lens, rows = prompt_rows(pts)
    body = fl.md_table(["Engine state", "Engine", "Configuration",
                        *(f"{n} tokens" for n in lens)], rows)  # fmt: skip
    body += "\n\n" + fl.md_table(["Prompts submitted together", "Engine",
                                  "All first tokens out", "First of them"],
                                 ragged_rows(pts))  # fmt: skip
    notes = ["Seconds; median over the repetitions (lowest to highest).",
             "Both engines run in process. mlx-lm uses its default BatchGenerator settings here, "
             "which prefill up to 8 prompts together, padded to the longest; no tuned mlx-lm was "
             "measured on these shapes."]  # fmt: skip
    if not pts:
        notes.insert(0, "No B2 results.")
    return [fl.write_table(out, "T5_ttft", "T5 Time to first token in process (B2)", body,
                           fl.provisional(pts.values()), notes)]  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
