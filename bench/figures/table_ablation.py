"""T2: ablation table from B6: one row per switch and arm, relative change in output tokens per
second and in p99 TTFT against the switch's baseline arm (the default engine).

    uv run python bench/figures/table_ablation.py --results results/provisional --out DIR
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl

ORDER = ["attn_mode", "pool_dtype", "paged", "chunked_prefill", "prefix_cache", "speculation",
         "block_size", "weights"]  # fmt: skip


def rows(points: dict[str, dict]) -> list[list[str]]:
    out = []
    for sw in sorted(points, key=lambda s: ORDER.index(s) if s in ORDER else len(ORDER)):
        r = points[sw]["result"]
        summ = r["summary"]
        base = summ["baseline"]
        b = summ["arms"][base]
        for arm, a in summ["arms"].items():
            if arm == base:
                continue
            p99 = f", p99 {fl.fmt(b['p99_ttft_s'])} s" if b["p99_ttft_s"] is not None else ""
            out.append([sw, f"{base} ({fl.fmt(b['tokens_per_s'], 1)} tok/s{p99})", arm,
                        fl.fmt(a["tokens_per_s_change"], 1, pct=True),
                        fl.fmt(a["p99_ttft_s_change"], 1, pct=True), str(a.get("reps")),
                        (r.get("note") or "").replace("|", "/")])  # fmt: skip
    return out


def make(results: Path, out: Path) -> list[Path]:
    pts = fl.load_points(results, "b6")
    body = fl.md_table(["Switch", "Baseline arm", "Arm", "Throughput change", "p99 TTFT change",
                        "Reps", "Note"], rows(pts))  # fmt: skip
    notes = ["Throughput: closed batch of one long and seven 128-token prompts. p99 TTFT: the "
             "in-process BurstGPT open loop at a fixed rate. Arms alternate in ABBA order.",
             "A negative p99 TTFT change is an improvement; a negative throughput change is a "
             "loss."]  # fmt: skip
    if not pts:
        notes.insert(0, "No B6 results.")
    return [fl.write_table(out, "T2_ablation", "T2 Ablations (B6)", body,
                           fl.provisional(pts.values()), notes)]  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
