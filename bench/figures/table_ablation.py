"""T2: ablation table from B6: one row per switch and arm, relative change in output tokens per
second and in p99 TTFT against the switch's reference arm (the tuned engine, prefix cache on).

    uv run python bench/figures/table_ablation.py --results results/provisional --out DIR
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl

ORDER = ["attn_mode", "pool_dtype", "paged", "chunked_prefill", "prefix_cache", "speculation",
         "block_size", "weights"]  # fmt: skip
METRICS = [("tokens_per_s", "throughput"), ("p99_ttft_s", "p99 TTFT")]


def _runs(r: dict, arm: str, key: str) -> list[float]:
    return [x[key] for x in r["runs"][arm] if x[key] is not None]


def _workload(p: dict) -> tuple[str, bool]:
    """Runs are comparable when they share the model and whether the arm has an open loop (the
    paged switch runs one prompt at a time and has none)."""
    r = p["result"]
    return p["model"]["name"], bool(_runs(r, r["summary"]["baseline"], "p99_ttft_s"))


def default_spread(points: dict[str, dict]) -> dict[tuple[str, bool], dict]:
    """Lowest and highest run of the reference arm per workload: every switch runs the same
    configuration as its first arm, so these are repetitions of it."""
    out: dict = {}
    for key in {_workload(p) for p in points.values()}:
        rs = [p["result"] for p in points.values() if _workload(p) == key]
        d = {"runs": sum(len(r["runs"][r["summary"]["baseline"]]) for r in rs)}
        for m in ("tokens_per_s", "p99_ttft_s"):
            v = [x for r in rs for x in _runs(r, r["summary"]["baseline"], m)]
            d[m] = (min(v), max(v)) if v else None
        out[key] = d
    return out


def _outside(runs: list[float], span: tuple[float, float] | None) -> bool:
    return bool(runs) and span is not None and (max(runs) < span[0] or min(runs) > span[1])


def rows(points: dict[str, dict]) -> list[list[str]]:
    out = []
    spread = default_spread(points)
    for sw in sorted(points, key=lambda s: ORDER.index(s) if s in ORDER else len(ORDER)):
        r = points[sw]["result"]
        summ = r["summary"]
        base = summ["baseline"]
        span = spread[_workload(points[sw])]

        def pair(arm, key, digits, r=r, base=base):
            a, b = _runs(r, base, key), _runs(r, arm, key)
            if not a or not b:
                return "n/a"
            return " / ".join(", ".join(fl.fmt(x, digits) for x in v) for v in (a, b))

        for arm, a in summ["arms"].items():
            if arm == base:
                continue
            beyond = [label for key, label in METRICS if _outside(_runs(r, arm, key), span[key])]
            out.append([sw, base, arm,
                        fl.fmt(a["tokens_per_s_change"], 1, pct=True),
                        pair(arm, "tokens_per_s", 1),
                        fl.fmt(a["p99_ttft_s_change"], 1, pct=True), pair(arm, "p99_ttft_s", 2),
                        ", ".join(beyond) or "neither",
                        (r.get("note") or "").replace("|", "/")])  # fmt: skip
    return out


def make(results: Path, out: Path) -> list[Path]:
    pts = fl.load_points(results, "b6")
    body = fl.md_table(["Switch", "Reference arm", "Arm", "Throughput change",
                        "Runs, tok/s (reference / arm)", "p99 TTFT change",
                        "Runs, p99 s (reference / arm)", "Outside the reference arm's range",
                        "Note"], rows(pts))  # fmt: skip
    notes = ["Throughput: closed batch of one long and seven 128-token prompts. p99 TTFT: the "
             "in-process BurstGPT open loop at a fixed rate. Arms alternate in ABBA order; a "
             "change compares the medians of the runs listed.",
             "A negative p99 TTFT change is an improvement; a negative throughput change is a "
             "loss."]  # fmt: skip
    if pts:
        cfg = next(iter(pts.values()))["engine_config"]
        notes.append(f"The reference arm is the tuned configuration, not the engine's default: "
                     f"{cfg['prefill_tokens']} prefill tokens per step, at most "
                     f"{cfg['max_prefill_segments']} prefill segments, prefix cache "
                     f"{cfg['evict']}.")  # fmt: skip
    for (model, open_loop), d in sorted(default_spread(pts).items()):
        t, p = d["tokens_per_s"], d["p99_ttft_s"]
        notes.append(f"Range of the reference arm on {model}"
                     f"{'' if open_loop else ' with one prompt'}: {d['runs']} runs, "
                     f"{fl.fmt(t[0], 1)} to {fl.fmt(t[1], 1)} tok/s"
                     + (f", p99 {fl.fmt(p[0])} to {fl.fmt(p[1])} s." if p else "."))
    if pts:
        notes.append("The range column names the metrics for which every run of the arm falls "
                     "outside that range. It was added after the runs were seen, as a reading aid; "
                     "no rule depends on it.")  # fmt: skip
        notes += [f"Flag: b6/{x}." for x in fl.run_flags(pts)]
    else:
        notes.insert(0, "No B6 results.")
    return [fl.write_table(out, "T2_ablation", "T2 Ablations (B6)", body,
                           fl.provisional(pts.values()), notes)]  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
