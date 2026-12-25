"""T4: decomposition on the B3 workload: mlx-lm default, mlx-lm tuned, slipstream with gather
attention, slipstream with the block-table kernel. Rate-search brackets per SLO level, p99 TTFT at
a common rate, and the B3i footprint delta.

    uv run python bench/figures/table_decomposition.py --results results/provisional --out DIR

The common rate is the highest rate that every configuration present measured in its search.
Only this table supports a "because" in the README.
"""

from __future__ import annotations

from pathlib import Path

import figlib as fl
import ratesearch as rs
import run

ROWS = [("mlx_lm.server-default", "mlx-lm default", None),
        ("mlx_lm.server-tuned", "mlx-lm {}", "mlx_lm"),
        ("slipstream-gather-tuned", "slipstream, gather attention ({}, tuned with the kernel)",
         None),
        ("slipstream-tuned", "slipstream, block-table kernel ({})", "slipstream")]  # fmt: skip
NOT_TUNED = "not tuned (first of the tuning grid)"
LEVELS = ["1.0", "2.0", "4.0"]


SUFFIX = {"search": "", "unconfirmed": " not confirmed", "confirmed": " confirmed"}


def bracket(b: dict | None, state: str = "search") -> str:
    if not b:
        return "n/a"
    if state == "invalid":
        return "invalid"
    rp = fl.fmt(b["r_pass"], 3) if b.get("r_pass") is not None else "none"
    rf = fl.fmt(b["r_fail"], 3) if b.get("r_fail") is not None else "none"
    return f"[{rp}, {rf})" + SUFFIX[state]


def row_labels(results: Path) -> dict[str, str]:
    """{configuration: row label}, saying `tuned` only where the tuning had a valid winner."""
    tune = fl.load_points(results, "tune")
    out = {}
    for cfg, label, _ in ROWS:
        t = tune.get(run.split_cfg(cfg)[0])
        ok = t is None or rs.tuned_config(t["result"])[1]
        out[cfg] = label.format("tuned" if ok else NOT_TUNED)
    return out


def common_rate(verdicts: dict[str, dict]) -> float | None:
    sets = [{float(r) for r in v} for v in verdicts.values() if v]
    common = set.intersection(*sets) if sets else set()
    return max(common) if common else None


def make(results: Path, out: Path) -> list[Path]:
    b3 = fl.load_points(results, "b3")
    b3i = fl.load_points(results, "b3i")
    sustained = (b3.get("verdict") or {}).get("result", {}).get("sustained", {})
    mem = (b3i.get("verdict") or {}).get("result", {}).get("memory", {})
    verdicts = {cfg: (b3.get(f"search-{cfg}") or {}).get("result", {}).get("verdicts", {})
                for cfg, _, _ in ROWS}  # fmt: skip
    rate = common_rate({c: v for c, v in verdicts.items() if v})
    rows, why, labels = [], [], row_labels(results)
    for cfg, _, mem_key in ROWS:
        label = labels[cfg]
        ran = bool(verdicts[cfg])
        s = sustained.get(cfg, {})
        bad = fl.invalid_rates(results, "b3", cfg)
        states = {lv: rs.bracket_state(s.get(lv), bad) for lv in LEVELS}
        why += [f"{label}, {float(lv):g} s: {st}: {w}." for lv, (st, w) in states.items()
                if st in ("invalid", "unconfirmed")]  # fmt: skip
        p99 = None
        if ran and rate is not None:
            p99 = verdicts[cfg].get(str(float(rate)), {}).get("p99_ttft_s")
        fp = mem.get(mem_key, {}).get("footprint_delta_bytes") if mem_key else None
        rows.append([label, *(bracket(s.get(lv), states[lv][0]) for lv in LEVELS),
                     "not run" if not ran else "invalid" if rate in bad else fl.fmt(p99),
                     fl.fmt(fp / 2**20, 1) if fp is not None else "not measured"])  # fmt: skip
    rate_s = fl.fmt(rate, 3) if rate is not None else "n/a"
    body = fl.md_table(["Configuration", "Search bracket, req/s: p99 TTFT 1 s", "2 s", "4 s",
                        f"p99 TTFT (s) at {rate_s} req/s", "Footprint delta (MiB, B3i)"],
                       rows)  # fmt: skip
    notes = ["Brackets are [r_pass, r_fail) from the rate search, not sustained rates; 'none' "
             "means the search found no failing (or no passing) rate in its range. Only the two "
             "rates of the 2 s bracket were run again, and a bracket is a sustained rate only "
             "where the table says confirmed.",
             *why,
             "Footprint delta is measured on the in-process B3i schedule, one run per engine, with "
             "the configuration of its row."]  # fmt: skip
    missing = [labels[cfg] for cfg, _, _ in ROWS if not verdicts[cfg]]
    if missing:
        notes.append("Not in these results: " + "; ".join(missing) + ".")
    cfgs = tuple(f"{kind}-{cfg}" for cfg, _, _ in ROWS for kind in ("search", "confirm"))
    shown = {f"b3/{n}": p for n, p in b3.items() if n.startswith(cfgs)}
    shown |= {f"b3i/{n}": p for n, p in b3i.items()}
    notes += [f"Flag: {line}." for line in fl.run_flags(shown)]
    return [fl.write_table(out, "T4_decomposition", "T4 Decomposition on the B3 workload", body,
                           fl.provisional([*b3.values(), *b3i.values()]), notes)]  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
