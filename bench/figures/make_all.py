"""Write every figure (F1 to F6, PDF and PNG) and table (T1 to T5, markdown) for a result set.

    uv run python bench/figures/make_all.py --results results/provisional --out .scratch/figs
    uv run python bench/figures/make_all.py --results results/quiet --only F1,T4 --out docs/figures

Each item is stamped PROVISIONAL unless every result point it reads has `provisional: false`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import fig_load
import fig_memory
import fig_paged_attn
import fig_prefix
import fig_spec
import fig_throughput
import figlib as fl
import table_ablation
import table_decomposition
import table_env
import table_oracles
import table_ttft

ITEMS = {
    "F1": fig_throughput, "F2": fig_paged_attn, "F3": fig_load, "F4": fig_prefix,
    "F5": fig_spec, "F6": fig_memory, "T1": table_oracles, "T2": table_ablation,
    "T3": table_env, "T4": table_decomposition, "T5": table_ttft,
}  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=fl.ROOT / "results" / "provisional")
    ap.add_argument("--out", type=Path, default=fl.ROOT / ".scratch" / "figs")
    ap.add_argument("--only", default=",".join(ITEMS), help="comma list, e.g. F1,F3,T4")
    a = ap.parse_args()
    names = [n.strip().upper() for n in a.only.split(",") if n.strip()]
    unknown = [n for n in names if n not in ITEMS]
    if unknown:
        ap.error(f"unknown items: {unknown}; choose from {list(ITEMS)}")
    written = []
    for n in names:
        paths = ITEMS[n].make(a.results, a.out)
        written += paths
        print(f"{n}: " + ", ".join(str(p) for p in paths))
    print(f"make_all: {len(names)} items, {len(written)} files under {a.out}")


if __name__ == "__main__":
    main()
