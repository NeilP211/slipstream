"""Recompute what is derived from the committed measurements, without measuring anything.

    uv run python bench/recompute.py --results results/quiet

Rewrites the `result` of b3/verdict.json and b3i/verdict.json from the rate files next to them
(`bench/run.py` computes them the same way at the end of a pass). Their other fields still
describe the run that first wrote them. The rate files themselves are never changed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench", ROOT / "bench" / "load"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import run  # noqa: E402

VERDICTS = {"b3": run.pt_b3_verdict, "b3i": run.pt_b3i_verdict}


def open_store(results: Path) -> run.Store:
    return run.Store(results, "full" if (results / "full").is_dir() else "smoke")


def verdicts(store: run.Store) -> dict[str, dict]:
    """The point documents of both verdicts, recomputed. B3i reads the B3 one, so it is second."""
    out = {}
    for bench, fn in VERDICTS.items():
        p = run.Point(bench, "verdict")
        result, _ = fn(p, store, run.SIZES[store.size])
        out[bench] = {**store.read(p), "result": result, "recomputed_by": "bench/recompute.py"}
        store.write(p, out[bench])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "quiet")
    a = ap.parse_args()
    store = open_store(a.results)
    for bench, doc in verdicts(store).items():
        print(f"{bench}: {json.dumps(doc['result'].get('http_ratio') or doc['result']['ratios'])}")


if __name__ == "__main__":
    main()
