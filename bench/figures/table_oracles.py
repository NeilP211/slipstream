"""T1: oracle table, O1 to O11: what each checks, its gate, and the result of its tests.

    uv run python bench/figures/table_oracles.py --results results/provisional --out DIR

Reads `<results>/pytest_report.json`, written by the full suite run with
`uv run pytest -q tests --report-json <results>/pytest_report.json`. An oracle passes when every
one of its tests that ran passed; its measured values are the report lines its tests printed.
"""

from __future__ import annotations

import json
from pathlib import Path

import figlib as fl

# Oracle -> (what it checks, gate, nodeid prefixes of its tests). Gates as in the design table.
ORACLES = {
    "O1": ("Logits equal mlx-lm, teacher forced", "fp32 max abs logit diff <= 2e-3; bf16 "
           "d <= 2n (n: mlx-lm noise floor), tau = 2d", ["tests/metal/test_logits_oracle.py::"
                                                         "test_o1"]),
    "O2": ("Paged equals contiguous", "fp32 logits within 1e-3, tau 2e-3",
           ["tests/metal/test_paged_vs_contiguous.py::test_o2"]),
    "O3": ("Batched equals unbatched", "same as O2",
           ["tests/metal/test_batched_vs_unbatched.py::test_o3"]),
    "O4": ("Prefix-cached equals uncached", "same as O2; cached_tokens > 0",
           ["tests/metal/test_prefix_cached.py::test_o4"]),
    "O5": ("Speculative greedy equals plain greedy", "identical up to the first near-tie; at "
           "least 12 of 16 prompts match all 96 tokens",
           ["tests/metal/test_spec_greedy.py::test_o5"]),
    "O6": ("Speculative sampling preserves the target", "(a) right rule p > 0.001, wrong rules "
           "p < 1e-6; (b) identity to 1e-5; (c) p > 0.001 and negative control p < 1e-6",
           ["tests/core/test_specmath.py::test_o6a", "tests/metal/test_spec_accept_math.py",
            "tests/metal/test_spec_distribution.py"]),
    "O7": ("Kernel equals SDPA", "fp32 <= 1e-5; half: fp32 pre-cast <= 1e-4, cast within 2 ulp",
           ["tests/metal/test_kernel_vs_sdpa.py::test_o7"]),
    "O8": ("Allocator properties", "invariants after every step, naive reference; 4 of 4 mutants",
           ["tests/core/test_blocks_stateful.py", "tests/core/test_mutants.py"]),
    "O9": ("Scheduler simulation", "zero integrity violations, all finish, equal to the toy LM "
           "alone; mutants caught", ["tests/core/test_scheduler_sim.py::test_o9",
                                     "tests/core/test_spec_sim.py::test_o9"]),
    "O10": ("Pool stays in place", "median step-time ratio <= 1.5; peak minus active <= 64 MB",
            ["tests/metal/test_pool_inplace.py::test_o10"]),
    "O11": ("Server conformance", "pass", ["tests/metal/test_server.py"]),
}  # fmt: skip
MAX_LINES = 2


def summarize(tests: list[dict], prefixes: list[str]) -> dict:
    sel = [t for t in tests if any(t["nodeid"].startswith(p) for p in prefixes)]
    n = {k: sum(1 for t in sel if t["outcome"] == k) for k in ("passed", "failed", "skipped")}
    if n["failed"]:
        result = "fail"
    elif n["passed"]:
        result = "pass"
    else:
        result = "not run"
    lines = [line for t in sel for line in t.get("lines", [])]
    return {**n, "result": result, "lines": lines}


def make(results: Path, out: Path) -> list[Path]:
    path = results / "pytest_report.json"
    rep = json.loads(path.read_text()) if path.exists() else None
    tests = rep["tests"] if rep else []
    rows = []
    for oid, (what, gate, prefixes) in ORACLES.items():
        s = summarize(tests, prefixes)
        shown = "; ".join(s["lines"][:MAX_LINES]).replace("|", "/")
        if len(s["lines"]) > MAX_LINES:
            shown += f" (+{len(s['lines']) - MAX_LINES} more lines)"
        ran = f"{s['passed']}/{s['passed'] + s['failed']}"
        if s["skipped"]:
            ran += f" ({s['skipped']} skipped)"
        rows.append([oid, what, gate, ran, s["result"], shown or "n/a"])
    notes = []
    if rep:
        c = rep["counts"]
        notes.append(f"Suite run of {rep['date']} (`pytest {' '.join(rep['args'])}`): "
                     f"{c.get('passed', 0)} passed, {c.get('failed', 0)} failed, "
                     f"{c.get('skipped', 0)} skipped.")  # fmt: skip
    else:
        notes.append(f"No {path.name} in {results}: every oracle shows not run.")
    notes.append("Tests passed counts tests that ran (passed over passed plus failed); skipped "
                 "tests are slow-marked or need weights that were absent.")  # fmt: skip
    body = fl.md_table(["Oracle", "Checks", "Gate", "Tests passed", "Result", "Measured"], rows)
    # Stamped like the results it sits beside; a missing report is never presented as final.
    is_prov = rep is None or fl.provisional(fl.all_points(results).values())
    return [fl.write_table(out, "T1_oracles", "T1 Oracles", body, is_prov, notes)]


if __name__ == "__main__":
    fl.cli(make, __doc__)
