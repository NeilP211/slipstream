"""Verdict rule of the mlx_lm.server memory probe (bench/baselines/probe_prompt_cache.py)."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "bench", ROOT / "bench" / "baselines"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import probe_prompt_cache as probe  # noqa: E402


def arm(died: bool, frac: float, oom: bool | None = None) -> dict:
    return {"server_died": died, "metal_out_of_memory": died if oom is None else oom,
            "full_length_fraction": frac}  # fmt: skip


def test_the_verdict_says_what_two_runs_can_show():
    assert probe.verdict(arm(True, 0.2), arm(False, 1.0)) == probe.PREVENTED
    # a server that died of something else says nothing about its memory
    assert probe.verdict(arm(True, 0.2, oom=False), arm(False, 1.0)) == "failure not reproduced"
    assert probe.verdict(arm(True, 0.2), arm(True, 0.3)) == "not the prompt cache alone"
    assert probe.verdict(arm(False, 1.0), arm(False, 1.0)) == "failure not reproduced"
    # alive but below the 99% rule is not a clean pass, so nothing is concluded
    assert probe.verdict(arm(True, 0.2), arm(False, 0.9)) == "cause not determined"


def test_committed_probe_carries_the_verdict_of_its_arms():
    doc = json.loads((ROOT / "results/diagnostic/mlx_server_prompt_cache.json").read_text())
    assert doc["verdict"] == probe.verdict(doc["arms"]["default"], doc["arms"]["no_cache"])


def test_peaks_ignore_samples_before_the_cache_exists():
    rows = [{"active_bytes": 5, "entries": None, "prompt_cache_bytes": None},
            {"active_bytes": 9, "entries": 3, "prompt_cache_bytes": 2}]  # fmt: skip
    assert probe.peaks(rows) == {"active_bytes": 9, "entries": 3, "prompt_cache_bytes": 2}
