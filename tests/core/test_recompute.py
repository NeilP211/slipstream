"""What bench/recompute.py derives from rate files, and the committed files it wrote."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "bench", ROOT / "bench" / "load"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ratesearch as rs  # noqa: E402
import recompute as rc  # noqa: E402


def rec(i, lag=0.0, ttft=1.0, prompt=7):
    return {"i": i, "ok": True, "error": None, "scheduled_s": 2.0 * i, "send_lag_s": lag,
            "prompt_tokens": prompt, "output_tokens": 10, "max_tokens": 10, "ttft_s": ttft,
            "e2e_s": 3.0, "tpot_s": 0.05}  # fmt: skip


def doc(records):
    return {"rate": 0.5, "seed": 2, "valid": True, "warmup_requests": 0, "requests": len(records),
            "records": records, "verdict": rs.slo_verdict(records)}  # fmt: skip


def test_the_clock_of_a_stored_rate_starts_at_its_first_timed_request():
    r = rc.rate_summary(doc([rec(i) for i in range(10, 20)]), http=True)
    # sent from second 20 to 38, the last one ends at 41
    assert r["duration_s"] == pytest.approx(21.0)
    assert r["output_token_throughput"] == pytest.approx(100 / 21)


def test_latency_from_the_schedule_adds_the_send_lag():
    r = rc.rate_summary(doc([rec(i, lag=0.9 if i == 3 else 0.002, ttft=1.5) for i in range(20)]),
                        http=True)  # fmt: skip
    assert r["p99_ttft_s"] == 1.5 and r["pass"]["2.0"]
    assert r["p99_ttft_from_schedule_s"] == pytest.approx(2.4)
    assert not r["pass_from_schedule"]["2.0"]
    assert r["send_lag_ms"] == {"p50": 2.0, "p99": 900.0, "max": 900.0, "over_5ms": 1}


def test_prompt_counts_are_compared_across_engines():
    a = [doc([rec(i) for i in range(5)])]
    same = rc.prompt_counts({"slipstream": a, "llama-server": [doc([rec(i) for i in range(5)])]})
    assert same["compared"] == 5 and same["largest_difference"] == 0
    off = rc.prompt_counts({"slipstream": a, "llama-server": [doc([rec(i, prompt=9)
                                                                   for i in range(5)])]})
    assert off["largest_difference"] == 2


def test_committed_derived_numbers_match_the_committed_rate_files():
    results = ROOT / "results" / "quiet"
    got = json.loads(json.dumps(rc.derive(rc.open_store(results))))
    assert got == json.loads((results / "derived.json").read_text())
