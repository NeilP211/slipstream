"""bench/ratesearch.py: the bracketed rate search, the confirmation rule and ratio intervals,
checked against synthetic engines whose SLO knee is known exactly. No MLX, runs on Linux."""

import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "load"))
import ratesearch as rs  # noqa: E402


class QueueEngine:
    """A synthetic engine: at offered rate r below capacity `cap`, every request waits
    base * (1 + r / (cap - r)) seconds for its first token (an M/M/1-like wait), so the p99 is
    that value and the SLO knee for level L sits at r = cap * (1 - base / L) exactly. Above
    `cap` requests time out. Time per output token is a constant 30 ms."""

    def __init__(self, cap: float, base: float = 0.2, n: int = 50):
        self.cap, self.base, self.n = cap, base, n
        self.calls: list[float] = []

    def knee(self, level: float) -> float:
        return self.cap * (1 - self.base / level)

    def records(self, rate: float, jitter_seed: int | None = None) -> list[dict]:
        self.calls.append(rate)
        if rate >= self.cap:
            return [{"ok": False, "ttft_s": None, "tpot_s": None}] * self.n
        ttft = self.base * (1 + rate / (self.cap - rate))
        recs = [{"ok": True, "ttft_s": ttft, "tpot_s": 0.03} for _ in range(self.n)]
        if jitter_seed is not None:  # a lower-tail jitter that leaves the p99 alone
            rng = np.random.default_rng(jitter_seed)
            for r in recs[: self.n // 2]:
                r["ttft_s"] = ttft * float(rng.uniform(0.2, 1.0))
        return recs

    def measure(self, rate: float) -> dict:
        return rs.slo_verdict(self.records(rate))


@pytest.mark.parametrize("cap", [0.37, 0.9, 1.0, 2.6, 5.3, 7.77, 12.0, 31.0, 47.5])
def test_bracket_contains_the_knee_and_is_at_most_10_percent_wide(cap):
    eng = QueueEngine(cap)
    res = rs.search(eng.measure, rs.SearchConfig())
    for lvl in rs.LEVELS_S:
        b = res["brackets"][str(lvl)]
        knee = eng.knee(lvl)
        if knee < 0.25:  # below the first grid rate: the search reports no passing rate
            assert b["r_pass"] is None and b["r_fail"] == 0.25
            continue
        assert b["r_pass"] <= knee < b["r_fail"], (lvl, knee, b)
        assert b["width"] <= 0.10, b
        assert b["r_fail"] / b["r_pass"] - 1 == pytest.approx(b["width"])


def test_bracket_property_over_many_random_knees():
    rng = np.random.default_rng(7)
    widths = []
    for cap in rng.uniform(0.6, 60.0, size=200):
        eng = QueueEngine(float(cap))
        b = rs.search(eng.measure)["brackets"]["2.0"]
        assert b["r_pass"] <= eng.knee(2.0) < b["r_fail"]
        widths.append(b["width"])
    assert max(widths) <= 0.10
    # geometric bisection: three halvings of a 2x step give 2 ** (1 / 8) - 1 = 9.05%
    assert max(widths) == pytest.approx(2 ** (1 / 8) - 1, abs=2e-3)


def test_each_rate_is_measured_once_and_the_grid_stops_when_every_level_fails():
    eng = QueueEngine(5.3)
    res = rs.search(eng.measure)
    assert len(eng.calls) == len(set(eng.calls))
    assert res["grid"] == [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]  # 8 is past the capacity
    # 6 grid rates plus at most 3 bisections per level
    assert len(eng.calls) <= 6 + 3 * len(rs.LEVELS_S)
    assert res["measured_order"] == eng.calls


def test_edges_fail_at_the_first_rate_and_pass_up_to_the_cap():
    low = rs.search(QueueEngine(0.2).measure)
    for b in low["brackets"].values():
        assert b == {"r_pass": None, "r_fail": 0.25, "width": None}
    high = rs.search(QueueEngine(1000.0).measure, rs.SearchConfig(max_rate=8.0))
    assert high["grid"] == [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
    for b in high["brackets"].values():
        assert b["r_pass"] == 8.0 and b["r_fail"] is None


def test_coarse_pass_is_the_last_grid_pass_before_the_first_fail():
    eng = QueueEngine(5.3)
    res = rs.search(eng.measure)
    assert rs.coarse_pass(res, 2.0) == 4.0  # knee 4.77 lies between grid rates 4 and 8
    assert rs.coarse_pass(rs.search(QueueEngine(0.2).measure), 2.0) is None


def test_slo_verdict_counts_failures_as_misses_and_checks_tpot():
    ok = [{"ok": True, "ttft_s": 0.5, "tpot_s": 0.02}] * 99
    v = rs.slo_verdict(ok + [{"ok": False, "ttft_s": None, "tpot_s": None}])
    assert v["p99_ttft_s"] == 0.5 and v["pass"] == {"1.0": True, "2.0": True, "4.0": True}
    v = rs.slo_verdict(ok + [{"ok": False, "ttft_s": None, "tpot_s": None}] * 2)
    assert v["p99_ttft_s"] is None and not any(v["pass"].values())
    slow = [{"ok": True, "ttft_s": 0.5, "tpot_s": 0.2}] * 10
    assert not any(rs.slo_verdict(slow)["pass"].values())


def test_slo_verdict_agrees_with_the_load_client_summary():
    import client

    rng = np.random.default_rng(3)
    for _ in range(20):
        recs = []
        for k in range(int(rng.integers(5, 300))):
            ok = bool(rng.random() > 0.02)
            recs.append({"i": k, "ok": ok, "error": None if ok else "x",
                         "ttft_s": float(rng.exponential(1.5)) if ok else None,
                         "tpot_s": float(rng.uniform(0.01, 0.12)) if ok else None,
                         "send_lag_s": 0.0, "send_s": 0.0, "e2e_s": 1.0, "scheduled_s": 0.0,
                         "output_tokens": 10})  # fmt: skip
        mine = rs.slo_verdict(recs)
        theirs = {str(s["ttft_s"]): s["pass"] for s in client.summarize(recs)["slo"]}
        assert mine["pass"] == theirs


def test_confirmation_needs_the_pooled_p99_and_two_of_three_repetitions():
    good = [{"ok": True, "ttft_s": 1.0, "tpot_s": 0.03}] * 100
    bad = [{"ok": True, "ttft_s": 1.0, "tpot_s": 0.03}] * 97 + [
        {"ok": True, "ttft_s": 3.0, "tpot_s": 0.03}
    ] * 3
    # one bad repetition out of three: 2 of 3 pass alone, pooled p99 (3 of 300 slow) passes
    c = rs.confirm_rate([good, bad, good], levels=(2.0,))
    assert c["need_alone"] == 2 and c["pass"]["2.0"]
    # two bad repetitions: only 1 of 3 passes alone
    c = rs.confirm_rate([good, bad, bad], levels=(2.0,))
    assert not c["pass"]["2.0"]
    # pooled p99 fails even though 2 of 3 pass alone: 4 slow requests out of 300
    worse = [{"ok": True, "ttft_s": 1.0, "tpot_s": 0.03}] * 95 + [
        {"ok": True, "ttft_s": 3.0, "tpot_s": 0.03}
    ] * 5
    c = rs.confirm_rate([good, good, worse], levels=(2.0,))
    assert c["alone"] == [{"2.0": True}, {"2.0": True}, {"2.0": False}]
    assert not c["pass"]["2.0"]
    assert rs.majority(3) == 2 and rs.majority(1) == 1


def test_sustained_interval_and_confirmation_flags():
    b = {"r_pass": 4.0, "r_fail": 4.36, "width": 0.09}
    yes, no = {"pass": {"2.0": True}}, {"pass": {"2.0": False}}
    keys = ("r_pass", "r_fail", "confirm_pass_rate_passed", "confirm_fail_rate_failed")
    assert [rs.sustained(b, yes, no, 2.0)[k] for k in keys] == [4.0, 4.36, True, True]
    assert [rs.sustained(b, no, yes, 2.0)[k] for k in keys] == [4.0, 4.36, False, False]
    assert [rs.sustained(b, None, no, 2.0)[k] for k in keys] == [4.0, 4.36, None, True]


def test_ratio_interval_is_conservative_at_both_ends():
    a = {"r_pass": 6.0, "r_fail": 6.5}
    b = {"r_pass": 4.0, "r_fail": 4.4}
    lo, hi = rs.ratio_interval(a, b)
    assert lo == pytest.approx(6.0 / 4.4) and hi == pytest.approx(6.5 / 4.0)
    assert rs.ratio_interval(a, {"r_pass": None, "r_fail": 0.25}) == [24.0, None]


def test_abba_order():
    assert rs.abba(["a", "b"], 3) == [(0, "a"), (0, "b"), (1, "b"), (1, "a"), (2, "a"), (2, "b")]


def test_rate_keys_are_stable():
    assert rs.rate_key(math.sqrt(0.25 * 0.5)) == 0.3536
    assert rs.rate_key(4.0) == 4.0
