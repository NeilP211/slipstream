"""Lid, sleep and wait accounting of the quiet passes (pure Python, runs on Linux)."""

import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import conditions as co  # noqa: E402

LOG = """# header line
2026-12-23 23:46:27 -0500 Notification Display is turned on
2026-12-23 23:48:47 -0500 Sleep Entering DarkWake state due to 'Clamshell Sleep':TCPKeepAlive=active
2026-12-23 23:48:47 -0500 Notification Display is turned off
2026-12-24 08:12:58 -0500 Sleep Entering Sleep state due to 'Clamshell Sleep':TCPKeepAlive=active
2026-12-24 10:12:48 -0500 Notification Display is turned on
2026-12-24 10:12:48 -0500 Wake Wake from Deep Idle [CDNVA] : due to MTP.DOCK.CHANNELS
2026-12-24 11:03:53 -0500 Notification Display is turned off
"""


def ts(s: str) -> float:
    return datetime.fromisoformat(s + "-05:00").timestamp()


def point(start: str, end: str, polls: int = 0, **result) -> dict:
    env = {"start": {"time_unix": ts(start)}, "end": {"time_unix": ts(end)}}
    return {"environment": env, "quiet_gate": {"polls": polls, "waited_s": 30.0 * polls},
            "result": result}  # fmt: skip


def test_lid_and_display_spans_and_sleeps():
    ev = co.parse_events(LOG)
    assert len(ev) == 7
    assert co.lid_closed_spans(ev) == [(ts("2026-12-23T23:48:47"), ts("2026-12-24T10:12:48"))]
    assert co.display_on_spans(ev) == [
        (ts("2026-12-23T23:46:27"), ts("2026-12-23T23:48:47")),
        (ts("2026-12-24T10:12:48"), ts("2026-12-24T11:03:53"))]  # fmt: skip
    # DarkWake with the lid closed is not sleep: the processes keep running.
    assert co.sleeps(ev, ts("2026-12-23T23:00:00"), ts("2026-12-24T00:18:00")) == 0
    assert co.sleeps(ev, ts("2026-12-23T23:00:00"), ts("2026-12-24T09:00:00")) == 1


def test_overlap_seconds():
    assert co.overlap([(10, 20), (30, 40)], 15, 35) == 10
    assert co.overlap([(10, 20)], 20, 30) == 0


def test_pass_summary_counts_waits_and_wall_time():
    pts = {"b1/x-rep0": point("2026-12-23T10:00:00", "2026-12-23T11:00:00"),
           "b7/y": point("2026-12-23T11:02:00", "2026-12-23T12:30:30", polls=4),
           "b2/z": point("2026-12-24T10:00:00", "2026-12-24T10:01:00", polls=1)}  # fmt: skip
    p = co.pass_summary(pts, "headline")
    assert (p["points"], p["points_that_waited"], p["waits"]) == (2, 1, 4)
    assert (p["wall_h"], p["wall_min"]) == (2, 30)
    assert p["waited_min"] == 2.0


def test_lid_closed_points_name_the_repetitions_with_the_lid_open():
    ev = co.parse_events(LOG)
    pts = {"b1/a-rep0": point("2026-12-23T22:00:00", "2026-12-23T22:10:00"),
           "b1/a-rep1": point("2026-12-23T23:58:00", "2026-12-23T23:59:00"),
           "b3i/m": point("2026-12-23T23:40:00", "2026-12-23T23:50:00")}  # fmt: skip
    rows = {r["point"]: r for r in co.lid_closed_points(pts, co.lid_closed_spans(ev))}
    assert set(rows) == {"b1/a-rep1", "b3i/m"}
    assert rows["b1/a-rep1"]["lid_open_repetitions"] == ["b1/a-rep0"]
    assert rows["b3i/m"]["lid_open_repetitions"] == []
    assert rows["b3i/m"]["lid_closed_s"] == 73


def test_paired_requests_uses_only_requests_after_the_cut():
    def rec(i, sched, ttft, tpot):
        return {"i": i, "scheduled_s": sched, "e2e_s": 1.0, "ttft_s": ttft, "tpot_s": tpot,
                "prompt_tokens": 5, "output_tokens": 3}  # fmt: skip

    ref = [rec(i, 10.0 * i, 1.0, 0.1) for i in range(6)]
    run = [rec(i, 10.0 * i, 9.0 if i < 3 else 2.0, 0.1) for i in range(6)]
    r = co.paired_requests(run, ref, cut=30.0)
    assert (r["requests"], r["ttft_ratio_median"], r["tpot_ratio_median"]) == (3, 2.0, 1.0)
    ref[4]["scheduled_s"] += 1
    try:
        co.paired_requests(run, ref, cut=30.0)
    except ValueError as e:
        assert "schedule" in str(e)
    else:
        raise AssertionError("different schedules must not be paired")


def test_the_same_shape_check_lists_what_else_differs():
    doc = json.loads((ROOT / "results" / "quiet" / "conditions.json").read_text())
    diff = doc["same_shape"]["differs_in"]
    assert diff["timed_decode_gaps"] == [59, 123] and diff["prefix_cache"] == ["none", "lru"]
    assert all(a != b for a, b in diff.values())


def test_committed_conditions_match_the_committed_points():
    """The committed file is what the script writes from the committed points."""
    results = ROOT / "results" / "quiet"
    doc = json.loads((results / "conditions.json").read_text())
    assert co.build(results) == doc
