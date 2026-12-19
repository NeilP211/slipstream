"""Oracle O12: the open-loop load client against the scripted mock server.

Gates (section 6): measured TTFT within 5 ms of the injected value; send times within 5 ms of
the schedule while responses are slow (no coordinated omission), checked both at the client
and at the server's arrival log; failed and timed-out requests stay in the denominator and
count as SLO misses. The mock runs in a subprocess; both sides read `time.perf_counter`, a
system-wide monotonic clock on macOS and Linux. Runs on Linux CI (no MLX)."""

import asyncio
import json
import math
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

LOAD = Path(__file__).resolve().parents[2] / "bench" / "load"
sys.path.insert(0, str(LOAD))
import client  # noqa: E402

TOL = 0.005
ATTEMPTS = 3


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Mock:
    def __init__(self, *flags: str):
        self.port = _free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        cmd = [sys.executable, str(LOAD / "mock_server.py"), "--port", str(self.port), *flags]
        self.proc = subprocess.Popen(cmd)
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            try:
                if httpx.get(self.url + "/health", timeout=1).status_code == 200:
                    return
            except httpx.HTTPError:
                time.sleep(0.05)
        self.stop()
        raise RuntimeError("mock server did not start")

    def log(self) -> dict[int, dict]:
        return {e["i"]: e for e in httpx.get(self.url + "/log", timeout=5).json()}

    def stop(self):
        self.proc.kill()  # a hanging request would hold a graceful shutdown open
        self.proc.wait(timeout=10)


def _requests(n: int, max_tokens: int) -> list[dict]:
    return [{"prompt": f"p{k}", "max_tokens": max_tokens} for k in range(n)]


def _run(mock: Mock, reqs, schedule, **kw):
    return asyncio.run(client.run_open_loop(mock.url, reqs, schedule, "mock", **kw))


@pytest.fixture
def report_line(report):
    return report


def _gate(scenario, report_line, attempts: int = ATTEMPTS):
    """Run a timing scenario until one run meets its gates, at most `attempts` times, and
    report every run. The machine is shared with other builds, so one run can be disturbed;
    a client fault (sending in a closed loop, a capped connection pool) misses the gates of
    every run, by the length of a response (seconds), not by milliseconds."""
    for k in range(attempts):
        ok, line = scenario()
        report_line(f"{line} (run {k + 1} of at most {attempts}: {'pass' if ok else 'miss'})")
        if ok:
            return
    pytest.fail(f"timing gates missed in {attempts} runs; last: {line}")


def _ttft_scenario():
    injected = [0.05, 0.15, 0.3]
    mock = Mock("--ttft", ",".join(map(str, injected)), "--tpot", "0.005")
    try:
        recs, _ = _run(mock, _requests(30, 4), client.poisson_schedule(30, 20.0, seed=7))
        log = mock.log()
    finally:
        mock.stop()
    errs, mock_errs = [], []
    for r in recs:
        assert r["ok"], r["error"]
        assert r["output_tokens"] == 4 and r["output_tokens_source"] == "usage"
        assert r["chunks"] == 4 and r["finish_reason"] == "length"
        errs.append(r["ttft_s"] - injected[r["i"] % 3])
        e = log[r["i"]]  # the server wrote its first chunk the injected delay after arrival
        mock_errs.append(e["first"] - e["recv"] - injected[r["i"] % 3])
    worst = max(abs(x) for x in errs)
    tpot_worst = max(abs(r["tpot_s"] - 0.005) for r in recs)
    line = (f"O12 ttft: 30 requests, |measured - injected| max {worst * 1e3:.2f} ms, mean "
            f"{sum(errs) / len(errs) * 1e3:.2f} ms (gate 5 ms); mock timer error max "
            f"{max(mock_errs) * 1e3:.2f} ms; |tpot - 5 ms| max {tpot_worst * 1e3:.2f} ms")
    return worst <= TOL and tpot_worst <= TOL, line  # fmt: skip


def test_ttft_matches_the_injected_delay(report_line):
    _gate(_ttft_scenario, report_line)


def _send_scenario():
    # 150 requests at 100 req/s, each takes about 2 s: up to about 150 in flight, more than
    # httpx's default pool of 100 connections.
    mock = Mock("--ttft", "2.0", "--tpot", "0.01")
    n = 150
    schedule = client.poisson_schedule(n, 100.0, seed=3)
    try:
        recs, t0 = _run(mock, _requests(n, 3), schedule)
        log = mock.log()
    finally:
        mock.stop()
    assert all(r["ok"] for r in recs), [r["error"] for r in recs if not r["ok"]][:3]
    lags = [r["send_lag_s"] for r in recs]
    # server side: arrival time minus scheduled time, both on the perf_counter clock
    recv = [log[r["i"]]["recv"] for r in recs]
    server_lags = [rv - t0 - s for rv, s in zip(recv, schedule, strict=True)]
    assert all(rv >= t0 + r["send_s"] for rv, r in zip(recv, recs, strict=True))
    assert min(lags) >= -0.001
    in_flight = max(sum(1 for r in recs if r["send_s"] <= x["send_s"] < r["send_s"] + r["e2e_s"])
                    for x in recs)  # fmt: skip
    assert in_flight > 100
    line = (f"O12 send: {n} requests, peak in flight {in_flight}, client send lag max "
            f"{max(lags) * 1e3:.2f} ms, server arrival minus schedule max "
            f"{max(server_lags) * 1e3:.2f} ms (gate 5 ms)")  # fmt: skip
    return max(lags) <= TOL and max(server_lags) <= TOL, line


def test_send_times_hold_the_schedule_while_responses_are_slow(report_line):
    _gate(_send_scenario, report_line)


def test_failures_and_timeouts_stay_in_the_denominator(report_line):
    mock = Mock("--ttft", "0.01", "--tpot", "0.001", "--fail-every", "5", "--hang-every", "7")
    n = 20
    try:
        recs, _ = _run(mock, _requests(n, 2), client.poisson_schedule(n, 40.0, seed=1),
                       timeout=0.5)  # fmt: skip
    finally:
        mock.stop()
    failed = {r["i"] for r in recs if r["error"] and r["error"].startswith("HTTP 500")}
    timed_out = {r["i"] for r in recs if r["error"] and r["error"].startswith("timeout")}
    assert failed == {4, 9, 14, 19}
    assert timed_out == {6, 13}
    s = client.summarize(recs)
    report_line(f"O12 failures: {s['requests']} requests, {s['successes']} ok, errors "
                f"{s['errors']}, p99 ttft {s['ttft_s']['p99']}, misses {s['ttft_misses']}")
    assert s["requests"] == 20 and s["successes"] == 14 and s["failures"] == 6
    assert s["errors"]["timeout"] == 2 and sum(s["errors"].values()) == 6
    assert s["ttft_misses"] == 6
    # every success is far under 1 s, yet 6 misses out of 20 fail the p99 and p90 at every level
    assert all(r["ttft_s"] < 0.2 for r in recs if r["ok"])
    assert s["ttft_s"]["p99"] is None and s["ttft_s"]["p90"] is None
    assert s["ttft_s"]["p50"] is not None
    assert all(not lvl["pass"] for lvl in s["slo"])
    assert all(lvl["within_ttft_fraction"] == pytest.approx(14 / 20) for lvl in s["slo"])


def test_poisson_schedule_is_seeded_and_has_the_rate():
    a = client.poisson_schedule(20001, 5.0, seed=2)
    assert a == client.poisson_schedule(20001, 5.0, seed=2) and a[0] == 0.0
    assert a != client.poisson_schedule(20001, 5.0, seed=1)
    assert all(y >= x for x, y in zip(a, a[1:], strict=False))
    assert 20000 / a[-1] == pytest.approx(5.0, rel=0.03)


def test_percentile_counts_misses_as_infinite():
    xs = [0.1] * 98 + [math.inf] * 2
    assert client.percentile(xs, 98) == 0.1
    assert math.isinf(client.percentile(xs, 99))
    assert client.percentile([], 50) is None
    assert client.percentile([3.0, 1.0, 2.0], 50) == 2.0


def test_parse_sse_line():
    assert client.parse_sse_line("data: [DONE]") == "[DONE]"
    assert client.parse_sse_line(": keepalive") is None
    assert client.parse_sse_line("") is None
    msg = client.parse_sse_line('data: {"choices": [{"text": "hi"}]}')
    assert msg == {"choices": [{"text": "hi"}]}


def test_request_body_is_greedy_streaming_without_seed():
    body = client.request_body({"prompt": "x", "max_tokens": 5}, "m", True, {"logit_bias": {}})
    assert body["temperature"] == 0.0 and body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["ignore_eos"] is True and "seed" not in body and body["logit_bias"] == {}
    assert "ignore_eos" not in client.request_body({"prompt": "x", "max_tokens": 5}, "m", False, {})


def test_summary_json_round_trips():
    rec = client.new_record(0, 0.0, {"prompt": "x", "max_tokens": 1})
    rec.update(ok=True, ttft_s=0.1, send_s=0.0, send_lag_s=0.0, e2e_s=0.2, output_tokens=1)
    json.dumps(client.summarize([rec]), allow_nan=False)
