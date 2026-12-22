"""bench/run.py: resumable points, the status report, cached rate searches, the quiet gate and
the plan layout. A test-only benchmark (`fake`, run only when named in --only) stands in for
the real ones, so this runs on Linux without MLX, models or servers."""

import json
import os
import signal
import statistics
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import ratesearch as rs  # noqa: E402
import run  # noqa: E402

RUN = [sys.executable, str(ROOT / "bench" / "run.py")]


def _run(args, tmp_path, **env):
    e = {**os.environ, "SLIPSTREAM_FAKE_LOG": str(tmp_path / "log.txt"), **env}
    return subprocess.run(RUN + args, capture_output=True, text=True, env=e, cwd=ROOT)


def _log(tmp_path) -> list[str]:
    f = tmp_path / "log.txt"
    return f.read_text().split() if f.is_file() else []


def test_killed_run_resumes_and_skips_finished_points(tmp_path):
    out = tmp_path / "res"
    args = ["--smoke", "--only", "fake", "--out", str(out)]
    killed = _run(args, tmp_path, SLIPSTREAM_FAKE_KILL_AT="p2")
    assert killed.returncode == -signal.SIGKILL
    assert _log(tmp_path) == ["p0", "p1", "p2"]
    done = sorted(p.name for p in (out / "smoke" / "fake").glob("*.json"))
    assert done == ["p0.json", "p1.json"]  # the killed point left no file

    st = _run(["--status", "--out", str(out)], tmp_path)
    assert st.returncode == 1
    assert "smoke fake  2/5" in st.stdout and "missing smoke/fake/p2" in st.stdout
    assert st.stdout.strip().splitlines()[-1].startswith("incomplete")

    resumed = _run(args + ["--resume"], tmp_path)
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    assert _log(tmp_path) == ["p0", "p1", "p2", "p2", "p3", "p4"]  # p0, p1 not run again
    assert "skip fake/p0 (done)" in resumed.stdout and "skip fake/p1 (done)" in resumed.stdout

    st = _run(["--status", "--out", str(out)], tmp_path)
    assert st.returncode == 0 and st.stdout.strip().splitlines()[-1] == "complete"


def test_without_resume_every_point_runs_again_and_drops_its_rate_files(tmp_path):
    out = tmp_path / "res"
    args = ["--smoke", "--only", "fake", "--out", str(out)]
    assert _run(args, tmp_path).returncode == 0
    stale = out / "smoke" / "fake" / "p1" / "rate-1.json"
    stale.parent.mkdir()
    stale.write_text("{}")
    assert _run(args + ["--resume"], tmp_path).returncode == 0
    assert stale.is_file()  # --resume keeps per-rate files
    assert _run(args, tmp_path).returncode == 0
    assert not stale.exists()  # a fresh run measures again
    assert _log(tmp_path) == [f"p{k}" for k in range(5)] * 2


def test_point_json_carries_the_environment_block_and_provisional(tmp_path):
    out = tmp_path / "res"
    assert _run(["--smoke", "--only", "fake", "--out", str(out)], tmp_path).returncode == 0
    doc = json.loads((out / "smoke" / "fake" / "p3.json").read_text())
    assert doc["provisional"] is True and doc["complete"] is True
    for k in run.REQUIRED_KEYS:
        assert k in doc
    assert set(doc["environment"]) == {"static", "start", "end", "swap_growth_mb"}
    assert {"git_sha", "mlx", "mlx_lm", "macos", "chip", "ram_bytes"} <= set(
        doc["environment"]["static"])
    assert {"loadavg", "swap", "therm", "power"} <= set(doc["environment"]["start"])
    assert doc["result"] == {"value": 3}


def test_status_flags_a_point_without_the_environment_block(tmp_path):
    out = tmp_path / "res"
    assert _run(["--smoke", "--only", "fake", "--out", str(out)], tmp_path).returncode == 0
    f = out / "smoke" / "fake" / "p1.json"
    doc = json.loads(f.read_text())
    del doc["environment"]
    f.write_text(json.dumps(doc))
    st = _run(["--status", "--out", str(out)], tmp_path)
    assert st.returncode == 1 and "invalid smoke/fake/p1" in st.stdout


def test_unfinished_files_do_not_count_as_done(tmp_path):
    store = run.Store(tmp_path, "smoke")
    p = run.Point("fake", "p0")
    store.path(p).parent.mkdir(parents=True)
    store.path(p).write_text('{"provisional": true')  # truncated
    assert not store.done(p)
    store.path(p).write_text('{"provisional": true}')  # no "complete" flag
    assert not store.done(p)
    store.write(p, {"complete": True})
    assert store.done(p) and not list(store.path(p).parent.glob("*.tmp"))


class Interrupted(Exception):
    pass


def test_killed_rate_search_resumes_from_its_rate_files(tmp_path):
    from test_rate_search import QueueEngine

    full = rs.search(QueueEngine(5.3).measure)

    eng = QueueEngine(5.3)
    calls = []

    def measure(rate):
        if len(calls) == 4:
            raise Interrupted
        calls.append(rate)
        return {"verdict": eng.measure(rate), "rate": rate}

    m = run.cached_measure(lambda r: run.rate_file(tmp_path, r), measure)
    with pytest.raises(Interrupted):
        rs.search(m)
    assert len(list(tmp_path.glob("rate-*.json"))) == 4

    calls2 = []

    def measure2(rate):
        calls2.append(rate)
        return {"verdict": eng.measure(rate), "rate": rate}

    res = rs.search(run.cached_measure(lambda r: run.rate_file(tmp_path, r), measure2))
    assert not set(calls) & set(calls2)  # the four finished rates were read back
    assert len(calls) + len(calls2) == len(full["measured_order"])
    assert res["brackets"] == full["brackets"]


def test_quiet_gate_waits_for_a_low_load_and_no_thermal_limit():
    loads = iter([3.0, 0.8, 0.5])
    hot = iter([False, True, False])
    slept = []
    g = run.quiet_gate(loadavg=lambda: (next(loads), 0, 0), therm=lambda: next(hot),
                       sleep=slept.append, poll_s=30.0, log=lambda *_: None)
    assert g == {"load_at_start": 0.5, "max_load": run.QUIET_MAX_LOAD, "waited_s": 60.0,
                 "polls": 2}  # fmt: skip
    assert slept == [30.0, 30.0]


def test_quiet_gate_line_is_one_and_a_half_times_the_idle_median():
    lines = (ROOT / "results" / "idle_load_2026-12-22.txt").read_text().splitlines()
    load1 = [float(x.split()[2]) for x in lines if x.strip() and not x.startswith("#")]
    assert len(load1) == 45 and min(load1) > 1.0  # the original 1.0 line was never met idle
    assert statistics.median(load1) == 1.49
    assert run.QUIET_MAX_LOAD == round(1.5 * statistics.median(load1), 1) == 2.2


def test_plans_are_fixed_and_interleaved():
    b3 = [p.pid for p in run.plan("b3", "full")]
    cfgs = run.SIZES["full"]["b3"]
    assert b3[: len(cfgs)] == [f"search-{c}" for c in cfgs]
    confirms = b3[len(cfgs) : -1]
    assert len(confirms) == 3 * len(cfgs) and b3[-1] == "verdict"
    assert confirms[len(cfgs)] == f"confirm-{cfgs[-1]}-rep1"  # ABBA: rep 1 runs reversed
    b1 = [p.pid for p in run.plan("b1", "smoke")]
    assert len(b1) == 4 * 2 and b1[0] == "slipstream-kernel-uniform-rep0"
    for size in run.SIZES:
        for b in run.BENCHES:
            pids = [p.pid for p in run.plan(b, size)]
            assert len(pids) == len(set(pids)) and pids == [p.pid for p in run.plan(b, size)]
    assert run.split_cfg("slipstream-gather-tuned") == ("slipstream", "gather-tuned")
    assert run.split_cfg("mlx_lm.server-default") == ("mlx_lm.server", "default")


def test_tuning_winner_is_the_lowest_p99_that_meets_the_token_rate():
    def r(p99, tpot, k):
        return {"config": {"k": k}, "verdict": {"p99_ttft_s": p99, "mean_tpot_s": tpot}}

    res = [r(0.5, 0.2, 0), r(0.9, 0.05, 1), r(0.7, 0.06, 2), r(None, 0.01, 3)]
    assert run.pick_winner(res)["config"] == {"k": 2}
    assert run.pick_winner([r(None, 0.05, 0), r(3.0, 0.5, 1)])["config"] == {"k": 0}
