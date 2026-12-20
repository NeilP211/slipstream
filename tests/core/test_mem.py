"""bench/mem.py: sample summaries and the sampler loop with a scripted reader (runs on Linux),
plus one real footprint read and a small helper check on macOS."""

import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("bench_mem", ROOT / "bench" / "mem.py")
mem = importlib.util.module_from_spec(_spec)
sys.modules["bench_mem"] = mem
_spec.loader.exec_module(mem)

darwin = pytest.mark.skipif(sys.platform != "darwin", reason="proc_pid_rusage is macOS only")


def test_summarize_peak_last_and_delta_from_a_mark():
    samples = [(0.0, 100), (0.2, 350), (0.4, 900), (0.6, 400)]
    s = mem.summarize(samples, {"loaded": 300}, base="loaded")
    assert s["samples"] == 4
    assert s["peak_bytes"] == 900 and s["last_bytes"] == 400
    assert s["peak_delta_bytes"] == 600
    assert s["duration_s"] == pytest.approx(0.6)


def test_summarize_without_samples_or_base():
    assert mem.summarize([], {}, base=None)["peak_bytes"] is None
    assert "peak_delta_bytes" not in mem.summarize([(0.0, 5)], {}, base=None)


def test_within_is_a_relative_band():
    assert mem.within(560, 512, 0.10) and mem.within(461, 512, 0.10)
    assert not mem.within(564, 512, 0.10) and not mem.within(460, 512, 0.10)


def test_sampler_polls_marks_and_stops_when_the_process_is_gone():
    reads = iter([10, 20, 30, 40, 50])

    def read(pid):
        try:
            return next(reads)
        except StopIteration:
            raise OSError("gone") from None

    s = mem.Sampler(123, hz=200, read=read).start()
    deadline = time.time() + 5
    while s._thread.is_alive() and time.time() < deadline:
        time.sleep(0.01)
    assert not s._thread.is_alive()
    assert [b for _, b in s.samples] == [10, 20, 30, 40, 50]
    assert s.mark("after") is None and "after" not in s.marks
    summ = s.stop().summary()
    assert summ["peak_bytes"] == 50 and summ["hz"] == 200


def test_sampler_rate_is_close_to_hz():
    s = mem.Sampler(1, hz=50, read=lambda pid: 1).start()
    time.sleep(0.5)
    s.stop()
    assert 15 <= len(s.samples) <= 30


@darwin
def test_footprint_of_this_process_is_positive():
    assert mem.phys_footprint(os.getpid()) > 10 * mem.MIB


@darwin
def test_bytearray_helper_reads_within_ten_percent():
    r = mem.run_helper("bytearray", 128 * mem.MIB)
    print(f"mem helper 128 MiB: delta {r['measured_delta_bytes'] / mem.MIB:.1f} MiB")
    assert mem.within(r["measured_delta_bytes"], 128 * mem.MIB, 0.10)
