"""Process memory sampler: physical footprint of a process by pid, polled at 5 Hz.

One method for every engine (slipstream, mlx_lm.server, llama-server, mlx-lm in process): the
kernel's `ri_phys_footprint` from `proc_pid_rusage` (libproc, RUSAGE_INFO_V4), the number
Activity Monitor shows as "Memory". It counts Metal buffers, which resident size does not (the
self-test prints both for an MLX helper), and compressed and swapped pages of the process. It
does not count clean file-backed pages, such as memory-mapped weights that were never written.

    s = Sampler(pid).start()
    ...                       # load the model
    s.mark("loaded")
    ...                       # run the workload
    s.stop()
    s.summary(base="loaded")  # peak, last, and peak minus the footprint at the "loaded" mark

    uv run python bench/mem.py --selftest     # check the sampler against helpers of known size
    uv run python bench/mem.py --pid 1234     # print one reading

The self-test starts helper processes that allocate and touch 512 MB (a Python bytearray, and an
MLX array when MLX is installed), takes the footprint after their imports as the base, and
requires the sampled peak minus the base to be within 10% of 512 MB. macOS only.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import threading
import time

MIB = 2**20
RUSAGE_INFO_V4 = 4
_U64_FIELDS = (
    "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
    "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime",
    "child_user_time", "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups",
    "child_pageins", "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten",
    "cpu_time_qos_default", "cpu_time_qos_maintenance", "cpu_time_qos_background",
    "cpu_time_qos_utility", "cpu_time_qos_legacy", "cpu_time_qos_user_initiated",
    "cpu_time_qos_user_interactive", "billed_system_time", "serviced_system_time",
    "logical_writes", "lifetime_max_phys_footprint", "instructions", "cycles", "billed_energy",
    "serviced_energy", "interval_max_phys_footprint", "runnable_time",
)  # fmt: skip


class _RUsageInfoV4(ctypes.Structure):
    """`struct rusage_info_v4` from <sys/resource.h>."""

    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in _U64_FIELDS]


_libproc = None


def _rusage(pid: int) -> _RUsageInfoV4:
    """`proc_pid_rusage` of `pid`. Raises OSError if the process cannot be read (gone,
    another user's, or not macOS)."""
    global _libproc
    if sys.platform != "darwin":
        raise OSError("proc_pid_rusage needs macOS")
    if _libproc is None:
        _libproc = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    info = _RUsageInfoV4()
    if _libproc.proc_pid_rusage(int(pid), RUSAGE_INFO_V4, ctypes.byref(info)) != 0:
        err = ctypes.get_errno()
        raise OSError(err, f"proc_pid_rusage({pid}) failed")
    return info


def phys_footprint(pid: int) -> int:
    """Physical footprint of `pid` in bytes."""
    return int(_rusage(pid).phys_footprint)


def resident_size(pid: int) -> int:
    """Resident size of `pid` in bytes (shown by the self-test for comparison only)."""
    return int(_rusage(pid).resident_size)


def summarize(samples: list[tuple[float, int]], marks: dict[str, int], base: str | None) -> dict:
    """Peak, last and count of `(time, bytes)` samples; with `base`, also the peak minus the
    footprint recorded at that mark (the footprint delta of the benchmark plan)."""
    if not samples:
        return {"samples": 0, "peak_bytes": None, "last_bytes": None, "marks": dict(marks)}
    peak = max(b for _, b in samples)
    out = {
        "samples": len(samples),
        "duration_s": round(samples[-1][0] - samples[0][0], 3),
        "peak_bytes": peak,
        "last_bytes": samples[-1][1],
        "marks": dict(marks),
    }
    if base is not None:
        out["base"] = base
        out["peak_delta_bytes"] = peak - marks[base]
    return out


def within(measured: float, expected: float, rel: float) -> bool:
    return abs(measured - expected) <= rel * expected


class Sampler:
    """Polls `phys_footprint(pid)` from a background thread every 1 / hz seconds and keeps
    every sample. Stops by itself when the process can no longer be read."""

    def __init__(self, pid: int, hz: float = 5.0, read=phys_footprint):
        self.pid, self.hz, self._read = pid, hz, read
        self.samples: list[tuple[float, int]] = []
        self.marks: dict[str, int] = {}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _sample(self) -> int | None:
        try:
            b = self._read(self.pid)
        except OSError:
            return None
        self.samples.append((time.perf_counter(), b))
        return b

    def _run(self) -> None:
        period = 1.0 / self.hz
        nxt = time.perf_counter()
        while not self._stop.is_set():
            if self._sample() is None:
                return
            nxt += period
            self._stop.wait(max(0.0, nxt - time.perf_counter()))

    def start(self) -> Sampler:
        self._thread = threading.Thread(target=self._run, name=f"mem-{self.pid}", daemon=True)
        self._thread.start()
        return self

    def mark(self, label: str) -> int | None:
        """Take one sample now and remember it under `label`."""
        b = self._sample()
        if b is not None:
            self.marks[label] = b
        return b

    def stop(self) -> Sampler:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
        return self

    def summary(self, base: str | None = None) -> dict:
        return {"method": "proc_pid_rusage ri_phys_footprint", "hz": self.hz,
                **summarize(self.samples, self.marks, base)}  # fmt: skip


# self-test
_HELPERS = {
    "bytearray": (
        "import sys\n"
        "print('base', flush=True); sys.stdin.readline()\n"
        "b = bytearray({n})\n"
        "for i in range(0, len(b), 4096): b[i] = 1\n"
        "print('ready', flush=True); sys.stdin.readline()\n"
    ),
    "mlx": (
        "import sys, mlx.core as mx\n"
        "mx.eval(mx.zeros((4,)))\n"
        "print('base', flush=True); sys.stdin.readline()\n"
        "a = mx.ones(({n} // 4,), dtype=mx.float32); mx.eval(a)\n"
        "print('ready', flush=True); sys.stdin.readline()\n"
    ),
}


def _expect(proc: subprocess.Popen, word: str) -> None:
    line = proc.stdout.readline().strip()
    if line != word:
        raise RuntimeError(f"helper said {line!r}, expected {word!r}")


def run_helper(kind: str, nbytes: int, hz: float = 5.0, hold_s: float = 1.0) -> dict:
    """Start a helper, sample it at `hz` while it allocates and touches `nbytes`, and return the
    sampled peak minus its footprint after imports."""
    code = _HELPERS[kind].format(n=nbytes)
    proc = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True)  # fmt: skip
    s = Sampler(proc.pid, hz=hz).start()
    try:
        _expect(proc, "base")
        time.sleep(2.0 / hz)
        s.mark("base")
        rss0 = resident_size(proc.pid)
        proc.stdin.write("\n")
        proc.stdin.flush()
        _expect(proc, "ready")
        time.sleep(hold_s)
        s.mark("allocated")
        rss1 = resident_size(proc.pid)
    finally:
        s.stop()
        proc.stdin.write("\n")
        proc.stdin.flush()
        proc.wait(timeout=30)
    summ = s.summary(base="base")
    delta = summ["peak_delta_bytes"]
    return {"helper": kind, "expected_bytes": nbytes, "measured_delta_bytes": delta,
            "relative_error": round(delta / nbytes - 1.0, 4), "resident_delta_bytes": rss1 - rss0,
            "sampler": summ}  # fmt: skip


def selftest(mb: int = 512, rel: float = 0.10, kinds: tuple[str, ...] | None = None) -> dict:
    if kinds is None:
        try:
            import mlx.core  # noqa: F401

            kinds = ("bytearray", "mlx")
        except ImportError:
            kinds = ("bytearray",)
    results = [run_helper(k, mb * MIB) for k in kinds]
    for r in results:
        r["pass"] = within(r["measured_delta_bytes"], r["expected_bytes"], rel)
    return {"tolerance": rel, "results": results, "pass": all(r["pass"] for r in results)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="physical footprint sampler")
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--mb", type=int, default=512, help="self-test allocation size")
    p.add_argument("--pid", type=int)
    p.add_argument("--json", action="store_true", help="print the self-test result as JSON")
    args = p.parse_args(argv)
    if args.pid is not None:
        print(phys_footprint(args.pid))
        return 0
    if not args.selftest:
        p.error("give --selftest or --pid")
    res = selftest(args.mb)
    for r in res["results"]:
        ok = "pass" if r["pass"] else "FAIL"
        print(f"mem selftest {r['helper']}: expected {r['expected_bytes'] / MIB:.1f} MiB, "
              f"sampled peak minus base {r['measured_delta_bytes'] / MIB:.1f} MiB "
              f"({100 * r['relative_error']:+.2f}%, {r['sampler']['samples']} samples at "
              f"{r['sampler']['hz']:g} Hz; resident size grew "
              f"{r['resident_delta_bytes'] / MIB:.1f} MiB): {ok}")  # fmt: skip
    if args.json:
        print(json.dumps(res, indent=1))
    verdict = "pass" if res["pass"] else "FAIL"
    print(f"mem selftest: {verdict} (tolerance {100 * res['tolerance']:g}%)")
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
