"""Figure and table helpers and the headline rules (pure Python, runs on Linux)."""

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "figures"))
import figlib as fl  # noqa: E402
import headline as hl  # noqa: E402


def test_size_dir_prefers_full(tmp_path):
    assert fl.size_dir(tmp_path) == tmp_path
    (tmp_path / "smoke").mkdir()
    assert fl.size_dir(tmp_path) == tmp_path / "smoke"
    (tmp_path / "full").mkdir()
    assert fl.size_dir(tmp_path) == tmp_path / "full"


def test_load_points_skips_rate_folders(tmp_path):
    d = tmp_path / "full" / "b3"
    (d / "search-x").mkdir(parents=True)
    (d / "search-x.json").write_text(json.dumps({"provisional": False}))
    (d / "search-x" / "rate-2.json").write_text(json.dumps({"rate": 2.0}))
    (d / "search-x" / "rate-1.json").write_text(json.dumps({"rate": 1.0}))
    assert list(fl.load_points(tmp_path, "b3")) == ["search-x"]
    assert [r["rate"] for r in fl.load_rates(tmp_path, "b3", "search-x")] == [1.0, 2.0]
    assert fl.load_points(tmp_path, "b9") == {}


def test_provisional_unless_every_point_says_false():
    assert fl.provisional([])
    assert fl.provisional([{"provisional": False}, {}])
    assert fl.provisional([{"provisional": True}])
    assert not fl.provisional([{"provisional": False}, {"provisional": False}])


def test_percentile_matches_the_load_client():
    xs = [5.0, 1.0, 3.0, 2.0, 4.0]
    assert fl.percentile(xs, 50) == 3.0
    assert fl.percentile(xs, 99) == 5.0
    assert fl.percentile([1.0, math.inf], 99) == math.inf
    assert fl.percentile([], 50) is None


def test_bootstrap_interval_brackets_the_estimate_and_is_seeded():
    xs = list(np.random.default_rng(3).exponential(1.0, 400))
    lo, hi = fl.bootstrap_ci(xs, 50)
    assert lo <= fl.percentile(xs, 50) <= hi
    assert hi - lo < 0.4
    assert fl.bootstrap_ci(xs, 50) == (lo, hi)
    assert fl.bootstrap_ci([2.0] * 10, 99) == (2.0, 2.0)
    assert fl.bootstrap_ci([1.0] * 5 + [math.inf] * 5, 99)[1] == math.inf


def test_headline_level_falls_back_to_4s_only_when_nobody_meets_2s():
    meet = {"a": {"2.0": {"r_pass": None}}, "b": {"2.0": {"r_pass": 0.5}}}
    assert hl.headline_level(meet)[0] == 2.0
    none = {"a": {"2.0": {"r_pass": None}}, "b": {"2.0": {"r_pass": None}}}
    assert hl.headline_level(none)[0] == 4.0


def test_c1_uses_the_conservative_end_and_the_lower_interval():
    assert hl.c1_verdict([1.25, 1.6], "")[0]
    assert not hl.c1_verdict([1.15, 1.6], "")[0]
    ok, note = hl.c1_verdict([None, 2.0], "baseline never failed")
    assert not ok and "baseline never failed" in note
    assert hl.overlap([1.0, 1.5], [1.4, 2.0]) is True
    assert hl.overlap([1.0, 1.3], [1.4, 2.0]) is False
    assert hl.overlap([1.0, None], [1.4, 2.0]) is None
    iv, _ = hl.pick_c1_interval([1.5, 1.8], [1.0, 1.3])
    assert iv == [1.0, 1.3]
    iv, _ = hl.pick_c1_interval([1.0, 1.3], [1.5, 1.8])
    assert iv == [1.0, 1.3]
    iv, _ = hl.pick_c1_interval([1.2, 1.5], [1.4, 1.8])
    assert iv == [1.2, 1.5]


def test_k3_reads_uniform_batches_of_eight_or_more_only():
    assert hl.uniform_b8_plus("B8 T1024") and hl.uniform_b8_plus("B32 T512")
    assert not hl.uniform_b8_plus("B1 T4096")
    assert not hl.uniform_b8_plus("B8 1x4096+7x256")
    ratios = {"B1 T1024": {"kernel_over_dense": 2.0},
              "B8 T1024": {"kernel_over_dense": 1.4},
              "B8 1x4096+7x256": {"kernel_over_dense": 3.0}}
    assert hl.k3_state(ratios, "bfloat16")[0] == "does not fire"
    ratios["B32 T512"] = {"kernel_over_dense": 1.6}
    assert hl.k3_state(ratios, "bfloat16")[0] == "fires"
    assert hl.k3_state({"B1 T1024": {"kernel_over_dense": 2.0}}, "bfloat16")[0] == "undetermined"


def test_k4_trips_on_either_condition():
    base = {"decode_shape": "B8 T1024", "decode_ratio": 1.2, "ttft_shape": "r",
            "ttft_s_slipstream": 1.0, "ttft_s_mlx_lm": 4.0}
    assert hl.k4_state({"k4": base})[0] == "does not fire"
    assert hl.k4_state({"k4": {**base, "decode_ratio": 1.31}})[0] == "fires"
    assert hl.k4_state({"k4": {**base, "ttft_s_slipstream": 4.0}})[0] == "fires"
    assert hl.k4_state(None)[0] == "undetermined"


def test_md_table_and_fmt():
    t = fl.md_table(["a", "b"], [["1", "2"]])
    assert t.splitlines() == ["| a | b |", "|---|---|", "| 1 | 2 |"]
    assert fl.fmt(None) == "n/a" and fl.fmt(1.234) == "1.23"
    assert fl.fmt(-0.0942, 1, pct=True) == "-9.4%"


def test_oracle_summary_and_common_rate():
    import table_decomposition as td
    import table_oracles as to

    tests = [{"nodeid": "tests/metal/test_x.py::test_o2_a", "outcome": "passed", "lines": ["d 1"]},
             {"nodeid": "tests/metal/test_x.py::test_o2_b", "outcome": "skipped", "lines": []},
             {"nodeid": "tests/metal/test_x.py::test_other", "outcome": "failed", "lines": []}]
    s = to.summarize(tests, ["tests/metal/test_x.py::test_o2"])
    assert (s["passed"], s["failed"], s["skipped"], s["result"]) == (1, 0, 1, "pass")
    assert to.summarize(tests, ["tests/metal/test_x.py"])["result"] == "fail"
    assert to.summarize(tests, ["tests/none"])["result"] == "not run"
    rates = {"a": {"1.0": {}, "2.0": {}, "4.0": {}}, "b": {"1.0": {}, "2.0": {}}}
    assert td.common_rate(rates) == 2.0
    assert td.common_rate({}) is None


def test_environment_table_counts_points_above_the_original_load_line():
    import table_env as te

    pts = {"a": {"quiet_gate": {"load_at_start": 1.6, "max_load": 2.2}},
           "b": {"quiet_gate": {"load_at_start": 0.9, "max_load": 2.2}},
           "c": {"quiet_gate": {"load_at_start": 1.0}}, "d": {"quiet_gate": None}}  # fmt: skip
    rows = dict(te.machine_rows(pts))
    assert rows["Points passed through the quiet gate"] == "3 of 4"
    assert rows["Quiet gate load line"] == "2.2"
    assert rows["Gated points that started above the original 1.0 load line"] == "1 of 3"
    assert dict(te.machine_rows({"d": {}}))["Quiet gate load line"] == "n/a"


def test_make_all_on_the_committed_smoke_results(tmp_path):
    import subprocess

    out = tmp_path / "figs"
    res = subprocess.run([sys.executable, str(ROOT / "bench" / "figures" / "make_all.py"),
                          "--results", str(ROOT / "results" / "provisional"), "--out", str(out)],
                         capture_output=True, text=True, timeout=300)
    assert res.returncode == 0, res.stderr
    names = sorted(p.name for p in out.iterdir())
    stems = ["throughput", "paged_attn", "load", "prefix", "spec", "memory"]
    figs = [f"F{i}_{n}.{ext}" for i, n in enumerate(stems, 1) for ext in ("pdf", "png")]
    tables = ["T1_oracles.md", "T2_ablation.md", "T3_environment.md", "T4_decomposition.md"]
    assert names == sorted(figs + tables)
    for t in tables:
        assert (out / t).read_text().startswith("**PROVISIONAL")
