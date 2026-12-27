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
import ratesearch as rs  # noqa: E402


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
    assert hl.c1_verdict([1.25, 1.6], [])[0]
    assert not hl.c1_verdict([1.15, 1.6], [])[0]
    ok, note = hl.c1_verdict([1.25, 1.6], ["baseline never failed"])
    assert not ok and "baseline never failed" in note
    assert not hl.c1_verdict(None, [])[0]
    assert rs.overlap([1.0, 1.5], [1.4, 2.0]) is True
    assert rs.overlap([1.0, 1.3], [1.4, 2.0]) is False
    assert rs.overlap([1.0, None], [1.4, 2.0]) is True  # no upper limit was found
    assert rs.overlap([1.6, None], [1.0, 1.1]) is False
    assert rs.overlap([None, 2.0], [1.4, 2.0]) is None
    assert hl.pick_c1_interval([1.6, None], [1.0, 1.1])[0] == [1.0, 1.1]
    assert hl.pick_c1_interval([1.6, None], None)[0] is None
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


def _b6(model, runs, note=None):
    """A B6 point: {arm: [(tokens per second, p99 or None)]}, the first arm is the baseline."""
    import statistics as st

    base = next(iter(runs))
    med = {a: [st.median(x) if None not in x else None for x in zip(*v, strict=True)]
           for a, v in runs.items()}  # fmt: skip

    def change(a, i):
        return med[a][i] / med[base][i] - 1 if med[a][i] is not None else None

    return {"model": {"name": model}, "result": {
        "note": note,
        "runs": {a: [{"tokens_per_s": t, "p99_ttft_s": p} for t, p in v]
                 for a, v in runs.items()},
        "summary": {"baseline": base, "arms": {
            a: {"tokens_per_s": med[a][0], "p99_ttft_s": med[a][1], "reps": len(v),
                "tokens_per_s_change": change(a, 0), "p99_ttft_s_change": change(a, 1)}
            for a, v in runs.items()}}}}  # fmt: skip


def test_ablation_table_shows_every_run_and_the_spread_of_the_default_engine():
    import table_ablation as ta

    pts = {"attn_mode": _b6("m", {"kernel": [(120.0, 2.0), (110.0, 3.0)],
                                  "gather": [(80.0, 2.5), (82.0, 2.9)]}),
           "block_size": _b6("m", {"16": [(130.0, 1.5), (90.0, 5.0)],
                                   "64": [(100.0, 3.5), (104.0, 5.5)]}),
           "paged": _b6("m", {"paged": [(38.0, None), (39.0, None)],
                              "contiguous": [(45.0, None), (46.0, None)]}),
           "speculation": _b6("big", {"off": [(60.0, 100.0), (50.0, 110.0)],
                                      "on": [(39.0, 400.0), (38.0, 390.0)]})}  # fmt: skip
    # One prompt at a time is another workload, and another model is another engine.
    assert ta.default_spread(pts) == {
        ("m", True): {"runs": 4, "tokens_per_s": (90.0, 130.0), "p99_ttft_s": (1.5, 5.0)},
        ("m", False): {"runs": 2, "tokens_per_s": (38.0, 39.0), "p99_ttft_s": None},
        ("big", True): {"runs": 2, "tokens_per_s": (50.0, 60.0), "p99_ttft_s": (100.0, 110.0)},
    }
    rows = {r[0]: r for r in ta.rows(pts)}
    assert rows["attn_mode"][4] == "120.0, 110.0 / 80.0, 82.0"
    assert rows["attn_mode"][6] == "2.00, 3.00 / 2.50, 2.90"
    assert rows["paged"][6] == "n/a"
    assert {k: r[7] for k, r in rows.items()} == {
        "attn_mode": "throughput", "block_size": "neither", "paged": "throughput",
        "speculation": "throughput, p99 TTFT"}  # fmt: skip


def test_ttft_table_takes_the_median_and_range_over_repetitions(tmp_path):
    import table_ttft as tt

    def pt(engine, conf, t):
        one = {"64": {"ttft_s": t, "background": 0}}
        return {"provisional": False, "result": {
            "engine": engine, "idle": {conf: one}, "under_load": {conf: one},
            "ragged": {"1x1024+7x128": {"batch_s": 10 * t, "per_request_s": [t, 10 * t]}},
        }}  # fmt: skip

    pts = {f"slipstream-rep{i}": pt("slipstream", "prefill_tokens_64", t)
           for i, t in enumerate((0.3, 0.1, 0.2))}  # fmt: skip
    pts["mlx_lm-rep0"] = pt("mlx_lm", "default", 0.5)
    heads, rows = tt.prompt_rows(pts)
    assert heads == ["64"]
    assert rows[0] == ["idle", "slipstream", "prefill_tokens_64", "0.200 (0.100 to 0.300)"]
    assert ["8 decoding", "mlx_lm", "default", "0.500"] in rows
    assert tt.ragged_rows(pts)[0] == ["1x1024+7x128", "slipstream", "2.000 (1.000 to 3.000)",
                                      "0.200 (0.100 to 0.300)"]  # fmt: skip
    path = tt.make(tmp_path / "none", tmp_path)[0]
    assert "No B2 results" in path.read_text()


def _rate(d, rate, valid, frac):
    d.mkdir(parents=True, exist_ok=True)
    (d / f"rate-{rate}.json").write_text(json.dumps(
        {"rate": rate, "valid": valid, "full_length_fraction": frac, "records": []}))  # fmt: skip


def test_rates_below_99_percent_full_length_are_invalid(tmp_path):
    b3 = tmp_path / "full" / "b3"
    _rate(b3 / "search-m-tuned", 0.25, False, 0.4)
    _rate(b3 / "confirm-m-tuned-rep0", 0.25, False, 0.1)
    _rate(b3 / "confirm-m-tuned-rep1", 0.5, True, 1.0)
    _rate(b3 / "search-m-default", 1.0, False, 0.2)
    bad = fl.invalid_rates(tmp_path, "b3", "m-tuned")
    assert bad == {0.25: "only 10% of requests came back full length in the worst run"}
    assert fl.invalid_rates(tmp_path, "b3", "absent") == {}
    assert rs.bracket_state({"r_pass": None, "r_fail": 0.25}, bad) == (
        "invalid", "only 10% of requests came back full length in the worst run at 0.250 req/s "
        "(needs 99%)")  # fmt: skip


def test_a_bracket_is_confirmed_only_if_both_ends_keep_their_verdict():
    def state(**kw):
        end = {"pooled": {"p99_ttft_s": 2.4}}
        b = {"r_pass": 0.5, "r_fail": 0.545, "confirm_pass_rate_passed": True,
             "confirm_fail_rate_failed": True, "confirm": {"r_pass": end, "r_fail": end}, **kw}
        return rs.bracket_state(b, {})

    assert state()[0] == "confirmed"
    assert state(confirm_pass_rate_passed=False) == (
        "unconfirmed", "0.500 req/s failed its confirmation runs (pooled p99 TTFT 2.40 s)")
    assert state(confirm_fail_rate_failed=False) == (
        "unconfirmed", "0.545 req/s passed its confirmation runs, so it is no upper bound (pooled "
        "p99 TTFT 2.40 s)")  # fmt: skip
    assert state(confirm_fail_rate_failed=None) == (
        "search", "no confirmation runs at 0.545 req/s")
    assert rs.bracket_state({"r_pass": 0.5, "r_fail": 1.0}, {})[0] == "search"
    assert rs.bracket_state(None, {})[0] == "search"
    # the engine failed at the lowest rate: there is no pass rate to run again
    assert state(r_pass=None, confirm_pass_rate_passed=None)[0] == "confirmed"


def test_run_flags_name_the_points_over_the_memory_limit_or_with_swap_growth():
    def pt(gib, swap):
        return {"memory": {"max_process_bytes": gib * 2**30, "limit_bytes": 10 * 10**9,
                           "under_limit": gib * 2**30 < 10 * 10**9},
                "environment": {"swap_growth_mb": swap}}  # fmt: skip

    pts = {"b3/search-m-tuned": pt(12, 5.0), "b3/confirm-m-tuned-rep0": pt(11, -3.0),
           "b1/s-rep0": pt(3, 0.0), "b1/s-rep1": pt(3, 7.0)}  # fmt: skip
    assert fl.run_flags(pts) == [
        "b1/s: swap grew in 1 of 2 points (up to 7 MB)",
        "b3/m-tuned: over the 9.31 GiB process limit in 2 of 2 points (11.00 to 12.00 GiB), "
        "swap grew in 1 of 2 points (up to 5 MB)"]  # fmt: skip


def test_headline_prints_a_shape_without_full_batch_decode_steps(tmp_path):
    (tmp_path / "full" / "b7m").mkdir(parents=True)
    for eng, dec in (("slipstream-kernel", None), ("mlx_lm", {"median_ms": 9.0})):
        (tmp_path / "full" / "b7m" / f"{eng}-rep0.json").write_text(json.dumps({
            "provisional": False,
            "result": {"engine": eng, "shapes": {"B32 T512": {"decode": dec}}}}))  # fmt: skip
    out = "\n".join(hl.report(tmp_path))
    assert "C3 B7m decode step ms, B32 T512: mlx_lm 9.00, slipstream-kernel n/a" in out


def test_f3_leaves_out_invalid_rates_and_says_so(tmp_path):
    import fig_load

    b3 = tmp_path / "full" / "b3"
    _rate(b3 / "search-m-tuned", 0.25, False, 0.1)
    _rate(b3 / "search-m-tuned", 0.5, True, 1.0)
    (b3 / "search-m-tuned.json").write_text(json.dumps({"provisional": False}))
    series, sustained, pts = fig_load.data(tmp_path)
    assert [s["rate"] for s in series["m-tuned"]] == [0.5]
    assert fig_load.small_print(tmp_path, series, sustained, pts) == [
        "Not drawn, m-tuned: 0.25 req/s, only 10% of requests came back full length in the worst "
        "run"]  # fmt: skip


def test_t4_does_not_call_an_untuned_baseline_tuned():
    import table_decomposition as td

    labels = td.row_labels(ROOT / "results" / "quiet")
    assert labels["mlx_lm.server-tuned"] == "mlx-lm not tuned (first of the tuning grid)"
    assert labels["slipstream-tuned"] == "slipstream, block-table kernel (tuned)"


def test_f2_names_the_shapes_with_fewer_layers():
    import fig_paged_attn as f2

    pts = fl.load_points(ROOT / "results" / "quiet", "b7")
    assert f2.layers_note(pts) == "8-layer decode step; 4 layers for B32 2x2048+30x128"


def test_headline_prints_the_b1_table_with_its_caveats():
    out = "\n".join(hl.report(ROOT / "results" / "quiet"))
    assert "B1 uniform, output tokens per second by batch size, slipstream-kernel: 1: 48.1" in out
    assert "mixed, output tokens per second by batch size, mlx_lm (over the memory limit): " in out
    assert "llama-server (over HTTP, other prompts of the same lengths): 1: 62.8" in out


def test_headline_keeps_the_registered_c1_and_labels_the_followup():
    out = hl.report(ROOT / "results" / "quiet")
    verdict = next(i for i, x in enumerate(out) if x.startswith("C1 verdict: not established"))
    note = next(i for i, x in enumerate(out) if x.startswith("Follow-up"))
    assert note > verdict
    assert "established" in out[note] and "--prompt-cache-size 0" in out[note]
    assert not any(x.startswith("Follow-up") for x in hl.report(ROOT / "results" / "provisional"))
    label = "status: follow-up, not part of the registered study"
    assert label in hl.report(ROOT / "results" / "followup")
    assert label not in out


def test_the_llama_server_note_goes_away_only_with_equal_prompt_hashes():
    def pts(ours, theirs):
        return {e: {"result": {"variant": "mixed", "batches": {"8": {"prompts_sha256": h}}}}
                for e, h in (("us", ours), ("llama", theirs))}  # fmt: skip

    assert fl.llama_note(pts("a", "a")) == "over HTTP"
    for other in (pts("a", "b"), pts(None, None), {}):
        assert "other prompts" in fl.llama_note(other)


def test_t4_marks_every_bracket_with_its_state():
    import table_decomposition as td

    b = {"r_pass": 0.5, "r_fail": 0.545}
    assert td.bracket(b, "search") == "[0.500, 0.545)"
    assert td.bracket(b, "invalid") == "invalid"
    assert td.bracket(b, "unconfirmed") == "[0.500, 0.545) not confirmed"
    assert td.bracket(b, "confirmed") == "[0.500, 0.545) confirmed"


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
    tables = ["T1_oracles.md", "T2_ablation.md", "T3_environment.md", "T4_decomposition.md",
              "T5_ttft.md"]  # fmt: skip
    assert names == sorted(figs + tables)
    for t in tables:
        assert (out / t).read_text().startswith("**PROVISIONAL")
