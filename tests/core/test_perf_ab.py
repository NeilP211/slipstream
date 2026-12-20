"""The A/B decision rule of bench/micro/perf_ab.py and the step statistics it uses."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "micro"))

import perf_ab  # noqa: E402
import step_profile  # noqa: E402


def test_abba_order():
    assert perf_ab.abba(5) == [("A", "B"), ("B", "A"), ("A", "B"), ("B", "A"), ("A", "B")]


def test_quartiles_linear_interpolation():
    q = step_profile.quartiles([4.0, 1.0, 3.0, 2.0, 5.0])
    assert (q["median"], q["q1"], q["q3"], q["mean"], q["n"]) == (3.0, 2.0, 4.0, 3.0, 5)


def test_decide_needs_lower_median_and_separate_iqr():
    win = perf_ab.decide([10, 11, 10.5, 10.2, 10.8], [9, 9.2, 9.1, 9.3, 8.9])
    assert win["b_wins"] and not win["iqr_overlap"] and win["ratio_b_over_a"] < 1
    close = perf_ab.decide([10, 11, 10.5, 10.2, 10.8], [9.9, 10.9, 10.4, 10.1, 10.7])
    assert not close["b_wins"] and close["iqr_overlap"]
    worse = perf_ab.decide([9, 9.2, 9.1, 9.3, 8.9], [10, 11, 10.5, 10.2, 10.8])
    assert not worse["b_wins"] and not worse["iqr_overlap"]


def test_pick_kernel_max_q():
    w = perf_ab.decide([10, 10, 10, 10, 10], [5, 5, 5, 5, 5])  # kernel wins
    lose = perf_ab.decide([5, 5, 5, 5, 5], [10, 10, 10, 10, 10])  # gather wins clearly
    tie = perf_ab.decide([5, 6, 5, 6, 5], [5, 6, 5, 6, 5.5])
    assert perf_ab.pick_kernel_max_q(2, {2: w, 3: w, 4: lose, 5: w}) == 3
    assert perf_ab.pick_kernel_max_q(2, {2: w, 3: tie, 4: w, 5: w}) == 2
    assert perf_ab.pick_kernel_max_q(2, {2: lose, 3: lose, 4: lose, 5: lose}) == 1
    assert perf_ab.pick_kernel_max_q(5, {2: w, 3: w, 4: w, 5: w}) == 5


def test_summarize_steps_shares():
    rows = [{"plan_s": 0.001, "build_s": 0.002, "eval_s": 0.016, "commit_s": 0.001,
             "host_s": 0.002, "step_s": 0.020}] * 3
    s = step_profile.summarize_steps(rows)
    assert abs(s["host_frac"]["median"] - 0.1) < 1e-12
    assert abs(s["not_eval_frac"]["median"] - 0.2) < 1e-12
    assert abs(s["step_ms"]["median"] - 20.0) < 1e-9


def test_best_value_per_parameter():
    rows = {
        "span=2": {"config": {"span": 2, "tg_scores": 64}, "vary": "span", "median_ms": 5.0},
        "span=4": {"config": {"span": 4, "tg_scores": 64}, "vary": "span", "median_ms": 4.0},
        "tg_scores=32": {"config": {"span": 4, "tg_scores": 32}, "vary": "tg_scores",
                         "median_ms": 3.0},
    }
    assert perf_ab.best_value(rows, "span") == 4
    assert perf_ab.best_value(rows, "tg_scores") == 32
