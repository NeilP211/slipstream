"""bench/run.py, second part: the plans and the pure bookkeeping of B4 (prefix cache), B5
(speculation) and B6 (ablations). No MLX, models or servers: this runs on Linux."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
import run  # noqa: E402


def test_secondary_pass_holds_b2_b4_b5_b6():
    assert run.PASSES["secondary"] == ("b2", "b4", "b5", "b6")
    for b in ("b4", "b5", "b6"):
        assert b in run.BENCHES

    class A:
        only, pass_ = "b6,b4,b5", None

    assert run.select(A()) == ["b4", "b5", "b6"]


@pytest.mark.parametrize("size", ["smoke", "full"])
def test_b4_plan_is_one_child_point_per_trace(size):
    pts = run.plan("b4", size)
    assert [p.pid for p in pts] == ["conversation", "toolagent"]
    assert all(p.child for p in pts)
    assert run.SIZES[size]["b4"]["scale"] == 16  # 512-token hash blocks become 32 tokens


def test_b5_smoke_uses_pair_p1_and_full_uses_p2_and_p3():
    smoke = run.plan("b5", "smoke")
    assert [p.pid for p in smoke] == ["P1-rep0"]
    assert run.SIZES["smoke"]["b5"]["pairs"] == {"P1": ["smol135", "smol360"]}
    full = run.plan("b5", "full")
    assert run.SIZES["full"]["b5"]["pairs"] == {"P2": ["smol135", "smol1.7b"],
                                                 "P3": ["qwen3-0.6b", "qwen3-1.7b"]}  # fmt: skip
    # ABBA over the pairs, reps 3: P2 P3 P3 P2 P2 P3
    assert [p.pid for p in full] == ["P2-rep0", "P3-rep0", "P3-rep1", "P2-rep1", "P2-rep2",
                                     "P3-rep2"]  # fmt: skip
    c = run.SIZES["full"]["b5"]
    assert c["batches"] == [1, 2, 4, 8, 16] and c["ks"] == [2, 4, 7] and c["temps"] == [0.0, 0.8]


@pytest.mark.parametrize("size", ["smoke", "full"])
def test_b6_has_one_point_per_switch_with_the_baseline_arm_first(size):
    pts = run.plan("b6", size)
    assert [p.pid for p in pts] == list(run.B6_SWITCHES)
    assert set(run.B6_SWITCHES) == {"attn_mode", "pool_dtype", "paged", "chunked_prefill",
                                    "prefix_cache", "speculation", "block_size", "weights"}
    for sw in run.B6_SWITCHES:
        arms = run.b6_arms(sw, run.SIZES[size])
        assert len(arms) >= 2
        assert arms[0][1] == {}  # the first arm is the unchanged default engine
        names = [a for a, _ in arms]
        assert len(set(names)) == len(names)
    bs = [a for a, _ in run.b6_arms("block_size", run.SIZES[size])]
    assert bs == ["16", "8", "32", "64"]


def test_each_b6_arm_changes_exactly_one_knob():
    S = run.SIZES["smoke"]
    for sw in run.B6_SWITCHES:
        for _name, kw in run.b6_arms(sw, S)[1:]:
            assert len(kw) == 1 or set(kw) == {"prefill_tokens", "prefill_tokens_idle"}, (sw, kw)


def test_block_size_arms_keep_the_pool_token_capacity():
    assert run.blocks_at(384, 16) == 384
    assert run.blocks_at(384, 8) == 768
    assert run.blocks_at(384, 32) == 192
    assert run.blocks_at(384, 64) == 96
    assert run.blocks_at(100, 64) == 25  # rounded up, never fewer tokens


def test_relative_change_and_none_handling():
    assert run.rel_change(10.0, 12.0) == pytest.approx(0.2)
    assert run.rel_change(2.0, 1.5) == pytest.approx(-0.25)
    assert run.rel_change(None, 1.0) is None
    assert run.rel_change(1.0, None) is None
    assert run.rel_change(0.0, 1.0) is None


def test_b6_summary_takes_medians_over_reps_and_compares_with_the_first_arm():
    runs = {
        "kernel": [{"tokens_per_s": 100.0, "p99_ttft_s": 1.0},
                   {"tokens_per_s": 110.0, "p99_ttft_s": 1.2}],
        "gather": [{"tokens_per_s": 80.0, "p99_ttft_s": 1.5},
                   {"tokens_per_s": 90.0, "p99_ttft_s": 1.7}],
    }  # fmt: skip
    s = run.b6_summary(runs, ["kernel", "gather"])
    assert s["baseline"] == "kernel"
    assert s["arms"]["kernel"]["tokens_per_s"] == pytest.approx(105.0)
    assert s["arms"]["gather"]["p99_ttft_s"] == pytest.approx(1.6)
    assert s["arms"]["gather"]["tokens_per_s_change"] == pytest.approx(85 / 105 - 1)
    assert s["arms"]["gather"]["p99_ttft_s_change"] == pytest.approx(1.6 / 1.1 - 1)
    assert s["arms"]["kernel"]["tokens_per_s_change"] == 0.0
    # a missing measure (batch-1 rows have no open-loop p99) stays None
    s2 = run.b6_summary({"a": [{"tokens_per_s": 1.0, "p99_ttft_s": None}],
                         "b": [{"tokens_per_s": 2.0, "p99_ttft_s": None}]}, ["a", "b"])  # fmt: skip
    assert s2["arms"]["b"]["p99_ttft_s"] is None and s2["arms"]["b"]["p99_ttft_s_change"] is None


def test_spec_stats_acceptance_and_tokens_per_iteration():
    # 4 requests, 40 tokens: 4 came from the prefill step, 36 from 12 speculative rows
    st = run.spec_stats(tokens=40, n_reqs=4, accepted=30, proposed=48, rows=12, catch_up=2)
    assert st["acceptance_rate"] == pytest.approx(30 / 48)
    assert st["tokens_per_iteration"] == pytest.approx(36 / 12)
    assert st["catch_up"] == 2
    none = run.spec_stats(tokens=8, n_reqs=1, accepted=0, proposed=0, rows=0, catch_up=0)
    assert none["acceptance_rate"] is None and none["tokens_per_iteration"] is None


def test_b5_speedups_are_against_the_same_batch_and_temperature_without_a_draft():
    rows = [
        {"temperature": 0.0, "batch": 1, "k": None, "tokens_per_s": 50.0},
        {"temperature": 0.0, "batch": 1, "k": 2, "tokens_per_s": 75.0},
        {"temperature": 0.0, "batch": 4, "k": None, "tokens_per_s": 100.0},
        {"temperature": 0.0, "batch": 4, "k": 2, "tokens_per_s": 90.0},
        {"temperature": 0.8, "batch": 1, "k": None, "tokens_per_s": 40.0},
        {"temperature": 0.8, "batch": 1, "k": 2, "tokens_per_s": 60.0},
    ]
    out = run.b5_speedups(rows)
    by = {(r["temperature"], r["batch"], r["k"]): r["speedup"] for r in out}
    assert by[(0.0, 1, 2)] == pytest.approx(1.5)
    assert by[(0.0, 4, 2)] == pytest.approx(0.9)
    assert by[(0.8, 1, 2)] == pytest.approx(1.5)
    assert by[(0.0, 1, None)] == 1.0


def test_b4_unscaled_statistics_of_the_selected_records():
    recs = [{"input_length": 1000, "output_length": 10, "hash_ids": [1, 2]},
            {"input_length": 600, "output_length": 30, "hash_ids": [1, 3]}]  # fmt: skip
    u = run.b4_unscaled(recs)
    assert u == {"calls": 2, "input_tokens_total": 1600, "input_tokens_mean": 800.0,
                 "input_tokens_max": 1000, "output_tokens_mean": 20.0,
                 "distinct_hash_ids": 3, "hash_block_tokens": 512}  # fmt: skip


def test_b4_sweep_runs_every_policy_at_every_cache_cap():
    c = run.SIZES["smoke"]["b4"]
    sweep = run.b4_sweep(c)
    assert [(s["evict"], s["cache_blocks"]) for s in sweep] == [
        (e, cb) for e in c["policies"] for cb in c["cache_blocks"]]
    assert set(c["policies"]) == {"lru", "fifo"}


def test_b6_speculation_pool_fits_the_quiet_pass_budget():
    # two mirrored pools of qwen3 geometry (114,688 bytes per token) plus both models' weights
    c = run.SIZES["full"]["b6"]
    pools = 2 * c["spec_kv_blocks"] * 16 * 114_688
    weights = 4.06e9 + 1.50e9  # safetensors sizes of qwen3-1.7b and qwen3-0.6b
    assert pools + weights < run.SIZES["full"]["memory_limit"]
    assert run.SIZES["smoke"]["b6"]["spec_kv_blocks"] == run.SIZES["smoke"]["load"]["kv_blocks"]
