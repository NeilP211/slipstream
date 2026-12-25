"""Pure statistics of bench/inproc.py: decode step, batch time to first token, KV byte counts,
the comparison against the review probe and the K4 verdict. No MLX, runs on Linux."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
_spec = importlib.util.spec_from_file_location("bench_inproc", ROOT / "bench" / "inproc.py")
inproc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inproc)


def test_decode_step_drops_warmup_gaps_and_takes_the_median():
    # gaps: 100, 90, 80, 70 (dropped), then 10, 30, 20 ms
    stamps = [0.0, 0.1, 0.19, 0.27, 0.34, 0.35, 0.38, 0.40]
    d = inproc.decode_step_ms(stamps, skip=4)
    assert d["steps"] == 3
    assert d["median_ms"] == pytest.approx(20.0)
    assert d["min_ms"] == pytest.approx(10.0)
    assert inproc.decode_step_ms(stamps[:5], skip=4) is None  # nothing left after the skip


def test_b32_t512_leaves_no_decode_gap_to_measure():
    """Why the B7m table has no slipstream time for 32 sequences of 512 tokens: with 64 output
    tokens the first sequences finish while the last are still being read."""
    from slipstream.core.fake import FakeRunner, ToyLM
    from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
    from slipstream.engine import Engine

    lens, new = [512] * 32, 64
    blocks = inproc.pool_blocks(lens, new, inproc.BLOCK_SIZE)
    cfg = SchedulerConfig(num_blocks=blocks, block_size=inproc.BLOCK_SIZE, evict="none")
    eng = Engine(Scheduler(cfg), FakeRunner(blocks, inproc.BLOCK_SIZE, ToyLM()), clock="sim")
    for i, n in enumerate(lens):
        eng.submit(Request(i, [(7 * i + k) % 50 for k in range(n)], new, ignore_eos=True))
    full = []
    while eng.has_work():
        if sum(e.token is not None for e in eng.step()) == len(lens):
            full.append(float(eng.steps))
    assert len(full) == 4 and full[-1] - full[0] == 3  # four steps in a row, three gaps
    assert inproc.decode_step_ms(full) is None


def test_batch_ttft_is_the_last_first_token():
    t = inproc.batch_ttft_s(10.0, {0: 10.5, 1: 12.25, 2: 11.0}, n=3)
    assert t["batch_s"] == pytest.approx(2.25)
    assert t["per_request_s"] == pytest.approx([0.5, 2.25, 1.0])
    with pytest.raises(ValueError, match="2 of 3"):
        inproc.batch_ttft_s(0.0, {0: 1.0, 2: 2.0}, n=3)


def test_kv_bytes_qwen3_geometry():
    # Qwen3-0.6B: 28 layers, 8 KV heads, head_dim 128, bf16: 114,688 bytes per token
    per_tok = inproc.kv_bytes_per_token(layers=28, n_kv_heads=8, head_dim=128, dtype_bytes=2)
    assert per_tok == 114_688
    assert inproc.needed_kv_bytes_max([1024, 128], new_tokens=64, per_token=per_tok) == (
        (1024 + 64) + (128 + 64)
    ) * per_tok


def test_pool_blocks_cover_the_shape_and_the_watermark():
    lens, new, bs = [1024] * 8, 64, 16
    n = inproc.pool_blocks(lens, new, bs)
    need = sum(-(-(x + new + 1) // bs) for x in lens)
    assert n >= need + max(1, int(0.02 * n))
    assert n <= need + 0.05 * need + 3


def test_median():
    assert inproc.median([3.0, 1.0, 2.0]) == 2.0
    assert inproc.median([4.0, 1.0]) == 2.5
    assert inproc.median([]) is None


def test_prompt_windows_are_disjoint_and_sized():
    ids = list(range(10_000))
    p = inproc.prompt_windows(ids, [1024, 128, 128], stride=1100)
    assert [len(x) for x in p] == [1024, 128, 128]
    assert p[1][0] == 1100 and p[2][0] == 2200
    with pytest.raises(ValueError, match="too short"):
        inproc.prompt_windows(ids[:2000], [1024, 1024], stride=1100)


def _rep(decode, ttft, held):
    return {
        name: {
            "decode": {"median_ms": decode[name], "min_ms": decode[name] - 1, "steps": 40},
            "ttft": {"batch_s": ttft.get(name, 0.1), "per_request_s": []},
            "held_kv_bytes_peak": held,
        }
        for name in decode
    }


def test_summarize_takes_the_median_over_reps():
    names = list(inproc.SHAPES)
    reps = [
        _rep({n: 10.0 for n in names}, {n: 1.0 for n in names}, 100),
        _rep({n: 14.0 for n in names}, {n: 3.0 for n in names}, 120),
    ]
    s = inproc.summarize(reps)
    assert s["decode_ms"]["B8 T1024"] == 12.0
    assert s["batch_ttft_s"]["B8 1x1024+7x128"] == 2.0
    assert s["held_kv_bytes_peak"]["B1 T128"] == 120  # the larger of the reps
    assert s["decode_ms_per_rep"]["B8 T1024"] == [10.0, 14.0]


def test_probe_check_uses_the_mean_of_the_probe_reps():
    measured = {
        "decode_ms": {
            "B1 T128": 15.05 * 1.24, "B8 T128": 34.2, "B8 T1024": 44.95 * 1.3,
            "B8 1x1024+7x128": 37.3,
        },
        "batch_ttft_s": {"B8 T1024": 4.175 * 0.74, "B8 1x1024+7x128": 4.25},
    }  # fmt: skip
    rows = {(r["metric"], r["shape"]): r for r in inproc.probe_check(measured)}
    assert len(rows) == 6
    assert rows[("decode_ms", "B1 T128")]["within"] is True
    assert rows[("decode_ms", "B8 T1024")]["within"] is False
    assert rows[("batch_ttft_s", "B8 T1024")]["within"] is False
    assert rows[("decode_ms", "B8 T1024")]["probe_mean"] == pytest.approx(44.95)
    assert rows[("batch_ttft_s", "B8 1x1024+7x128")]["ratio"] == pytest.approx(1.0)


def _summary(slip_dec, mlx_dec, slip_ttft, mlx_ttft):
    return {
        "slipstream": {
            "decode_ms": {"B8 T1024": slip_dec},
            "batch_ttft_s": {"B8 1x1024+7x128": slip_ttft},
        },
        "mlx_lm": {
            "decode_ms": {"B8 T1024": mlx_dec},
            "batch_ttft_s": {"B8 1x1024+7x128": mlx_ttft},
        },
    }


def test_k4_quiet_when_both_conditions_hold():
    v = inproc.k4_verdict(_summary(50.0, 44.0, 2.0, 4.0))
    assert v["decode_ratio"] == pytest.approx(50 / 44)
    assert v["decode_trips"] is False and v["ttft_trips"] is False
    assert v["c1_unlikely"] is False


def test_k4_trips_on_slow_decode():
    v = inproc.k4_verdict(_summary(58.0, 44.0, 2.0, 4.0))  # 1.318x
    assert v["decode_trips"] is True and v["c1_unlikely"] is True


def test_k4_trips_on_ttft_not_below():
    v = inproc.k4_verdict(_summary(40.0, 44.0, 4.0, 4.0))  # equal is "not below"
    assert v["ttft_trips"] is True and v["c1_unlikely"] is True
    assert v["decode_trips"] is False
