"""Checks on bench/micro/paged_attn.py itself: every variant computes the same step on the same
data (so the timings compare like with like), and the `kernel_max_q` rule picks the largest QN
of an unbroken run where the kernel is not slower than the gather."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

pytestmark = pytest.mark.metal

_PATH = Path(__file__).resolve().parents[2] / "bench" / "micro" / "paged_attn.py"
_spec = importlib.util.spec_from_file_location("paged_attn_bench", _PATH)
bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bench)


def _outputs(lens, qn, variants):
    s = bench.Setup(lens, qn, mx.float32, 2, variants)
    out = {}
    for v in variants:
        x = s.step(v)
        mx.eval(x, *s.arrays())
        out[v] = np.array(x)
    return out


@pytest.mark.parametrize("lens", [[37, 16, 5], [1, 33], [48]])
def test_decode_variants_agree_in_float32(lens):
    out = _outputs(lens, 1, ("dense", "gather", "kernel", "hybrid"))
    for v in ("gather", "kernel", "hybrid"):
        diff = float(np.abs(out[v] - out["dense"]).max())
        assert diff <= 1e-4, f"{v}: {diff}"


@pytest.mark.parametrize("qn", [2, 5])
def test_multi_row_variants_agree_in_float32(qn):
    lens = [40, 21, 9] if qn == 2 else [40, 40]
    out = _outputs(lens, qn, ("dense", "gather", "kernel"))
    for v in ("gather", "kernel"):
        diff = float(np.abs(out[v] - out["dense"]).max())
        assert diff <= 1e-4, f"{v} QN{qn}: {diff}"


def _row(dtype, qn, kernel, gather):
    return {
        "dtype": dtype,
        "qn": qn,
        "variants": {
            "kernel": {"attention_only": {"median_ms": kernel}},
            "gather": {"attention_only": {"median_ms": gather}},
        },
    }


def test_kernel_max_q_stops_at_the_first_loss():
    sweep = [
        _row("float16", 1, 1.0, 2.0),
        _row("float16", 2, 2.0, 2.0),
        _row("float16", 5, 3.0, 2.5),
        _row("float16", 9, 1.0, 9.0),  # a later win does not reopen the run
        _row("bfloat16", 1, 3.0, 2.0),
    ]
    got = bench.kernel_max_q(sweep)
    assert got["float16"]["kernel_max_q"] == 2
    assert got["float16"]["per_qn"]["5"]["kernel_over_gather"] == 1.2
    assert got["bfloat16"]["kernel_max_q"] == 1  # never below 1: QN 1 always uses the kernel


def test_kernel_max_q_sums_over_shapes():
    sweep = [
        _row("float16", 1, 1.0, 2.0),
        _row("float16", 1, 1.0, 2.0),
        _row("float16", 2, 3.0, 2.0),
        _row("float16", 2, 0.5, 2.0),  # 3.5 against 4.0 summed: kernel still not slower
    ]
    assert bench.kernel_max_q(sweep)["float16"]["kernel_max_q"] == 2


def test_default_kernel_max_q_matches_the_committed_sweep():
    import json

    from slipstream.backend_mlx.attention import default_kernel_max_q

    path = Path(__file__).resolve().parents[2] / "results" / "provisional" / "paged_attn.json"
    swept = {k: v["kernel_max_q"] for k, v in json.loads(path.read_text())["kernel_max_q"].items()}
    assert default_kernel_max_q(mx.float16) == swept["float16"]
    assert default_kernel_max_q(mx.bfloat16) == swept["bfloat16"]
    assert default_kernel_max_q(mx.float32) == swept["bfloat16"]
    with pytest.raises(ValueError):
        default_kernel_max_q(mx.int32)
