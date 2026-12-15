"""Pool dtype: a float16 pool under bfloat16 weights.

The pool casts K and V on write, so a float16 pool is only safe for a bfloat16 model if the
cast loses nothing. A bfloat16 value has 8 significant bits and float16 has 11, so the cast is
exact unless the exponent does not fit: above 65504 the value becomes inf, and below 2**-17
the float16 subnormal grid is coarser than 8 bits.

The round-trip guard runs on real data: K and V of every layer of qwen3-0.6b over the 8
wikitext prompts of the logits oracle. It counts values that bf16 -> fp16 -> bf16 changes and
values out of float16 range. `default_pool_dtype` may answer float16 for bfloat16 weights only
if both counts are zero; the last test ties the two together and prints the counts.
"""

import mlx.core as mx
import numpy as np
import pytest
from mhelpers import need_model, oracle_file
from paged_helpers import make_case, sdpa_reference, valid_rows

from slipstream.backend_mlx import weights
from slipstream.backend_mlx.attention import paged_attention
from slipstream.backend_mlx.kvpool import KVPool, default_pool_dtype, fp16_roundtrip
from slipstream.backend_mlx.model import Model

pytestmark = pytest.mark.metal

BF16, F16, F32 = mx.bfloat16, mx.float16, mx.float32


def bf16(values) -> mx.array:
    return mx.array(values, dtype=F32).astype(BF16)


def test_roundtrip_is_exact_for_ordinary_values():
    mx.random.seed(0)
    a = mx.concatenate(
        [
            (mx.random.normal((4096,)) * 30).astype(BF16),
            bf16([0.0, -0.0, 1.0, -1.0, 65280.0, -65280.0, 2.0**-17, 255 * 2.0**-24, 2.0**-24]),
        ]
    )
    r = fp16_roundtrip(a)
    assert r.total == 4096 + 9 and r.lossless and r.changed == 0 and r.out_of_range == 0


def test_roundtrip_counts_values_out_of_range():
    r = fp16_roundtrip(bf16([1.0, 65536.0, -1e9, 3.0e38, 2.0]))
    assert (r.changed, r.out_of_range, r.lossless) == (3, 3, False)
    assert r.max_abs_change == 0.0  # the in-range values are untouched


def test_roundtrip_counts_values_below_the_float16_grid():
    # 1.5 * 2**-24 and 2**-30 are bfloat16 values that float16 cannot hold
    tiny = bf16([1.5 * 2.0**-24, 2.0**-30, 129 * 2.0**-25, 1.0])
    assert np.array(tiny.astype(F32))[2] == 129 * 2.0**-25
    r = fp16_roundtrip(tiny)
    assert (r.changed, r.out_of_range, r.lossless) == (3, 0, False)
    assert 0 < r.max_abs_change <= 2.0**-25
    assert r.max_abs_changed == 129 * 2.0**-25


def test_roundtrip_leaves_nan_and_inf_alone():
    r = fp16_roundtrip(bf16([float("inf"), float("-inf"), float("nan"), 1.0]))
    assert r.changed == 0 and r.out_of_range == 0


def test_default_follows_the_weights_for_native_dtypes():
    assert default_pool_dtype(F32) == F32
    assert default_pool_dtype(F16) == F16
    assert default_pool_dtype(BF16) in (BF16, F16)


def test_float16_pool_stores_bfloat16_rows_exactly():
    pool = KVPool(1, 2, 16, num_blocks=4, block_size=4, dtype=F16)
    mx.random.seed(1)
    k = mx.random.normal((16, 2, 16)).astype(BF16)
    v = (mx.random.normal((16, 2, 16)) * 100).astype(BF16)
    slots = mx.random.permutation(16).astype(mx.int32)
    pool.write(0, slots, k, v)
    mx.eval(*pool.arrays())
    rk, rv = pool.read(0, slots)
    assert rk.dtype == F16
    assert mx.array_equal(rk.astype(BF16), k) and mx.array_equal(rv.astype(BF16), v)


def test_kernel_gives_the_same_bits_on_either_pool():
    # Same bfloat16 K, V and q; one pool bfloat16, one float16. The kernel does all arithmetic
    # in float32 on values that are equal after the cast, so the outputs must be identical.
    lens, qlens = [70, 9, 33, 16], [2, 1, 2, 1]
    outs = []
    for pool_dtype in (BF16, F16):
        c = make_case(41, lens, qlens, 6, 2, 32, 16, BF16, pool_dtype)
        o = paged_attention(
            c.q, c.pool.k(0), c.pool.v(0), c.table, c.lens, c.qlens,
            block_size=16, scale=c.scale, out_dtype=F32,
        )  # fmt: skip
        mx.eval(o, *c.pool.arrays())
        outs.append(np.array(o))
        rows = valid_rows(c)
        assert np.abs(outs[-1] - np.array(sdpa_reference(c)))[rows].max() <= 1e-4
    assert (outs[0][rows] == outs[1][rows]).all()


@pytest.mark.weights
def test_roundtrip_guard_on_captured_qwen3_kv(report):
    path = need_model("qwen3-0.6b")
    z = np.load(oracle_file("qwen3-0.6b", "bfloat16"))
    cfg = weights.load_config(path)
    model = Model(cfg, weights.load_weights(path, cfg, BF16))
    tot = {"k": [0, 0, 0, 0.0, 0.0], "v": [0, 0, 0, 0.0, 0.0]}
    positions, i = 0, 0
    while f"tokens_{i}" in z:
        toks = mx.array(z[f"tokens_{i}"])
        kv = model.new_cache()
        mx.eval(model.extend(toks, kv), *kv.arrays())
        positions += toks.shape[0]
        for name, arrays in (("k", kv.k), ("v", kv.v)):
            for a in arrays:
                assert a.dtype == BF16
                r = fp16_roundtrip(a)
                t = tot[name]
                t[0] += r.total
                t[1] += r.changed
                t[2] += r.out_of_range
                t[3] = max(t[3], r.max_abs_change)
                t[4] = max(t[4], r.max_abs_changed)
        del kv
        i += 1
    assert i == 8 and positions > 0
    chosen = default_pool_dtype(BF16)
    for name, (total, changed, oor, d_max, m_max) in tot.items():
        assert total == positions * cfg.n_layers * cfg.n_kv_heads * cfg.head_dim
        report(
            f"pool dtype guard, qwen3-0.6b {name.upper()} over {i} prompts ({positions} "
            f"positions, {total} values): bf16->fp16->bf16 changes {changed} "
            f"({changed / total:.2e} of all), out of fp16 range {oor}, largest change "
            f"{d_max:.3g}, largest magnitude changed {m_max:.3g}"
        )
    lossless = all(t[1] == 0 and t[2] == 0 for t in tot.values())
    report(
        f"pool dtype guard: {'passes' if lossless else 'fails'}; default pool dtype for "
        f"bfloat16 weights is {str(chosen).rsplit('.', 1)[-1]}"
    )
    # The float16 pool may be the default only if the cast is exact on real K and V.
    assert lossless or chosen == BF16
