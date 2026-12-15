"""The two gather paths read the paged pool through fragmented block tables.

Batched gather (verify rows above `kernel_max_q`, and decode rows with `attn_mode="gather"`):
`mx.take` of a [B, width] slot matrix, then fused SDPA with a bool mask. It must equal fused
SDPA on a dense copy of the same data: float32 max abs diff at most 1e-6.

Prefill gather: `mx.take` of the P + C slots of one segment, then fused SDPA with
`mask="causal"`, which MLX aligns lower right when there are fewer queries than keys. It must
equal the same data with an explicit lower-right bool mask: float32 max abs diff at most 1e-6.

Every slot that must not be read holds NaN, so a read past a sequence's length shows up.
"""

import mlx.core as mx
import numpy as np
import pytest
from paged_helpers import make_case, numpy_reference, sdpa_reference, valid_rows

from slipstream.backend_mlx.attention import (
    gather_attention,
    paged_attention,
    prefill_attention,
    slot_matrix,
)

pytestmark = pytest.mark.metal

F32, F16, BF16 = mx.float32, mx.float16, mx.bfloat16
GEOMETRIES = [(6, 2, 32), (4, 4, 16), (16, 8, 128)]  # GQA, MHA, the Qwen3-0.6B shape
GATE = 1e-6


def gather(case, out_dtype=None) -> mx.array:
    out = gather_attention(
        case.q, case.pool.k(0), case.pool.v(0), case.table, case.lens, case.qlens,
        block_size=case.block_size, scale=case.scale, out_dtype=out_dtype,
    )  # fmt: skip
    mx.eval(out, *case.pool.arrays())
    return out


def ragged(rng, bsz: int, qn: int, bs: int) -> tuple[list[int], list[int]]:
    qlens = [qn] + [int(rng.integers(1, qn + 1)) for _ in range(bsz - 1)]
    lens = [9 * bs] + [int(rng.integers(qn, 11 * bs)) for _ in range(bsz - 1)]
    if bsz >= 3:
        lens[1] = qlens[1]  # a sequence that is nothing but its query rows
        lens[2] = 5 * bs  # a full last block
    return [max(n, q) for n, q in zip(lens, qlens, strict=True)], qlens


def test_slot_matrix_follows_the_table_and_stays_in_bounds():
    table = mx.array([[5, 2, 7], [1, 0, 0]], dtype=mx.int32)
    lens = mx.array([10, 3], dtype=mx.int32)
    got = np.array(slot_matrix(table, lens, block_size=4))
    assert got.shape == (2, 12)
    assert got[0, :10].tolist() == [20, 21, 22, 23, 8, 9, 10, 11, 28, 29]
    assert got[1, :3].tolist() == [4, 5, 6]
    # positions past a sequence's length read its position 0, never a table padding entry
    assert (got[0, 10:] == 20).all() and (got[1, 3:] == 4).all()
    assert np.array(slot_matrix(table, lens, block_size=4, width=5)).shape == (2, 5)


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=["gqa", "mha", "qwen3"])
@pytest.mark.parametrize("bs", [4, 16])
@pytest.mark.parametrize("qn", [1, 2, 5, 9])
def test_batched_gather_equals_sdpa(geometry, bs, qn, report):
    hq, n_kv, d = geometry
    rng = np.random.default_rng(100 * qn + bs + hq)
    worst = 0.0
    for bsz in (1, 3, 8):
        lens, qlens = ragged(rng, bsz, qn, bs)
        case = make_case(
            seed=17 * bsz + qn, lens=lens, qlens=qlens, hq=hq, n_kv=n_kv, d=d, bs=bs,
            q_dtype=F32, pool_dtype=F32,
        )  # fmt: skip
        rows = valid_rows(case)
        got = np.array(gather(case))
        assert np.isfinite(got).all(), f"B{bsz}: NaN or inf, including rows past qlens"
        diff = float(np.abs(got - np.array(sdpa_reference(case)))[rows].max())
        assert diff <= GATE, f"B{bsz} QN{qn} lens {lens} qlens {qlens}: diff {diff}"
        worst = max(worst, diff)
    report(f"batched gather HQ{hq} KV{n_kv} D{d} BS{bs} QN{qn} fp32: max abs diff {worst:.2e}")


def test_batched_gather_equals_float64_loops_and_the_kernel():
    case = make_case(3, [37, 5, 16, 2], [5, 5, 3, 2], 6, 2, 32, 4, F32, F32)
    rows = valid_rows(case)
    got = np.array(gather(case))
    assert np.abs(got - numpy_reference(case))[rows].max() <= 1e-5
    kern = paged_attention(
        case.q, case.pool.k(0), case.pool.v(0), case.table, case.lens, case.qlens,
        block_size=4, scale=case.scale,
    )  # fmt: skip
    assert np.abs(got - np.array(kern))[rows].max() <= 1e-5


def test_batched_gather_with_a_wider_table_and_shared_blocks():
    lens, qlens = [70, 12, 33], [2, 2, 1]
    tight = make_case(13, lens, qlens, 6, 2, 32, 4, F32, F32)
    wide = make_case(13, lens, qlens, 6, 2, 32, 4, F32, F32, extra_cols=7)
    rows = valid_rows(tight)
    assert np.abs(np.array(gather(wide)) - np.array(gather(tight)))[rows].max() <= GATE
    # two sequences share their first 6 blocks
    case = make_case(19, [40, 24], [1, 1], 6, 2, 32, 4, F32, F32, lazy_tail=False)
    table = [list(r) for r in case.table_py]
    table[1][:6] = table[0][:6]
    case.table = mx.array(table, dtype=mx.int32)
    k, v = np.array(case.k_dense), np.array(case.v_dense)
    k[1, :, :24], v[1, :, :24] = k[0, :, :24], v[0, :, :24]
    case.k_dense, case.v_dense = mx.array(k), mx.array(v)
    assert np.abs(np.array(gather(case)) - np.array(sdpa_reference(case))).max() <= GATE


@pytest.mark.parametrize("q_dtype,pool_dtype", [(BF16, BF16), (F16, F16), (BF16, F16)])
def test_batched_gather_half_precision(q_dtype, pool_dtype):
    lens, qlens = [300, 17, 256, 129, 5], [5, 1, 5, 2, 5]
    case = make_case(7, lens, qlens, 16, 8, 128, 16, q_dtype, pool_dtype)
    rows = valid_rows(case)
    out = gather(case)
    assert out.dtype == q_dtype
    got = np.array(out.astype(F32))
    assert np.isfinite(got).all()
    # SDPA runs in the query dtype here, so the gate is a few units of bfloat16 at magnitude 1
    assert np.abs(got - np.array(sdpa_reference(case)))[rows].max() <= 3e-2
    assert gather(case, out_dtype=F32).dtype == F32


def explicit_lower_right(case, b: int) -> mx.array:
    """Segment b's last qlens[b] rows against a dense copy of its context with an explicit
    bool mask: row i (position P + i) sees keys 0 .. P + i."""
    n, c = case.lens_py[b], case.qlens_py[b]
    start = n - c
    mask = np.arange(n)[None, :] <= (start + np.arange(c))[:, None]
    q = case.q[b, :c].astype(F32).transpose(1, 0, 2)[None]
    out = mx.fast.scaled_dot_product_attention(
        q, case.k_dense[b : b + 1, :, :n], case.v_dense[b : b + 1, :, :n],
        scale=case.scale, mask=mx.array(mask),
    )  # fmt: skip
    return out[0].transpose(1, 0, 2)


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=["gqa", "mha", "qwen3"])
@pytest.mark.parametrize("bs", [4, 16])
def test_prefill_gather_causal_equals_explicit_lower_right_mask(geometry, bs, report):
    hq, n_kv, d = geometry
    # (context length, chunk): whole prompt, chunk after a cached prefix, chunk crossing
    # blocks, single row, chunk that ends on a block boundary
    segs = [(5 * bs + 3, 5 * bs + 3), (7 * bs, 2 * bs), (6 * bs + 5, bs + 9), (3 * bs + 1, 1)]
    segs.append((4 * bs, 3))
    lens, qlens = [n for n, _ in segs], [c for _, c in segs]
    case = make_case(41 + bs, lens, qlens, hq, n_kv, d, bs, F32, F32)
    outs = []
    for b, (n, c) in enumerate(segs):
        out = prefill_attention(
            case.q[b, :c], case.pool.k(0), case.pool.v(0), case.table[b], n - c,
            block_size=bs, scale=case.scale,
        )  # fmt: skip
        assert out.shape == (c, hq, d)
        outs.append(out)
    mx.eval(*outs, *case.pool.arrays())  # every segment in one graph with the lazy scatter
    worst = 0.0
    for b, out in enumerate(outs):
        got = np.array(out)
        assert np.isfinite(got).all()
        diff = float(np.abs(got - np.array(explicit_lower_right(case, b))).max())
        assert diff <= GATE, f"segment {segs[b]}: diff {diff}"
        ref64 = numpy_reference(case)[b, : qlens[b]]
        assert np.abs(got - ref64).max() <= 1e-5
        worst = max(worst, diff)
    report(f"prefill gather HQ{hq} KV{n_kv} D{d} BS{bs} fp32: max abs diff {worst:.2e}")


def test_prefill_gather_half_precision_and_mixed_pool():
    case = make_case(5, [200], [64], 16, 8, 128, 16, BF16, F16)
    out = prefill_attention(
        case.q[0], case.pool.k(0), case.pool.v(0), case.table[0], 136,
        block_size=16, scale=case.scale,
    )  # fmt: skip
    mx.eval(out, *case.pool.arrays())
    assert out.dtype == BF16
    got = np.array(out.astype(F32))
    assert np.isfinite(got).all()
    assert np.abs(got - np.array(explicit_lower_right(case, 0))).max() <= 3e-2


def test_gather_shape_errors():
    case = make_case(23, [8], [1], 4, 2, 16, 4, F32, F32)
    k, v = case.pool.k(0), case.pool.v(0)
    with pytest.raises(ValueError):
        gather_attention(case.q[:, :, :3], k, v, case.table, case.lens, block_size=4, scale=1.0)
    with pytest.raises(ValueError):
        gather_attention(case.q, k, v, case.table[0], case.lens, block_size=4, scale=1.0)
    with pytest.raises(ValueError):
        prefill_attention(case.q[0], k, v, case.table, 7, block_size=4, scale=1.0)
    with pytest.raises(ValueError):
        prefill_attention(case.q[0], k, v, case.table[0], 8, block_size=4, scale=1.0)
    mx.eval(*case.pool.arrays())
