"""O7: the block-table kernel equals fused SDPA on the same data.

Random K, V and q; ragged lengths; fragmented tables; one to five query rows per sequence;
GQA and non-GQA geometry; float32, float16 and bfloat16 queries; pool dtype equal to and
different from the query dtype. Every slot the kernel must not read holds NaN.

Gates. float32 inputs: max abs diff at most 1e-5. Half-precision inputs: the kernel's float32
output before the final cast against float32 SDPA on the same inputs upcast, at most 1e-4;
after the cast, within 2 units in the last place of the output dtype at the reference
magnitude. No NaN or inf anywhere, including the rows past qlens.
"""

import mlx.core as mx
import numpy as np
import pytest
from paged_helpers import make_case, numpy_reference, sdpa_reference, ulp, valid_rows

from slipstream.backend_mlx.attention import check_block_tables, paged_attention

pytestmark = pytest.mark.metal

F32, F16, BF16 = mx.float32, mx.float16, mx.bfloat16
GEOMETRIES = [(6, 2, 32), (4, 4, 16)]  # (query heads, KV heads, head dim): GQA and not
DTYPES = [(F32, F32), (F16, F16), (BF16, BF16), (BF16, F16), (F32, F16), (F16, BF16)]
FP32_GATE, PRECAST_GATE, ULP_GATE = 1e-5, 1e-4, 2.0


def name(dtype) -> str:
    return str(dtype).rsplit(".", 1)[-1]


def ragged(rng, bsz: int, qn: int, bs: int) -> tuple[list[int], list[int]]:
    """Lengths that cover the edge cases: a full last block, more than one SPAN of blocks, and
    (when the batch is big enough) a sequence that is nothing but its query rows."""
    qlens = [qn] + [int(rng.integers(1, qn + 1)) for _ in range(bsz - 1)]
    lens = [9 * bs] + [int(rng.integers(qn, 11 * bs)) for _ in range(bsz - 1)]
    if bsz >= 3:
        lens[1] = qlens[1]
        lens[2] = 5 * bs + 1
    return [max(n, q) for n, q in zip(lens, qlens, strict=True)], qlens


def run(case, out_dtype=None, span=4) -> mx.array:
    out = paged_attention(
        case.q,
        case.pool.k(0),
        case.pool.v(0),
        case.table,
        case.lens,
        case.qlens,
        block_size=case.block_size,
        scale=case.scale,
        span=span,
        out_dtype=out_dtype,
    )
    mx.eval(out, *case.pool.arrays())
    return out


def compare(case, q_dtype) -> tuple[float, float]:
    """Returns (max abs diff before the cast, max error after the cast in ulp of q_dtype)."""
    rows = valid_rows(case)
    ref = np.array(sdpa_reference(case))
    raw = np.array(run(case, out_dtype=F32))
    assert np.isfinite(raw).all(), "kernel wrote NaN or inf"
    assert np.isfinite(ref[rows]).all()
    d_raw = float(np.abs(raw - ref)[rows].max())
    if q_dtype == F32:
        return d_raw, 0.0
    cast = run(case)
    assert cast.dtype == q_dtype
    cast = np.array(cast.astype(F32))
    assert np.isfinite(cast).all()
    return d_raw, float((np.abs(cast - ref) / ulp(ref, q_dtype))[rows].max())


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=["gqa", "mha"])
@pytest.mark.parametrize("bs", [4, 16])
@pytest.mark.parametrize("dtypes", DTYPES, ids=lambda p: f"q-{name(p[0])}-pool-{name(p[1])}")
def test_o7_kernel_equals_sdpa(geometry, bs, dtypes, report):
    hq, n_kv, d = geometry
    q_dtype, pool_dtype = dtypes
    rng = np.random.default_rng(1000 * hq + bs)
    worst_raw, worst_ulp = 0.0, 0.0
    for bsz in (1, 3, 8):
        for qn in (1, 2, 5):
            lens, qlens = ragged(rng, bsz, qn, bs)
            case = make_case(
                seed=31 * bsz + qn, lens=lens, qlens=qlens, hq=hq, n_kv=n_kv, d=d, bs=bs,
                q_dtype=q_dtype, pool_dtype=pool_dtype,
            )  # fmt: skip
            d_raw, d_ulp = compare(case, q_dtype)
            where = f"B{bsz} QN{qn} lens {lens} qlens {qlens}"
            gate = FP32_GATE if q_dtype == pool_dtype == F32 else PRECAST_GATE
            assert d_raw <= gate, f"{where}: float32 diff {d_raw} above {gate}"
            assert d_ulp <= ULP_GATE, f"{where}: {d_ulp} ulp after the cast"
            worst_raw, worst_ulp = max(worst_raw, d_raw), max(worst_ulp, d_ulp)
    report(
        f"O7 HQ{hq} KV{n_kv} D{d} BS{bs} q {name(q_dtype)} pool {name(pool_dtype)}: before "
        f"cast {worst_raw:.2e}, after cast {worst_ulp:.2f} ulp (max over 9 shapes)"
    )


@pytest.mark.parametrize("dtype", [F32, F16, BF16])
@pytest.mark.parametrize("qn", [1, 5])
def test_o7_model_geometry(dtype, qn, report):
    # Qwen3-0.6B attention shape: 16 query heads on 8 KV heads, head dim 128, block size 16.
    lens = [300, 17, 256, 129, 64, 33, 200, 5]
    qlens = [qn, 1, qn, 1, qn, 1, qn, qn]
    case = make_case(7, lens, qlens, 16, 8, 128, 16, dtype, dtype)
    d_raw, d_ulp = compare(case, dtype)
    report(
        f"O7 HQ16 KV8 D128 BS16 B8 QN{qn} {name(dtype)}: before cast {d_raw:.2e}, "
        f"after cast {d_ulp:.2f} ulp"
    )
    assert d_raw <= (FP32_GATE if dtype == F32 else PRECAST_GATE)
    assert d_ulp <= ULP_GATE


@pytest.mark.parametrize("geometry", GEOMETRIES, ids=["gqa", "mha"])
def test_kernel_equals_float64_loops(geometry):
    # A reference that shares no code with MLX attention, so the mask rule and the GQA head
    # mapping are checked against something other than SDPA.
    hq, n_kv, d = geometry
    case = make_case(3, [37, 5, 16, 2], [5, 5, 3, 2], hq, n_kv, d, 4, F32, F32)
    rows = valid_rows(case)
    got = np.array(run(case))
    ref = numpy_reference(case)
    assert np.abs(got - ref)[rows].max() <= FP32_GATE
    assert np.abs(np.array(sdpa_reference(case)) - ref)[rows].max() <= FP32_GATE


def test_each_row_sees_exactly_its_prefix():
    # Changing K and V at position p must change row i iff p <= len - qlen + i.
    lens, qlens, bs = [23], [4], 4
    base = make_case(5, lens, qlens, 4, 2, 16, bs, F32, F32, lazy_tail=False)
    ref = np.array(run(base))
    for p in (0, 18, 19, 20, 21, 22):
        case = make_case(5, lens, qlens, 4, 2, 16, bs, F32, F32, lazy_tail=False)
        slot = mx.array([case.table_py[0][p // bs] * bs + p % bs], dtype=mx.int32)
        big = mx.full((1, 2, 16), 3.0)
        case.pool.write(0, slot, big, big)
        moved = np.abs(np.array(run(case)) - ref)[0].max(axis=(1, 2)) > 1e-3
        expect = np.array([p <= lens[0] - qlens[0] + i for i in range(qlens[0])])
        assert (moved == expect).all(), f"position {p}: rows changed {moved}, expected {expect}"


def test_rows_past_qlens_are_finite_and_ignored():
    case = make_case(11, [40, 9, 21], [5, 1, 2], 6, 2, 32, 4, F16, F16)
    out = np.array(run(case, out_dtype=F32))
    assert np.isfinite(out).all()
    # Garbage in the unused query rows must not reach the valid ones.
    rows = valid_rows(case)
    noise = mx.where(mx.array(rows)[:, :, None, None], case.q, 1e4 * mx.ones_like(case.q))
    case.q = noise.astype(F16)
    again = np.array(run(case, out_dtype=F32))
    assert np.isfinite(again).all()
    assert (again[rows] == out[rows]).all()


def test_wider_table_and_other_spans_give_the_same_answer():
    lens, qlens = [70, 12, 33], [2, 2, 1]
    tight = make_case(13, lens, qlens, 6, 2, 32, 4, F32, F32)
    wide = make_case(13, lens, qlens, 6, 2, 32, 4, F32, F32, extra_cols=7)
    rows = valid_rows(tight)
    ref = np.array(run(tight))
    assert np.abs(np.array(run(wide)) - ref)[rows].max() <= 1e-6
    for span in (1, 3, 64):
        again = make_case(13, lens, qlens, 6, 2, 32, 4, F32, F32)
        assert np.abs(np.array(run(again, span=span)) - ref)[rows].max() <= 1e-6


def test_default_qlens_means_every_row():
    case = make_case(17, [30, 30], [3, 3], 4, 4, 16, 4, F32, F32)
    a = paged_attention(
        case.q, case.pool.k(0), case.pool.v(0), case.table, case.lens, None,
        block_size=4, scale=case.scale,
    )  # fmt: skip
    b = run(case)
    assert float(mx.max(mx.abs(a - b))) == 0.0


def test_shared_blocks_read_the_same_data():
    # Two sequences whose tables point at the same leading blocks (a shared prefix).
    case = make_case(19, [40, 24], [1, 1], 6, 2, 32, 4, F32, F32, lazy_tail=False)
    table = [list(r) for r in case.table_py]
    table[1][:6] = table[0][:6]
    case.table = mx.array(table, dtype=mx.int32)
    out = np.array(run(case))
    k, v = np.array(case.k_dense), np.array(case.v_dense)
    k[1, :, :24], v[1, :, :24] = k[0, :, :24], v[0, :, :24]
    case.k_dense, case.v_dense = mx.array(k), mx.array(v)
    assert np.abs(out - np.array(sdpa_reference(case))).max() <= FP32_GATE


def test_check_block_tables_rejects_bad_inputs():
    check_block_tables([[0, 1]], [8], [1], 4, 8)
    for table, lens, qlens in (
        ([[0, 1]], [9], [1]),  # needs a third block
        ([[0, 2]], [8], [1]),  # block outside the pool
        ([[0, 1]], [8], [0]),  # no query row
        ([[0, 1]], [2], [3]),  # more query rows than context
        ([[0, 1]], [8, 8], [1, 1]),  # one table row for two sequences
    ):
        with pytest.raises(ValueError):
            check_block_tables(table, lens, qlens, 4, 8)


def test_shape_errors():
    case = make_case(23, [8], [1], 4, 2, 16, 4, F32, F32)
    k, v = case.pool.k(0), case.pool.v(0)
    with pytest.raises(ValueError):
        paged_attention(case.q[:, :, :3], k, v, case.table, case.lens, block_size=4, scale=1.0)
    with pytest.raises(ValueError):
        paged_attention(case.q, k, v, case.table, case.lens, block_size=3, scale=1.0)
    with pytest.raises(ValueError):
        paged_attention(case.q, k, v, case.table[0], case.lens, block_size=4, scale=1.0)
    mx.eval(*case.pool.arrays())
