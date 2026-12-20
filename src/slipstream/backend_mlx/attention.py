"""Attention paths.

`ContiguousKV` and `contiguous_attention` are the batch-1 reference: a growing K and V per layer
and fused SDPA. `paged_attention` reads K and V through a block table from the paged pool
(`kvpool.py`) with two JIT Metal kernels, and is checked against SDPA on the same data."""

from __future__ import annotations

import mlx.core as mx


class ContiguousKV:
    """Batch-1 reference cache: per layer K and V of shape [1, n_kv, T, D], grown by
    concatenation. `length` counts committed positions and advances once per forward."""

    def __init__(self, n_layers: int):
        self.k: list[mx.array | None] = [None] * n_layers
        self.v: list[mx.array | None] = [None] * n_layers
        self.length = 0

    def append(self, layer: int, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        """k, v: [N, n_kv, D] for the N new positions. Returns the full [1, n_kv, T, D] K and V."""
        k = k.transpose(1, 0, 2)[None]
        v = v.transpose(1, 0, 2)[None]
        if self.k[layer] is None:
            self.k[layer], self.v[layer] = k, v
        else:
            self.k[layer] = mx.concatenate([self.k[layer], k], axis=2)
            self.v[layer] = mx.concatenate([self.v[layer], v], axis=2)
        return self.k[layer], self.v[layer]

    def advance(self, n: int) -> None:
        self.length += n

    def arrays(self) -> list[mx.array]:
        return [a for a in self.k + self.v if a is not None]


def contiguous_attention(q: mx.array, k: mx.array, v: mx.array, scale: float) -> mx.array:
    """q: [N, HQ, D] for the last N positions of a sequence whose K, V are [1, n_kv, T, D]
    (T >= N). Causal; with N < T the mask is lower-right aligned, so row i sees T - N + i + 1
    keys. Returns [N, HQ * D]."""
    n = q.shape[0]
    qt = q.transpose(1, 0, 2)[None]
    out = mx.fast.scaled_dot_product_attention(
        qt, k, v, scale=scale, mask="causal" if n > 1 else None
    )
    return out[0].transpose(1, 0, 2).reshape(n, -1)


# Paged attention through the block table.
#
# Two Metal kernels with a softmax between them. Both read K or V straight from the pool array
# [n_kv, slots, D]: position t of sequence b lives in slot table[b, t / BS] * BS + t % BS.
# Template constants: G (query heads per KV head), HQ, D, BS, QN (query rows per sequence) and,
# for the second kernel, SPAN. A new combination compiles once; batch size, table width and
# pool size are read from the inputs and never recompile.

_SCORES_SRC = """
    uint t = thread_position_in_grid.x;
    uint hk = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;
    uint cmax = table_shape[1];
    uint tpad = cmax * BS;
    size_t ns = kpool_shape[1];
    int len = lens[b];
    int qn = qlens[b];
    float sc = scale[0];
    bool live = int(t) < len;
    size_t base = 0;
    if (live) base = (size_t(hk) * ns + size_t(table[b * cmax + t / BS]) * BS + (t % BS)) * D;
    for (int i = 0; i < QN; ++i) {
        // Row i of sequence b sits at position len - qn + i and sees every t up to itself.
        bool valid = i < qn;
        bool vis = live && valid && int(t) <= len - qn + i;
        for (int g = 0; g < G; ++g) {
            size_t row = (size_t(b) * QN + i) * HQ + hk * G + g;
            // Hidden positions get -inf. Rows past qlens[b] get 0 everywhere, so their softmax
            // stays finite; their output is discarded by the caller.
            float s = valid ? -INFINITY : 0.0f;
            if (vis) {
                size_t qo = row * D;
                float acc = 0.0f;
                for (int d = 0; d < D; ++d) acc += float(q[qo + d]) * float(kpool[base + d]);
                s = acc * sc;
            }
            scores[row * tpad + t] = s;
        }
    }
"""

_WSUM_SRC = """
    uint d = thread_position_in_grid.x;
    uint c = thread_position_in_grid.y;
    uint r = thread_position_in_grid.z;  // (b, i, hq) flattened
    uint hq = r % HQ;
    uint b = r / (HQ * QN);
    uint hk = hq / G;
    uint cmax = table_shape[1];
    uint tpad = cmax * BS;
    uint nc = (cmax + SPAN - 1) / SPAN;
    size_t ns = vpool_shape[1];
    int len = lens[b];
    float acc = 0.0f;
    for (int j = 0; j < SPAN; ++j) {
        int cb = int(c) * SPAN + j;
        int n = clamp(len - cb * BS, 0, BS);
        if (n == 0) break;
        size_t base = (size_t(hk) * ns + size_t(table[b * cmax + cb]) * BS) * D + d;
        size_t po = size_t(r) * tpad + cb * BS;
        for (int t = 0; t < n; ++t) acc += p[po + t] * float(vpool[base + size_t(t) * D]);
    }
    part[(size_t(r) * nc + c) * D + d] = acc;
"""

_scores_kernel = mx.fast.metal_kernel(
    name="paged_scores",
    input_names=["q", "kpool", "table", "lens", "qlens", "scale"],
    output_names=["scores"],
    source=_SCORES_SRC,
)
_wsum_kernel = mx.fast.metal_kernel(
    name="paged_wsum",
    input_names=["p", "vpool", "table", "lens"],
    output_names=["part"],
    source=_WSUM_SRC,
)
_scale_arrays: dict[float, mx.array] = {}


def _scale_array(scale: float) -> mx.array:
    a = _scale_arrays.get(scale)
    if a is None:
        a = _scale_arrays[scale] = mx.array([scale], dtype=mx.float32)
    return a


def check_block_tables(table, lens, qlens, block_size: int, num_slots: int) -> None:
    """Validate kernel inputs given as nested lists or numpy arrays. The kernels do no bounds
    checks, and a bad table reads other sequences' slots without any error, so callers that
    build tables by hand (tests, benchmarks, debug runs) call this first."""
    num_blocks = num_slots // block_size
    if len(table) != len(lens) or len(lens) != len(qlens):
        raise ValueError("table, lens and qlens must have one entry per sequence")
    for b, (row, n, qn) in enumerate(zip(table, lens, qlens, strict=True)):
        n, qn = int(n), int(qn)
        if not 1 <= qn <= n:
            raise ValueError(f"sequence {b}: need 1 <= qlen <= len, got qlen {qn}, len {n}")
        used = -(-n // block_size)
        if used > len(row):
            raise ValueError(f"sequence {b}: len {n} needs {used} blocks, table has {len(row)}")
        for c in range(used):
            if not 0 <= int(row[c]) < num_blocks:
                raise ValueError(f"sequence {b}: block {int(row[c])} outside the pool")


def paged_attention(
    q: mx.array,
    kpool: mx.array,
    vpool: mx.array,
    table: mx.array,
    lens: mx.array,
    qlens: mx.array | None = None,
    *,
    block_size: int,
    scale: float,
    span: int = 4,
    tg_scores: int = 64,
    tg_wsum: int = 128,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Causal attention for the last rows of B sequences, read through the block table.

    q      [B, QN, HQ, D], any float dtype: up to QN query rows per sequence.
    kpool, vpool  [n_kv, slots, D], the pool arrays themselves (rule R4), any float dtype.
    table  [B, cmax] int32: block ids per sequence. Entries past a sequence's last block are
           never read.
    lens   [B] int32: context length of each sequence, counting its query rows, whose K and V
           must already be in the pool (scattered earlier in the same graph is fine).
    qlens  [B] int32: valid query rows per sequence, 1 <= qlens[b] <= QN (default: all QN).
           Row i of sequence b is position lens[b] - qlens[b] + i and sees positions up to and
           including itself.

    Returns [B, QN, HQ, D] in `out_dtype` (default: q's dtype). Rows i >= qlens[b] hold finite
    values with no meaning. All arithmetic is float32 whatever the input dtypes are; with
    `out_dtype=mx.float32` nothing is rounded on the way out.

    Tuning (no effect on the result): `span` blocks per thread of the second kernel,
    `tg_scores` and `tg_wsum` threads per threadgroup (x dimension) of the two kernels.
    """
    bsz, qn, hq, d = q.shape
    n_kv = kpool.shape[0]
    if hq % n_kv or kpool.shape[2] != d or vpool.shape != kpool.shape:
        raise ValueError(f"q {q.shape} does not fit pools {kpool.shape}, {vpool.shape}")
    if table.ndim != 2 or table.shape[0] != bsz or lens.shape != (bsz,):
        raise ValueError(f"table {table.shape} or lens {lens.shape} does not fit batch {bsz}")
    if kpool.shape[1] % block_size or span < 1 or tg_scores < 1 or tg_wsum < 1:
        raise ValueError("pool slots must be a multiple of block_size; span, tg_* positive")
    if qlens is None:
        qlens = mx.full((bsz,), qn, dtype=mx.int32)
    cmax = table.shape[1]
    tpad = cmax * block_size
    nc = (cmax + span - 1) // span
    template = [("G", hq // n_kv), ("HQ", hq), ("D", d), ("BS", block_size), ("QN", qn)]
    (scores,) = _scores_kernel(
        inputs=[q.astype(mx.float32), kpool, table, lens, qlens, _scale_array(scale)],
        template=template,
        grid=(tpad, n_kv, bsz),
        threadgroup=(tg_scores, 1, 1),
        output_shapes=[(bsz, qn, hq, tpad)],
        output_dtypes=[mx.float32],
    )
    p = mx.softmax(scores, axis=-1)
    (part,) = _wsum_kernel(
        inputs=[p, vpool, table, lens],
        template=[*template, ("SPAN", span)],
        grid=(d, nc, bsz * qn * hq),
        threadgroup=(tg_wsum, 1, 1),
        output_shapes=[(bsz, qn, hq, nc, d)],
        output_dtypes=[mx.float32],
    )
    return mx.sum(part, axis=3).astype(out_dtype if out_dtype is not None else q.dtype)


# Largest query-row count per sequence that goes to the kernel; above it the batched gather is
# cheaper. Set from the QN sweep of bench/micro/paged_attn.py (results/provisional/
# paged_attn.json, kernel attention cost against gather summed over B8 T1024 and
# B8 1x4096+7x256): float16 pool QN 1/2/5/9 at 0.35/0.50/0.83/1.17 of gather, bfloat16 pool
# at 0.51/0.85/1.25/1.55. The bfloat16 value was rechecked by the interleaved A/B of
# bench/micro/perf_ab.py (results/provisional/perf_ab.json, item 3b): at QN 2 kernel and gather
# tie (overlapping IQRs) and from QN 3 the gather wins, so it stays 2. To be re-measured on a
# quiet machine.
KERNEL_MAX_Q = {"float16": 5, "bfloat16": 2, "float32": 2}


def default_kernel_max_q(pool_dtype: mx.Dtype) -> int:
    """`kernel_max_q` for a pool dtype. float32 was not swept and takes the bfloat16 value
    (the more conservative of the two)."""
    name = {mx.float16: "float16", mx.bfloat16: "bfloat16", mx.float32: "float32"}.get(pool_dtype)
    if name is None:
        raise ValueError(f"no kernel_max_q for pool dtype {pool_dtype}")
    return KERNEL_MAX_Q[name]


# Gather paths: copy the needed slots out of the pool with `mx.take`, then fused SDPA.
#
# The pool [n_kv, slots, D] is read as a flat [n_kv * slots, D] array (a reshape of a row
# contiguous array, so no copy) with indices `hk * slots + slot`, which gives K and V directly in
# the [B, n_kv, T, D] layout SDPA wants. Gathered K and V are cast to q's dtype when the pool
# dtype differs, because SDPA takes one dtype.


def slot_matrix(
    table: mx.array, lens: mx.array, *, block_size: int, width: int | None = None
) -> mx.array:
    """[B, width] int32 pool slots: entry (b, t) is the slot of position t of sequence b.
    Positions at or past lens[b] map to the slot of position 0, so a gather never reads a
    table padding entry or a block the sequence does not own. Default width: table width
    times block_size."""
    if width is None:
        width = table.shape[1] * block_size
    pos = mx.arange(width, dtype=mx.int32)[None, :]
    pos = mx.where(pos < lens[:, None], pos, 0)
    blocks = mx.take_along_axis(table, pos // block_size, axis=1)
    return blocks * block_size + pos % block_size


def _gather_kv(pool: mx.array, slots: mx.array, dtype: mx.Dtype) -> mx.array:
    """pool [n_kv, ns, D], slots [..., T] -> [..., n_kv, T, D] in `dtype`."""
    n_kv, ns, d = pool.shape
    heads = (mx.arange(n_kv, dtype=mx.int32) * ns)[:, None]
    idx = slots[..., None, :] + heads  # [..., n_kv, T]
    out = mx.take(pool.reshape(n_kv * ns, d), idx, axis=0)
    return out if out.dtype == dtype else out.astype(dtype)


def gather_attention(
    q: mx.array,
    kpool: mx.array,
    vpool: mx.array,
    table: mx.array,
    lens: mx.array,
    qlens: mx.array | None = None,
    *,
    block_size: int,
    scale: float,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Same contract as `paged_attention` (q [B, QN, HQ, D] -> [B, QN, HQ, D]), computed by a
    batched gather of every sequence's context into a padded [B, n_kv, T, D] copy, T = table
    width times block_size, then fused SDPA with a bool mask. Row i of sequence b sees
    positions up to lens[b] - qlens[b] + i. Rows i >= qlens[b] get the mask of the last valid
    row, so they stay finite; their output has no meaning."""
    bsz, qn, hq, d = q.shape
    n_kv = kpool.shape[0]
    if hq % n_kv or kpool.shape[2] != d or vpool.shape != kpool.shape:
        raise ValueError(f"q {q.shape} does not fit pools {kpool.shape}, {vpool.shape}")
    if table.ndim != 2 or table.shape[0] != bsz or lens.shape != (bsz,):
        raise ValueError(f"table {table.shape} or lens {lens.shape} does not fit batch {bsz}")
    if kpool.shape[1] % block_size:
        raise ValueError("pool slots must be a multiple of block_size")
    if qlens is None:
        qlens = mx.full((bsz,), qn, dtype=mx.int32)
    width = table.shape[1] * block_size
    slots = slot_matrix(table, lens, block_size=block_size, width=width)
    kg = _gather_kv(kpool, slots, q.dtype)
    vg = _gather_kv(vpool, slots, q.dtype)
    i = mx.minimum(mx.arange(qn, dtype=mx.int32)[None, :], qlens[:, None] - 1)  # [B, QN]
    limit = (lens - qlens)[:, None] + i
    mask = mx.arange(width, dtype=mx.int32)[None, None, :] <= limit[:, :, None]  # [B, QN, T]
    out = mx.fast.scaled_dot_product_attention(
        q.transpose(0, 2, 1, 3), kg, vg, scale=scale, mask=mask[:, None]
    )
    out = out.transpose(0, 2, 1, 3)
    return out if out_dtype is None else out.astype(out_dtype)


def prefill_attention(
    q: mx.array,
    kpool: mx.array,
    vpool: mx.array,
    table: mx.array,
    start: int,
    *,
    block_size: int,
    scale: float,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """One prefill segment: q [C, HQ, D] holds positions start .. start + C - 1 of a sequence
    whose block table is `table` [nblocks] int32. Their K and V must already be in the pool
    (scattered earlier in the same graph is fine). Gathers the start + C context slots, then
    fused SDPA with mask "causal", which MLX aligns lower right when C < start + C, so row i
    sees positions 0 .. start + i. Returns [C, HQ, D] in out_dtype (default q's dtype)."""
    c, hq, d = q.shape
    n_kv = kpool.shape[0]
    if hq % n_kv or kpool.shape[2] != d or vpool.shape != kpool.shape:
        raise ValueError(f"q {q.shape} does not fit pools {kpool.shape}, {vpool.shape}")
    n = start + c
    if table.ndim != 1 or start < 0 or n > table.shape[0] * block_size:
        raise ValueError(f"table {table.shape} does not cover positions [0, {n})")
    pos = mx.arange(n, dtype=mx.int32)
    slots = table[pos // block_size] * block_size + pos % block_size
    kg = _gather_kv(kpool, slots, q.dtype)[None]
    vg = _gather_kv(vpool, slots, q.dtype)[None]
    out = mx.fast.scaled_dot_product_attention(
        q.transpose(1, 0, 2)[None], kg, vg, scale=scale, mask="causal" if c > 1 else None
    )
    out = out[0].transpose(1, 0, 2)
    return out if out_dtype is None else out.astype(out_dtype)
