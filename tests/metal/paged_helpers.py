"""Builders shared by the paged attention and pool tests: a pool with fragmented block tables
whose unused slots are NaN, and dense references for the same data."""

from dataclasses import dataclass

import mlx.core as mx
import numpy as np

from slipstream.backend_mlx.attention import check_block_tables
from slipstream.backend_mlx.kvpool import KVPool, slots_of

MANTISSA_BITS = {mx.float16: 10, mx.bfloat16: 7}
MIN_EXPONENT = {mx.float16: -14, mx.bfloat16: -126}


@dataclass
class Case:
    pool: KVPool
    q: mx.array  # [B, QN, HQ, D] in the query dtype
    table: mx.array  # [B, cmax] int32
    lens: mx.array
    qlens: mx.array
    lens_py: list[int]
    qlens_py: list[int]
    table_py: list[list[int]]
    k_dense: mx.array  # [B, n_kv, tpad, D] float32: what the pool holds, zero past each length
    v_dense: mx.array
    scale: float
    block_size: int


def poison(pool: KVPool) -> None:
    """Fill every slot of every layer with NaN, so any read of a slot that was not written
    afterwards shows up in the output."""
    nan = mx.full((pool.num_slots, pool.n_kv_heads, pool.head_dim), float("nan"))
    slots = mx.arange(pool.num_slots, dtype=mx.int32)
    for layer in range(pool.n_layers):
        pool.write(layer, slots, nan, nan)
    mx.eval(*pool.arrays())


def make_case(
    seed: int,
    lens: list[int],
    qlens: list[int],
    hq: int,
    n_kv: int,
    d: int,
    bs: int,
    q_dtype: mx.Dtype,
    pool_dtype: mx.Dtype,
    extra_cols: int = 0,
    lazy_tail: bool = True,
) -> Case:
    """One layer, B sequences. Blocks are handed out from a shuffled free list, so tables are
    fragmented and interleaved. Table entries past a sequence's last block point at a spare
    block that stays NaN, as do the unwritten slots of each last block. K and V are drawn in
    the query dtype (the model's dtype) and cast by the pool on write. With `lazy_tail` the
    last qlens[b] rows are scattered in the same graph as the attention call that follows."""
    rng = np.random.default_rng(seed)
    bsz, qn = len(lens), max(qlens)
    blocks = [-(-n // bs) for n in lens]
    cmax = max(blocks) + extra_cols
    spare = 3
    num_blocks = sum(blocks) + spare
    perm = rng.permutation(num_blocks).tolist()
    pad_block = perm.pop()
    table_py, at = [], 0
    for nb in blocks:
        table_py.append(perm[at : at + nb] + [pad_block] * (cmax - nb))
        at += nb
    pool = KVPool(1, n_kv, d, num_blocks, bs, pool_dtype)
    check_block_tables(table_py, lens, qlens, bs, pool.num_slots)
    poison(pool)

    tpad = cmax * bs
    k_dense = np.zeros((bsz, n_kv, tpad, d), np.float32)
    v_dense = np.zeros((bsz, n_kv, tpad, d), np.float32)
    tail = []
    for b, n in enumerate(lens):
        k = mx.array(rng.normal(size=(n, n_kv, d)).astype(np.float32)).astype(q_dtype)
        v = mx.array((0.5 * rng.normal(size=(n, n_kv, d))).astype(np.float32)).astype(q_dtype)
        stored_k = k.astype(pool_dtype).astype(mx.float32)
        stored_v = v.astype(pool_dtype).astype(mx.float32)
        k_dense[b, :, :n] = np.array(stored_k).transpose(1, 0, 2)
        v_dense[b, :, :n] = np.array(stored_v).transpose(1, 0, 2)
        slots = slots_of(table_py[b], 0, n, bs)
        cut = n - qlens[b] if lazy_tail else n
        if cut:
            pool.write(0, mx.array(slots[:cut], dtype=mx.int32), k[:cut], v[:cut])
        if cut < n:
            tail.append((slots[cut:], k[cut:], v[cut:]))
    mx.eval(*pool.arrays())
    if tail:  # one scatter for the new rows of every sequence, left lazy for the caller's eval
        slots = mx.array([s for t in tail for s in t[0]], dtype=mx.int32)
        pool.write(
            0, slots, mx.concatenate([t[1] for t in tail]), mx.concatenate([t[2] for t in tail])
        )
    q = mx.array(rng.normal(size=(bsz, qn, hq, d)).astype(np.float32)).astype(q_dtype)
    return Case(
        pool=pool,
        q=q,
        table=mx.array(table_py, dtype=mx.int32),
        lens=mx.array(lens, dtype=mx.int32),
        qlens=mx.array(qlens, dtype=mx.int32),
        lens_py=list(lens),
        qlens_py=list(qlens),
        table_py=table_py,
        k_dense=mx.array(k_dense),
        v_dense=mx.array(v_dense),
        scale=d**-0.5,
        block_size=bs,
    )


def valid_rows(case: Case) -> np.ndarray:
    """[B, QN] bool: which query rows carry a real query."""
    qn = case.q.shape[1]
    return np.arange(qn)[None, :] < np.array(case.qlens_py)[:, None]


def sdpa_reference(case: Case) -> mx.array:
    """float32 fused SDPA on the dense copy of the same data with an explicit bool mask.
    Returns [B, QN, HQ, D]; rows past qlens[b] are given a full mask and must be ignored."""
    bsz, qn = case.q.shape[0], case.q.shape[1]
    tpad = case.k_dense.shape[2]
    lens, qlens = np.array(case.lens_py), np.array(case.qlens_py)
    t = np.arange(tpad)[None, None, :]
    i = np.arange(qn)[None, :, None]
    limit = (lens - qlens)[:, None, None] + i
    mask = (t <= limit) | (i >= qlens[:, None, None])
    assert mask.shape == (bsz, qn, tpad)
    out = mx.fast.scaled_dot_product_attention(
        case.q.astype(mx.float32).transpose(0, 2, 1, 3),
        case.k_dense,
        case.v_dense,
        scale=case.scale,
        mask=mx.array(mask)[:, None],
    )
    return out.transpose(0, 2, 1, 3)


def numpy_reference(case: Case) -> np.ndarray:
    """float64 attention written out with loops, independent of any MLX attention code."""
    q = np.array(case.q.astype(mx.float32)).astype(np.float64)
    k = np.array(case.k_dense).astype(np.float64)
    v = np.array(case.v_dense).astype(np.float64)
    bsz, qn, hq, d = q.shape
    g = hq // k.shape[1]
    out = np.zeros((bsz, qn, hq, d))
    for b in range(bsz):
        for i in range(case.qlens_py[b]):
            visible = case.lens_py[b] - case.qlens_py[b] + i + 1
            for h in range(hq):
                s = (k[b, h // g, :visible] @ q[b, i, h]) * case.scale
                w = np.exp(s - s.max())
                out[b, i, h] = (w / w.sum()) @ v[b, h // g, :visible]
    return out


def ulp(ref: np.ndarray, dtype: mx.Dtype) -> np.ndarray:
    """Spacing of `dtype` at the magnitude of each float32 reference value."""
    e = np.floor(np.log2(np.maximum(np.abs(ref.astype(np.float64)), 2.0 ** MIN_EXPONENT[dtype])))
    return 2.0 ** (e - MANTISSA_BITS[dtype])
