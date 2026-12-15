"""Paged KV pool: one K and one V array per layer, shape [n_kv, num_blocks * block_size, head_dim],
allocated once and written in place by slot index.

A slot is `block * block_size + offset`. Which block belongs to which sequence is the allocator's
business (`core/blocks.py`); this module only stores and moves bytes.

In-place rules. A scatter into a pool array is done in place only if nothing else still needs the
old contents. Breaking a rule does not change any result, it silently costs a full copy of the
pool per step, so `tests/metal/test_pool_inplace.py` measures it.

- R1 `KVPool` is the only owner of the pool arrays. `k(layer)` and `v(layer)` hand them out for
  use inside the current step graph; callers must not keep them.
- R2 every step ends with exactly one `mx.eval(outputs, *pool.arrays())`.
- R3 no lazy array derived from a pool survives past that eval.
- R4 kernels and `mx.take` receive the pool array itself (row contiguous), never a transpose or
  a strided view, which would be copied in full before the read.

The pool dtype is independent of the weight dtype: K and V are cast on write. See
`default_pool_dtype` for how the default is chosen.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx

FP16_MAX = 65504.0


def slots_of(table: Sequence[int], start: int, end: int, block_size: int) -> list[int]:
    """Pool slots of positions [start, end) of a sequence with block table `table`."""
    if not 0 <= start <= end <= len(table) * block_size:
        raise ValueError(f"positions [{start}, {end}) outside a table of {len(table)} blocks")
    return [table[p // block_size] * block_size + p % block_size for p in range(start, end)]


def default_pool_dtype(weight_dtype: mx.Dtype) -> mx.Dtype:
    """Pool dtype used when none is asked for: the weight dtype.

    For bfloat16 weights a float16 pool is the measured alternative (Metal has no native
    bfloat16, so every pool read in the kernel is converted in software). The rule, fixed
    before measuring: float16 becomes the default only if the kernel is at least 10% faster at
    B8 T1024 and bf16 -> fp16 -> bf16 changes no K or V value captured from qwen3-0.6b.

    Outcome: the speed half holds in `results/provisional/kernel_dtype.json`, the exactness
    half does not. `tests/metal/test_pool_dtype.py` finds that about one captured value in
    100,000 is smaller than 2**-17 in magnitude, where float16 is coarser than bfloat16, and
    changes by up to 2**-25. So the float16 pool is not lossless, the default stays bfloat16,
    and a float16 pool remains available by passing the dtype to `KVPool`.
    """
    return weight_dtype


@dataclass(frozen=True)
class RoundTrip:
    """What casting an array to float16 and back does to it."""

    total: int
    changed: int  # values that differ after the round trip (includes the out-of-range ones)
    out_of_range: int  # finite values whose magnitude exceeds the largest float16
    max_abs_change: float  # largest |x - roundtrip(x)| among in-range values
    max_abs_changed: float  # largest |x| among in-range values that changed

    @property
    def lossless(self) -> bool:
        return self.changed == 0 and self.out_of_range == 0


def fp16_roundtrip(a: mx.array) -> RoundTrip:
    """Cast `a` to float16 and back to its own dtype and count what changed. A bfloat16 value
    survives unless its exponent is outside what float16 can hold: above 65504 it becomes inf,
    and below 2**-17 its 8 significant bits no longer fit the float16 subnormal grid."""
    x = a.astype(mx.float32)
    back = a.astype(mx.float16).astype(a.dtype).astype(mx.float32)
    finite = mx.isfinite(x)
    oor = finite & (mx.abs(x) > FP16_MAX)
    changed = finite & (back != x)
    in_range_changed = changed & ~oor
    delta = mx.where(in_range_changed, mx.abs(back - x), 0.0)
    mag = mx.where(in_range_changed, mx.abs(x), 0.0)
    n_changed, n_oor = mx.sum(changed), mx.sum(oor)
    d_max, m_max = mx.max(delta), mx.max(mag)
    mx.eval(n_changed, n_oor, d_max, m_max)
    return RoundTrip(
        total=a.size,
        changed=int(n_changed.item()),
        out_of_range=int(n_oor.item()),
        max_abs_change=float(d_max.item()),
        max_abs_changed=float(m_max.item()),
    )


class KVPool:
    def __init__(
        self,
        n_layers: int,
        n_kv_heads: int,
        head_dim: int,
        num_blocks: int,
        block_size: int,
        dtype: mx.Dtype,
    ):
        if min(n_layers, n_kv_heads, head_dim, num_blocks, block_size) < 1:
            raise ValueError("pool dimensions must be positive")
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.dtype = dtype
        self.num_slots = num_blocks * block_size
        shape = (n_kv_heads, self.num_slots, head_dim)
        self._k = [mx.zeros(shape, dtype=dtype) for _ in range(n_layers)]
        self._v = [mx.zeros(shape, dtype=dtype) for _ in range(n_layers)]
        mx.eval(*self._k, *self._v)

    @property
    def nbytes(self) -> int:
        per_array = self.n_kv_heads * self.num_slots * self.head_dim * self.dtype.size
        return 2 * self.n_layers * per_array

    def k(self, layer: int) -> mx.array:
        return self._k[layer]

    def v(self, layer: int) -> mx.array:
        return self._v[layer]

    def arrays(self) -> list[mx.array]:
        """Every pool array, for the single eval that ends a step (R2)."""
        return [*self._k, *self._v]

    def write(self, layer: int, slots: mx.array, k: mx.array, v: mx.array) -> None:
        """Scatter k and v ([N, n_kv, head_dim], any float dtype) into `slots` ([N] int32) of
        one layer. Lazy: it becomes part of the step graph. Slots must be unique within a step,
        because the order of duplicate scatter writes is not defined."""
        self._k[layer][:, slots] = k.transpose(1, 0, 2).astype(self.dtype)
        self._v[layer][:, slots] = v.transpose(1, 0, 2).astype(self.dtype)

    def read(self, layer: int, slots: mx.array) -> tuple[mx.array, mx.array]:
        """Gather k and v at `slots` as [N, n_kv, head_dim] in the pool dtype. The result is a
        lazy reader of the pool: evaluate it before the next write (R3)."""
        k = mx.take(self._k[layer], slots, axis=1).transpose(1, 0, 2)
        v = mx.take(self._v[layer], slots, axis=1).transpose(1, 0, 2)
        return k, v

    def copy_blocks(self, copies: Sequence[tuple[int, int, int]]) -> None:
        """Copy-on-write support: for each (source block, destination block, n) copy the first
        n slots, in every layer. The sources are read and evaluated before anything is written,
        so a write never has a pending reader of the old pool. Two evals; this path is rare."""
        if not copies:
            return
        bs = self.block_size
        src, dst = [], []
        for s, d, n in copies:
            if not (0 <= s < self.num_blocks and 0 <= d < self.num_blocks and 0 <= n <= bs):
                raise ValueError(f"bad block copy {(s, d, n)}")
            src.extend(range(s * bs, s * bs + n))
            dst.extend(range(d * bs, d * bs + n))
        if len(set(dst)) != len(dst):
            raise ValueError("a destination block appears twice")
        if not dst:
            return
        src_a, dst_a = mx.array(src, dtype=mx.int32), mx.array(dst, dtype=mx.int32)
        ks = [mx.take(a, src_a, axis=1) for a in self._k]
        vs = [mx.take(a, src_a, axis=1) for a in self._v]
        mx.eval(*ks, *vs)
        for layer in range(self.n_layers):
            self._k[layer][:, dst_a] = ks[layer]
            self._v[layer][:, dst_a] = vs[layer]
        del ks, vs
        mx.eval(*self._k, *self._v)
