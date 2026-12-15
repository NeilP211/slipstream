"""Attention paths. This module holds the contiguous batch-1 reference: a growing K and V
per layer and fused SDPA. The paged paths are built on top of it and are checked against it."""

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
