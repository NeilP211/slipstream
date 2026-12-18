"""In-graph sampling for the sampled rows of a step.

Per row: `p = softmax(logits / T)`, then the optional top-k and top-p filters, then the token is
read off the cumulative distribution in vocabulary order at the row's uniform `u` (inverse CDF),
so a row's token depends only on its own logits and its own `u`. Rows with `T == 0` take
`argmax(logits)`.

Filter order: top-k first (the k most probable tokens are kept, exactly k of them), then top-p
on the renormalized result (the shortest most-probable-first run of tokens whose mass reaches
top_p), then renormalize. `top_k == 0` and `top_p == 1` mean no filter. The sort that both
filters need runs only when some sampled row asks for one.

`inverse_cdf` follows `core/specmath.inverse_cdf`: `sum(cumsum(p) <= u)`, clipped to the last
token with nonzero probability, so float32 rounding in the total mass can never pick a token
that a filter removed.
"""

from __future__ import annotations

from collections.abc import Sequence

import mlx.core as mx


def greedy(logits: mx.array) -> mx.array:
    return mx.argmax(logits, axis=-1).astype(mx.int32)


def processed_probs(
    logits: mx.array,
    temperature: mx.array,
    top_k: mx.array | None = None,
    top_p: mx.array | None = None,
) -> mx.array:
    """Post-temperature, post-filter distributions. logits [R, V] float32; temperature [R]
    (rows with T <= 0 are computed at T = 1; the caller overrides them); top_k [R] int32 or
    None; top_p [R] float32 or None. Returns float32 [R, V] in vocabulary order."""
    t = mx.where(temperature > 0, temperature, 1.0)
    p = mx.softmax(logits / t[:, None], axis=-1)
    if top_k is None and top_p is None:
        return p
    v = p.shape[-1]
    order = mx.argsort(-p, axis=-1)
    ps = mx.take_along_axis(p, order, axis=-1)  # most probable first
    rank = mx.arange(v, dtype=mx.int32)[None, :]
    if top_k is not None:
        k = mx.where(top_k > 0, top_k, v)
        ps = mx.where(rank < k[:, None], ps, 0.0)
        ps = ps / mx.sum(ps, axis=-1, keepdims=True)
    if top_p is not None:
        before = mx.cumsum(ps, axis=-1) - ps  # mass of the more probable tokens
        tp = top_p[:, None]
        keep = (before < tp) | (tp >= 1.0) | (rank == 0)
        ps = mx.where(keep, ps, 0.0)
        ps = ps / mx.sum(ps, axis=-1, keepdims=True)
    inverse = mx.argsort(order, axis=-1)
    return mx.take_along_axis(ps, inverse, axis=-1)


def inverse_cdf(p: mx.array, u: mx.array) -> mx.array:
    """Token per row of p [R, V] at uniforms u [R]: the count of cumulative sums at or below u,
    clipped to the last token with nonzero probability. Returns int32 [R]."""
    v = p.shape[-1]
    idx = mx.sum(mx.cumsum(p, axis=-1) <= u[:, None], axis=-1)
    last = mx.max(mx.where(p > 0, mx.arange(v, dtype=mx.int32)[None, :], 0), axis=-1)
    return mx.minimum(idx, last).astype(mx.int32)


def sample(
    logits: mx.array,
    temperature: Sequence[float],
    top_k: Sequence[int],
    top_p: Sequence[float],
    u: Sequence[float],
    *,
    want_probs: bool = False,
) -> tuple[mx.array, mx.array | None]:
    """Lazy tokens (int32 [R]) for logits [R, V] with one parameter set and one uniform per
    row. With `want_probs` the processed distributions [R, V] are returned too (rows with
    T == 0 hold the unfiltered softmax at T = 1)."""
    r, v = logits.shape
    if not (len(temperature) == len(top_k) == len(top_p) == len(u) == r):
        raise ValueError("need one temperature, top_k, top_p and u per row")
    hot = [t > 0 for t in temperature]
    if not any(hot) and not want_probs:
        return greedy(logits), None
    filtered = [h and (0 < k < v or tp < 1.0) for h, k, tp in zip(hot, top_k, top_p, strict=True)]
    t = mx.array(temperature, dtype=mx.float32)
    k_arr = p_arr = None
    if any(filtered):
        k_arr = mx.array([k if f else 0 for k, f in zip(top_k, filtered, strict=True)], mx.int32)
        p_arr = mx.array(
            [tp if f else 1.0 for tp, f in zip(top_p, filtered, strict=True)], mx.float32
        )
    probs = processed_probs(logits, t, k_arr, p_arr)
    if not any(hot):
        return greedy(logits), probs
    tok = inverse_cdf(probs, mx.array(u, dtype=mx.float32))
    if not all(hot):
        tok = mx.where(t > 0, tok, greedy(logits))
    return tok, probs if want_probs else None
