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

`spec_accept` is the acceptance rule of speculative sampling on those processed distributions
(`core/specmath.accept` is its float64 reference): draft `d_i` is accepted iff
`u_i * q_i(d_i) < p_i(d_i)`, and the token after the `a` leading accepts is read by inverse
CDF from `residual(p_{a+1}, q_{a+1})`, or from `p_{K+1}` when every draft was accepted.
Everything is float32, uniforms included, so a decision can differ from the float64 reference
only when it sits within rounding of its threshold.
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


def residual(p: mx.array, q: mx.array) -> mx.array:
    """`norm(max(p - q, 0))` per row of [..., V]. A row with no mass left (p equal to q
    wherever p > 0) returns p: in exact arithmetic a rejection is then impossible, so this only
    guards rounding."""
    r = mx.maximum(p - q, 0.0)
    s = mx.sum(r, axis=-1, keepdims=True)
    return mx.where(s > 0, r / mx.where(s > 0, s, 1.0), p)


def spec_accept(
    p: mx.array, q: mx.array, drafts: mx.array, u_accept: mx.array, u_residual: mx.array
) -> tuple[mx.array, mx.array]:
    """Acceptance rule for B sampled sequences at once, lazy.

    p [B, K+1, V] target and q [B, K, V] draft distributions (float32, processed the same
    way), drafts [B, K] int32, u_accept [B, K], u_residual [B, K+1] (entry `a` belongs to the
    position the token after `a` accepts will occupy). Returns `(a, token)`, int32 [B] each."""
    b, k1, v = p.shape
    k = k1 - 1
    if q.shape != (b, k, v) or drafts.shape != (b, k):
        raise ValueError(f"p {p.shape} needs q {(b, k, v)} and drafts {(b, k)}")
    if u_accept.shape != (b, k) or u_residual.shape != (b, k1):
        raise ValueError(f"need u_accept {(b, k)} and u_residual {(b, k1)}")
    d = drafts[..., None]
    pd = mx.take_along_axis(p[:, :k], d, axis=-1)[..., 0]
    qd = mx.take_along_axis(q, d, axis=-1)[..., 0]
    ok = (u_accept * qd < pd).astype(mx.int32)
    a = mx.sum(mx.cumprod(ok, axis=-1), axis=-1).astype(mx.int32)  # leading accepts
    row = mx.arange(b, dtype=mx.int32)
    pa = p.reshape(b * k1, v)[row * k1 + a]
    qa = q.reshape(b * k, v)[row * k + mx.minimum(a, k - 1)]
    full = (a == k)[:, None]
    dist = mx.where(full, pa, residual(pa, mx.where(full, 0.0, qa)))
    ua = mx.take_along_axis(u_residual, a[:, None], axis=1)[:, 0]
    return a, inverse_cdf(dist, ua)
