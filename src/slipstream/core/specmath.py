"""Numpy reference of speculative sampling (the test oracle for every later speculation test).

Rule (Leviathan et al. and Chen et al., 2023). For a sequence with `L` cached positions and
pending token `x`, the draft proposes `d_1 .. d_K` with distributions `q_1 .. q_K`, and the
target scores `[x, d_1 .. d_K]` to give `p_1 .. p_{K+1}`. Draft `d_i` is accepted iff
`u_i * q_i(d_i) < p_i(d_i)`; `a` is the count of leading accepts; the token after them is drawn
by inverse CDF from `residual(p_{a+1}, q_{a+1})`, with `q_{K+1}` taken as zero so full
acceptance samples `p_{K+1}`. Greedy rows use the exact special case: accept iff
`argmax p_i == d_i`, next token `argmax p_{a+1}`.

Uniforms come from `rng.uniform` with the position convention documented there. Toy language
models are callables from a context tuple (every committed token, including the pending one)
to a probability vector over the vocabulary.
"""

from collections.abc import Callable, Sequence

import numpy as np

from slipstream.core import rng

LM = Callable[[tuple[int, ...]], np.ndarray]
AcceptFn = Callable[[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float], tuple[int, int]]


def inverse_cdf(p: np.ndarray, u: float) -> int:
    """`sum(cumsum(p) <= u)`, clipped to the last token with nonzero probability.

    The clip target is the last positive entry rather than `V - 1`, so a rounding shortfall in
    the total mass can never select a token whose probability is exactly zero (for example one
    removed by a top-k mask).
    """
    p = np.asarray(p, dtype=np.float64)
    pos = np.flatnonzero(p > 0)
    if pos.size == 0:
        raise ValueError("distribution has no positive mass")
    idx = int(np.count_nonzero(np.cumsum(p) <= u))
    return min(idx, int(pos[-1]))


def residual(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """`norm(max(p - q, 0))`. If no mass is left (p == q wherever p > 0), returns p: in exact
    arithmetic a rejection is then impossible, so the fallback only guards rounding."""
    r = np.maximum(np.asarray(p, dtype=np.float64) - q, 0.0)
    s = r.sum()
    if s <= 0.0:
        return np.asarray(p, dtype=np.float64)
    return r / s


def acceptance_rate(p: np.ndarray, q: np.ndarray) -> float:
    """Probability that one draft token is accepted: `sum(min(p, q))`."""
    return float(np.minimum(p, q).sum())


def output_distribution(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Exact distribution of the token emitted at one draft position:
    `q * min(1, p / q) + (1 - beta) * residual(p, q)`, which equals `p` (O6b identity)."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    accepted = np.minimum(p, q)
    return accepted + (1.0 - accepted.sum()) * residual(p, q)


def _check(p: np.ndarray, q: np.ndarray, drafts: np.ndarray, u_accept: np.ndarray | None) -> int:
    k = len(drafts)
    if p.ndim != 2 or p.shape[0] != k + 1:
        raise ValueError(f"p must have K + 1 = {k + 1} rows, got shape {p.shape}")
    if q.ndim != 2 or q.shape != (k, p.shape[1]):
        raise ValueError(f"q must have shape ({k}, {p.shape[1]}), got {q.shape}")
    if u_accept is not None and len(u_accept) != k:
        raise ValueError(f"need {k} acceptance uniforms, got {len(u_accept)}")
    return k


def count_accepts(p: np.ndarray, q: np.ndarray, drafts: Sequence[int],
                  u_accept: Sequence[float]) -> int:
    """Number of leading drafts with `u_i * q_i(d_i) < p_i(d_i)`."""
    for i, (d, u) in enumerate(zip(drafts, u_accept, strict=True)):
        if not u * q[i, d] < p[i, d]:
            return i
    return len(drafts)


def accept(p: np.ndarray, q: np.ndarray, drafts: Sequence[int], u_accept: Sequence[float],
           u_residual: float) -> tuple[int, int]:
    """The rejection-sampling rule. `p` is (K+1, V), `q` is (K, V). Returns `(a, next_token)`."""
    p = np.asarray(p, dtype=np.float64)
    q = np.asarray(q, dtype=np.float64)
    k = _check(p, q, np.asarray(drafts), np.asarray(u_accept))
    a = count_accepts(p, q, drafts, u_accept)
    dist = p[k] if a == k else residual(p[a], q[a])
    return a, inverse_cdf(dist, u_residual)


def accept_greedy(p: np.ndarray, drafts: Sequence[int]) -> tuple[int, int]:
    """Greedy special case: accept iff `argmax p_i == d_i`; next token `argmax p_{a+1}`."""
    p = np.asarray(p)
    k = len(drafts)
    if p.ndim != 2 or p.shape[0] != k + 1:
        raise ValueError(f"p must have K + 1 = {k + 1} rows, got shape {p.shape}")
    a = 0
    while a < k and int(np.argmax(p[a])) == int(drafts[a]):
        a += 1
    return a, int(np.argmax(p[a]))


def spec_iteration(target: LM, draft: LM, ctx: tuple[int, ...], k: int, seed: int,
                   accept_fn: AcceptFn = accept) -> list[int]:
    """One draft-verify-accept iteration after `ctx`. Returns the `a + 1` committed tokens.

    The first new token occupies position `len(ctx)` (the pending token sits at `len(ctx) - 1`).
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    base = len(ctx)
    drafts: list[int] = []
    q_rows = []
    cur = ctx
    for i in range(k):
        q = draft(cur)
        d = inverse_cdf(q, rng.uniform(seed, base + i, rng.STREAM_DRAFT))
        q_rows.append(q)
        drafts.append(d)
        cur = cur + (d,)
    p_rows = [target(ctx + tuple(drafts[:i])) for i in range(k + 1)]
    u_acc = np.array([rng.uniform(seed, base + i, rng.STREAM_ACCEPT) for i in range(k)])
    p_arr, q_arr = np.stack(p_rows), np.stack(q_rows)
    # the token drawn after `a` accepts occupies position base + a
    a = count_accepts(p_arr, q_arr, drafts, u_acc)
    u_res = rng.uniform(seed, base + a, rng.STREAM_RESIDUAL)
    a2, nxt = accept_fn(p_arr, q_arr, np.array(drafts), u_acc, u_res)
    return drafts[:a2] + [nxt]


def generate_spec(target: LM, draft: LM, ctx: Sequence[int], n: int, k: int, seed: int,
                  accept_fn: AcceptFn = accept) -> tuple[int, ...]:
    """First `n` new tokens of speculative sampling with draft length `k`."""
    cur = tuple(ctx)
    out: list[int] = []
    while len(out) < n:
        toks = spec_iteration(target, draft, cur, k, seed, accept_fn)
        out.extend(toks)
        cur = cur + tuple(toks)
    return tuple(out[:n])


def generate_plain(target: LM, ctx: Sequence[int], n: int, seed: int) -> tuple[int, ...]:
    """`n` tokens of ordinary sampling: the token at position t uses `(seed, t, STREAM_TOKEN)`."""
    cur = tuple(ctx)
    for _ in range(n):
        cur = cur + (inverse_cdf(target(cur), rng.uniform(seed, len(cur), rng.STREAM_TOKEN)),)
    return cur[len(ctx):]


def generate_greedy(target: LM, ctx: Sequence[int], n: int) -> tuple[int, ...]:
    cur = tuple(ctx)
    for _ in range(n):
        cur = cur + (int(np.argmax(target(cur))),)
    return cur[len(ctx):]


def spec_iteration_greedy(target: LM, draft: LM, ctx: tuple[int, ...], k: int) -> list[int]:
    """One greedy iteration after `ctx`: greedy drafts, `accept_greedy` on the target rows."""
    drafts: list[int] = []
    for _ in range(k):
        drafts.append(int(np.argmax(draft(ctx + tuple(drafts)))))
    p = np.stack([target(ctx + tuple(drafts[:i])) for i in range(k + 1)])
    a, nxt = accept_greedy(p, drafts)
    return drafts[:a] + [nxt]


def generate_spec_greedy(target: LM, draft: LM, ctx: Sequence[int], n: int,
                         k: int) -> tuple[int, ...]:
    """Greedy speculation: greedy drafts, `accept_greedy` on the target rows."""
    cur = tuple(ctx)
    out: list[int] = []
    while len(out) < n:
        toks = spec_iteration_greedy(target, draft, cur, k)
        out.extend(toks)
        cur = cur + tuple(toks)
    return tuple(out[:n])


def exact_joint(target: LM, ctx: Sequence[int], n: int) -> np.ndarray:
    """Exact joint distribution of the next `n` tokens, shape `(V,) * n`, by enumeration."""
    ctx = tuple(ctx)
    first = np.asarray(target(ctx), dtype=np.float64)
    if n == 1:
        return first.copy()
    v = first.shape[0]
    out = np.zeros((v,) * n)
    for t in range(v):
        if first[t] > 0:
            out[t] = first[t] * exact_joint(target, ctx + (t,), n - 1)
    return out


def pooled(observed: np.ndarray, expected: np.ndarray,
           min_expected: float = 5.0) -> tuple[np.ndarray, np.ndarray]:
    """Merge every bin with expected count below `min_expected` into one pooled bin (appended
    last). If the pooled bin is itself below the threshold it is folded into the smallest
    remaining bin. Totals are preserved."""
    observed = np.asarray(observed)
    expected = np.asarray(expected, dtype=np.float64)
    small = expected < min_expected
    obs, exp = observed[~small], expected[~small]
    po, pe = observed[small].sum(), expected[small].sum()
    if not small.any():
        return obs, exp
    if pe >= min_expected or exp.size == 0:
        return np.append(obs, po), np.append(exp, pe)
    j = int(np.argmin(exp))
    obs, exp = obs.copy(), exp.copy()
    obs[j] += po
    exp[j] += pe
    return obs, exp
