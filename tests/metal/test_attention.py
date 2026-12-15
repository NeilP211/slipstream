import math

import mlx.core as mx
import pytest

from slipstream.backend_mlx.attention import ContiguousKV, contiguous_attention

pytestmark = pytest.mark.metal


def naive(q, k, v, scale):
    # q [N, HQ, D]; k, v [1, n_kv, T, D]; row i sees keys 0 .. T - N + i.
    n, hq, d = q.shape
    n_kv, t = k.shape[1], k.shape[2]
    g = hq // n_kv
    out = []
    for i in range(n):
        heads = []
        for h in range(hq):
            kk = k[0, h // g, : t - n + i + 1]
            vv = v[0, h // g, : t - n + i + 1]
            w = mx.softmax((kk @ q[i, h]) * scale)
            heads.append(w @ vv)
        out.append(mx.concatenate(heads))
    return mx.stack(out)


@pytest.mark.parametrize("hq,n_kv", [(6, 2), (4, 4)])
def test_contiguous_matches_naive_across_appends(hq, n_kv):
    mx.random.seed(0)
    d = 16
    cache = ContiguousKV(n_layers=1)
    for n in (5, 1, 3):
        q = mx.random.normal((n, hq, d))
        k = mx.random.normal((n, n_kv, d))
        v = mx.random.normal((n, n_kv, d))
        K, V = cache.append(0, k, v)
        cache.advance(n)
        assert K.shape == (1, n_kv, cache.length, d)
        got = contiguous_attention(q, K, V, 1 / math.sqrt(d))
        ref = naive(q, K, V, 1 / math.sqrt(d)).reshape(n, -1)
        assert float(mx.max(mx.abs(got - ref))) < 1e-5
