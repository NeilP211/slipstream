"""The in-graph acceptance rule (`sampling.spec_accept`) against the float64 reference
(`core.specmath.accept`), and the O6b identity on distributions logged from real models.

1,000 random cases: vocabulary 5 to 40, K 1 to 7, target rows with a top-k style mask (exact
zeros), draft rows that are a noisy copy of the target with their own mask, a tenth of the
draft rows equal to the target row (full acceptance, empty residual), drafts sampled from the
draft rows. The reference gets the same float32 inputs and computes in float64, so the two can
only disagree when a decision sits within float32 rounding of its threshold; such cases are
counted, and every other case must agree exactly on `(a, token)`.

O6b (engine identity check): from the `p` and `q` rows that a speculative engine on the
smol135 to smol360 pair really fed to `spec_accept`, the output distribution of one draft
position, `min(p, q) + (1 - sum(min(p, q))) * residual(p, q)` with the engine's own `residual`,
equals `p` to 1e-5.
"""

import mlx.core as mx
import numpy as np
import pytest
from engine_helpers import spec_pair

from slipstream.backend_mlx import sampling
from slipstream.backend_mlx.loader import build_engine
from slipstream.core import specmath
from slipstream.core.scheduler import Request

pytestmark = pytest.mark.metal

EPS = 1e-6  # relative width of the band in which float32 and float64 may decide differently


def random_case(rs: np.random.RandomState):
    v, k = int(rs.randint(5, 41)), int(rs.randint(1, 8))

    def dist(logits, keep):
        z = np.exp(logits - logits.max())
        z[np.argsort(-z)[keep:]] = 0.0
        return (z / z.sum()).astype(np.float32)

    p = np.zeros((k + 1, v), np.float32)
    q = np.zeros((k, v), np.float32)
    for i in range(k + 1):
        lp = rs.normal(0, 2, v)
        p[i] = dist(lp, int(rs.randint(2, v + 1)))
        if i < k:
            if rs.rand() < 0.1:
                q[i] = p[i]
            else:
                q[i] = dist(lp + rs.normal(0, 1.5, v), int(rs.randint(2, v + 1)))
    drafts = [specmath.inverse_cdf(q[i], float(np.float32(rs.rand()))) for i in range(k)]
    u_acc = rs.rand(k).astype(np.float32)
    u_res = rs.rand(k + 1).astype(np.float32)
    return p, q, np.array(drafts, np.int32), u_acc, u_res


def near_threshold(p, q, drafts, u_acc, u_res) -> bool:
    """True if some decision of the float64 reference is within EPS of flipping."""
    k = len(drafts)
    p64, q64 = p.astype(np.float64), q.astype(np.float64)
    a = specmath.count_accepts(p64, q64, drafts, u_acc.astype(np.float64))
    for i in range(min(a + 1, k)):
        lhs, rhs = float(u_acc[i]) * q64[i, drafts[i]], p64[i, drafts[i]]
        if abs(lhs - rhs) <= EPS * max(lhs, rhs):
            return True
    dist = p64[k] if a == k else specmath.residual(p64[a], q64[a])
    return bool(np.abs(np.cumsum(dist) - float(u_res[a])).min() <= EPS)


def test_spec_accept_equals_specmath_on_1000_random_cases(report):
    rs = np.random.RandomState(0)
    skipped = full = rejected_at_0 = 0
    by_shape: dict[tuple[int, int], list] = {}
    for _ in range(1000):
        c = random_case(rs)
        by_shape.setdefault(c[0].shape, []).append(c)
    for cases in by_shape.values():  # one batched call per (K, V)
        stack = [mx.array(np.stack(x)) for x in zip(*cases, strict=True)]
        a, tok = sampling.spec_accept(*stack)
        mx.eval(a, tok)
        for c, ai, ti in zip(cases, a.tolist(), tok.tolist(), strict=True):
            p, q, drafts, u_acc, u_res = c
            k = len(drafts)
            p64, q64, u64 = p.astype(np.float64), q.astype(np.float64), u_acc.astype(np.float64)
            a_ref = specmath.count_accepts(p64, q64, drafts, u64)
            want = specmath.accept(p64, q64, drafts, u64, float(u_res[a_ref]))
            if near_threshold(*c):
                skipped += 1
                continue
            assert (ai, ti) == want, (p.shape, drafts, (ai, ti), want)
            assert p[want[0], want[1]] > 0, "token outside the target's support"
            full += want[0] == k
            rejected_at_0 += want[0] == 0
    report(
        f"spec_accept against specmath: {1000 - skipped} of 1000 random cases equal on (a, "
        f"token), {skipped} within {EPS:g} of a threshold skipped; {full} fully accepted, "
        f"{rejected_at_0} rejected at the first draft"
    )
    assert skipped <= 5 and full >= 50 and rejected_at_0 >= 50


def test_spec_accept_batch_rows_are_independent():
    rs = np.random.RandomState(1)
    cases = []
    while len(cases) < 6:
        c = random_case(rs)
        if c[0].shape == (4, 12):
            cases.append(c)
    stack = [mx.array(np.stack(x)) for x in zip(*cases, strict=True)]
    a, tok = sampling.spec_accept(*stack)
    for i, c in enumerate(cases):
        a1, t1 = sampling.spec_accept(*[mx.array(x[None]) for x in c])
        assert (a[i].item(), tok[i].item()) == (a1.item(), t1.item())


def test_spec_accept_rejects_bad_shapes():
    p, q = mx.zeros((2, 4, 9)), mx.zeros((2, 3, 9))
    d, ua, ur = mx.zeros((2, 3), mx.int32), mx.zeros((2, 3)), mx.zeros((2, 4))
    sampling.spec_accept(p, q, d, ua, ur)
    for bad in ((p, q[:, :2], d, ua, ur), (p, q, d[:, :2], ua, ur), (p, q, d, ua, ur[:, :3])):
        with pytest.raises(ValueError):
            sampling.spec_accept(*bad)


def test_residual_matches_specmath():
    rs = np.random.RandomState(2)
    for _ in range(50):
        p, q, *_ = random_case(rs)
        got = np.array(sampling.residual(mx.array(p[:-1]), mx.array(q)))
        for i in range(len(q)):
            np.testing.assert_allclose(got[i], specmath.residual(p[i], q[i]), atol=2e-6)


@pytest.mark.weights
def test_o6b_identity_on_logged_distributions(report):
    target, draft, prompts = spec_pair()
    engine = build_engine(target, 96, draft=draft, spec_k=3)
    runner = engine.spec.target
    logged = []
    inner = runner.accept

    def logging_accept(verify, drafts, req):
        logged.append(runner.spec_dists(verify, drafts, req.rows))
        return inner(verify, drafts, req)

    runner.accept = logging_accept
    settings = [(1.0, 0, 1.0), (1.0, 4, 1.0), (0.8, 0, 0.9), (1.3, 50, 1.0)]
    reqs = [
        Request(i, prompts[i][: 40 + 9 * i], 24, temperature=t, top_k=k, top_p=tp, seed=i,
                ignore_eos=True)
        for i, (t, k, tp) in enumerate(settings)
    ]  # fmt: skip
    engine.generate(reqs)
    worst, beta_lo, beta_hi, rows = 0.0, 1.0, 0.0, 0
    for p, q in logged:
        k = q.shape[1]
        pk = p[:, :k]
        both = mx.minimum(pk, q)
        beta = mx.sum(both, axis=-1, keepdims=True)
        out = both + (1.0 - beta) * sampling.residual(pk, q)
        worst = max(worst, mx.max(mx.abs(out - pk)).item())
        np.testing.assert_allclose(np.array(mx.sum(pk, axis=-1)), 1.0, atol=1e-5)
        np.testing.assert_allclose(np.array(mx.sum(q, axis=-1)), 1.0, atol=1e-5)
        beta_lo, beta_hi = min(beta_lo, mx.min(beta).item()), max(beta_hi, mx.max(beta).item())
        rows += pk.shape[0] * k
    report(
        f"O6b smol135 -> smol360 float32 K=3: {rows} logged (p, q) rows from {len(logged)} "
        f"iterations, max abs of min(p,q) + (1 - beta) * residual - p = {worst:.2e} (gate "
        f"1e-05), acceptance probability beta from {beta_lo:.3f} to {beta_hi:.3f}"
    )
    assert rows >= 100 and worst <= 1e-5
    assert beta_lo < 0.9, "p and q never differ: the identity is not exercised"
