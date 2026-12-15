"""Reference acceptance rule: unit tests and O6a (exact joint distribution by enumeration)."""

import functools
import hashlib

import numpy as np
import pytest
from scipy import stats

from slipstream.core import rng, specmath

V = 12
HORIZON = 3
PROMPT = (5, 9)
N_SAMPLES = 200_000


def _ctx_rng(tag: bytes, ctx: tuple[int, ...]) -> np.random.Generator:
    key = hashlib.blake2b(tag + bytes(ctx), digest_size=8).digest()
    return np.random.default_rng(int.from_bytes(key, "little"))


@functools.cache
def _target_logits(ctx: tuple[int, ...]) -> np.ndarray:
    return _ctx_rng(b"target", ctx).normal(0.0, 1.5, V)


@functools.cache
def toy_target(ctx: tuple[int, ...]) -> np.ndarray:
    """Context-dependent target with a top-9 mask, so 3 tokens have probability exactly 0."""
    z = _target_logits(ctx)
    keep = np.argsort(z)[-9:]
    p = np.zeros(V)
    p[keep] = np.exp(z[keep] - z[keep].max())
    return p / p.sum()


@functools.cache
def toy_draft(ctx: tuple[int, ...]) -> np.ndarray:
    """A noisy, flatter copy of the target with full support, so it drafts tokens the target
    never emits and misses the target's preferences often enough to reject."""
    z = 0.6 * _target_logits(ctx) + _ctx_rng(b"draft", ctx).normal(0.0, 0.8, V)
    q = np.exp(z - z.max())
    return q / q.sum()


def _resample_from_p(p, q, drafts, u_accept, u_residual):
    """Wrong rule 1: after a rejection the next token is drawn from p, not from the residual."""
    a = specmath.count_accepts(p, q, drafts, u_accept)
    return a, specmath.inverse_cdf(p[a], u_residual)


def _reuse_uniform(p, q, drafts, u_accept, u_residual):
    """Wrong rule 2: the acceptance uniform of the rejected draft is reused for the residual."""
    a = specmath.count_accepts(p, q, drafts, u_accept)
    k = len(drafts)
    if a == k:
        return a, specmath.inverse_cdf(p[k], u_residual)
    return a, specmath.inverse_cdf(specmath.residual(p[a], q[a]), u_accept[a])


def _chi_square(accept_fn, k: int, n: int = N_SAMPLES):
    exact = specmath.exact_joint(toy_target, PROMPT, HORIZON).ravel()
    counts = np.zeros(V**HORIZON, dtype=np.int64)
    for seed in range(n):
        toks = specmath.generate_spec(toy_target, toy_draft, PROMPT, HORIZON, k, seed,
                                      accept_fn=accept_fn)
        counts[np.ravel_multi_index(toks, (V,) * HORIZON)] += 1
    impossible = int(counts[exact == 0].sum())
    obs, exp = specmath.pooled(counts, exact * n)
    res = stats.chisquare(obs, exp)
    return res.statistic, res.pvalue, len(obs), impossible


@pytest.mark.parametrize("k", [2])
def test_o6a_right_rule_matches_the_exact_joint(k, report):
    stat, p, bins, impossible = _chi_square(specmath.accept, k)
    report(f"O6a right rule K={k}: chi2 {stat:.1f} on {bins} bins, p {p:.4g}, "
           f"impossible outcomes {impossible}")
    assert impossible == 0
    assert p > 0.001


@pytest.mark.parametrize("name,rule", [("resample_from_p", _resample_from_p),
                                       ("reuse_uniform", _reuse_uniform)])
def test_o6a_wrong_rules_are_rejected(name, rule, report):
    stat, p, bins, impossible = _chi_square(rule, 2)
    report(f"O6a wrong rule {name} K=2: chi2 {stat:.1f} on {bins} bins, p {p:.4g}")
    assert p < 1e-6


@pytest.mark.parametrize("k", [1, 3])
def test_right_rule_holds_for_other_k(k, report):
    stat, p, bins, impossible = _chi_square(specmath.accept, k, n=50_000)
    report(f"right rule K={k} (50,000 samples): chi2 {stat:.1f} on {bins} bins, p {p:.4g}")
    assert impossible == 0
    assert p > 0.001


def test_plain_sampling_matches_the_exact_joint():
    n = 50_000
    exact = specmath.exact_joint(toy_target, PROMPT, HORIZON).ravel()
    counts = np.zeros(V**HORIZON, dtype=np.int64)
    for seed in range(n):
        toks = specmath.generate_plain(toy_target, PROMPT, HORIZON, seed)
        counts[np.ravel_multi_index(toks, (V,) * HORIZON)] += 1
    assert counts[exact == 0].sum() == 0
    obs, exp = specmath.pooled(counts, exact * n)
    assert stats.chisquare(obs, exp).pvalue > 0.001


def test_toy_models_make_the_test_meaningful():
    # draft and target disagree enough that rejections are common, and the draft puts mass on
    # tokens the target never emits
    p, q = toy_target(PROMPT), toy_draft(PROMPT)
    beta = np.minimum(p, q).sum()
    assert 0.3 < beta < 0.9
    assert q[p == 0].sum() > 0.01


# ---- exact identities -------------------------------------------------------------------------

def _random_pair(g: np.random.Generator, v: int = V):
    p, q = g.dirichlet(np.full(v, 0.5)), g.dirichlet(np.full(v, 0.5))
    p[g.random(v) < 0.25] = 0.0
    q[g.random(v) < 0.25] = 0.0
    p[g.integers(v)] += 0.1
    q[g.integers(v)] += 0.1
    return p / p.sum(), q / q.sum()


def test_one_step_output_distribution_equals_target():
    g = np.random.default_rng(0)
    for _ in range(1000):
        p, q = _random_pair(g)
        np.testing.assert_allclose(specmath.output_distribution(p, q), p, rtol=0, atol=1e-12)


def test_accept_probability_is_overlap_mass():
    p = np.array([0.5, 0.3, 0.2, 0.0])
    q = np.array([0.2, 0.3, 0.1, 0.4])
    assert specmath.acceptance_rate(p, q) == pytest.approx(0.2 + 0.3 + 0.1)


def test_one_step_enumeration_over_a_uniform_grid():
    # integrate the K=1 rule over a fine grid of (u_draft, u_accept, u_residual) and compare the
    # emitted-token distribution with p
    p = np.array([0.1, 0.0, 0.45, 0.25, 0.2])
    q = np.array([0.3, 0.2, 0.1, 0.4, 0.0])
    m = 500
    grid = (np.arange(m) + 0.5) / m
    r = specmath.residual(p, q)
    from_residual = np.bincount([specmath.inverse_cdf(r, ur) for ur in grid], minlength=5) / m
    out = np.zeros(5)
    for ud in grid:
        d = specmath.inverse_cdf(q, ud)
        for ua in grid:
            if ua * q[d] < p[d]:
                out[d] += 1.0
            else:
                out += from_residual
    out /= m**2
    np.testing.assert_allclose(out, p, atol=3 / m)


# ---- the rule, case by case ---------------------------------------------------------------------

def test_accept_counts_leading_accepts_only():
    p = np.array([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.9, 0.1]])
    q = np.array([[0.5, 0.5], [0.0, 1.0], [0.5, 0.5]])
    # first: q=p, always accepted; second: p/q = 0.5 on token 1, u 0.7 rejects; third would accept
    a, _ = specmath.accept(p, q, np.array([0, 1, 0]), np.array([0.99, 0.7, 0.0]), 0.3)
    assert a == 1


def test_rejection_draws_from_the_residual():
    p = np.array([[0.6, 0.4, 0.0], [1.0, 0.0, 0.0]])
    q = np.array([[0.0, 0.5, 0.5]])
    # draft token 2 has p = 0: always rejected; residual is p - q clipped = [0.6, 0, 0] -> token 0
    for u in (0.0, 0.5, 0.999):
        assert specmath.accept(p, q, np.array([2]), np.array([0.0]), u) == (0, 0)


def test_full_acceptance_samples_the_bonus_row():
    p = np.array([[0.2, 0.8], [0.2, 0.8], [0.0, 1.0]])
    q = np.array([[0.2, 0.8], [0.2, 0.8]])
    assert specmath.accept(p, q, np.array([1, 0]), np.array([0.5, 0.999]), 0.0) == (2, 1)


def test_boundary_u_times_q_equal_to_p_rejects():
    p = np.array([[0.25, 0.75], [0.5, 0.5]])
    q = np.array([[0.5, 0.5]])
    # u * q(d) = 0.5 * 0.5 = 0.25 = p(0): strict inequality, so rejected
    a, tok = specmath.accept(p, q, np.array([0]), np.array([0.5]), 0.0)
    assert a == 0 and tok == 1


def test_greedy_rule():
    p = np.array([[0.1, 0.7, 0.2], [0.6, 0.3, 0.1], [0.2, 0.2, 0.6], [0.3, 0.3, 0.4]])
    assert specmath.accept_greedy(p, np.array([1, 0, 2])) == (3, 2)
    assert specmath.accept_greedy(p, np.array([1, 1, 2])) == (1, 0)
    assert specmath.accept_greedy(p, np.array([2, 0, 2])) == (0, 1)


def test_greedy_spec_equals_plain_greedy():
    for start in [(1,), (2, 3), (11, 0, 4)]:
        plain = specmath.generate_greedy(toy_target, start, 8)
        for k in (1, 2, 4, 7):
            assert specmath.generate_spec_greedy(toy_target, toy_draft, start, 8, k) == plain


def test_shape_checks():
    p = np.full((3, 4), 0.25)
    q = np.full((2, 4), 0.25)
    with pytest.raises(ValueError):
        specmath.accept(p, q, np.array([0]), np.array([0.1, 0.2]), 0.0)
    with pytest.raises(ValueError):
        specmath.accept(p[:2], q, np.array([0, 1]), np.array([0.1, 0.2]), 0.0)


# ---- inverse CDF and residual -------------------------------------------------------------------

def test_inverse_cdf_boundaries():
    p = np.array([0.25, 0.25, 0.5])
    assert specmath.inverse_cdf(p, 0.0) == 0
    assert specmath.inverse_cdf(p, 0.2499) == 0
    assert specmath.inverse_cdf(p, 0.25) == 1
    assert specmath.inverse_cdf(p, 0.5) == 2
    assert specmath.inverse_cdf(p, 1 - 2**-53) == 2


def test_inverse_cdf_never_returns_a_zero_probability_token():
    assert specmath.inverse_cdf(np.array([0.0, 1.0, 0.0]), 0.0) == 1
    # mass sums to slightly below 1 (rounding); a u above the total must not land on the
    # trailing zero-probability tokens
    p = np.array([0.5, 0.5 - 1e-12, 0.0, 0.0])
    assert specmath.inverse_cdf(p, 1 - 2**-53) == 1


def test_inverse_cdf_with_rng_matches_distribution():
    p = np.array([0.05, 0.0, 0.3, 0.15, 0.5])
    u = rng.uniforms(2, np.arange(100_000), rng.STREAM_TOKEN)
    toks = np.array([specmath.inverse_cdf(p, x) for x in u])
    counts = np.bincount(toks, minlength=5)
    assert counts[1] == 0
    assert stats.chisquare(counts[p > 0], p[p > 0] * len(u)).pvalue > 0.001


def test_residual():
    p = np.array([0.5, 0.3, 0.2, 0.0])
    q = np.array([0.2, 0.3, 0.1, 0.4])
    np.testing.assert_allclose(specmath.residual(p, q), [0.75, 0.0, 0.25, 0.0])
    # p == q leaves no residual mass; the documented fallback is p itself
    np.testing.assert_array_equal(specmath.residual(p, p), p)


def test_pooled_merges_small_bins():
    obs = np.array([10, 3, 1, 0, 20, 2])
    exp = np.array([9.0, 2.0, 1.0, 0.0, 22.0, 2.0])
    o, e = specmath.pooled(obs, exp, min_expected=5)
    np.testing.assert_array_equal(o, [10, 20, 6])
    np.testing.assert_allclose(e, [9.0, 22.0, 5.0])
    assert o.sum() == obs.sum() and e.sum() == pytest.approx(exp.sum())


def test_exact_joint_sums_to_one_and_factorizes():
    j = specmath.exact_joint(toy_target, PROMPT, HORIZON)
    assert j.shape == (V, V, V)
    assert j.sum() == pytest.approx(1.0, abs=1e-12)
    np.testing.assert_allclose(j.sum(axis=(1, 2)), toy_target(PROMPT), atol=1e-12)


def test_tokens_do_not_depend_on_speculation_depth_once_k_covers_them():
    # uniforms are keyed by absolute position, so the first h tokens are the same for every
    # K >= h (later drafts never influence earlier accept or residual draws)
    for seed in range(300):
        outs = {specmath.generate_spec(toy_target, toy_draft, PROMPT, 3, k, seed)
                for k in (3, 4, 7)}
        assert len(outs) == 1


def test_generation_is_deterministic_per_seed():
    a = specmath.generate_spec(toy_target, toy_draft, PROMPT, 6, 3, seed=17)
    b = specmath.generate_spec(toy_target, toy_draft, PROMPT, 6, 3, seed=17)
    assert a == b and len(a) == 6
