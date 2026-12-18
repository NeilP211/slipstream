"""In-graph sampling: exact distribution, agreement with a float64 reference, and independence
from batch composition.

- 100,000 inverse-CDF draws over a 50-token toy distribution pass a chi-square test against
  the exact distribution (p > 0.001), at two temperatures. As a control the same draws are
  tested against the distribution of a slightly different temperature and must fail
  (p < 1e-6), so the test has the power to see a wrong distribution.
- Random rows with mixed temperature, top-k and top-p settings give the same processed
  distribution and the same token as a numpy float64 reference built on
  `core.specmath.inverse_cdf`. Rows whose uniform lies within 1e-5 of a reference CDF step are
  counted and skipped for the token comparison (float32 against float64 cumulative sums).
- On smol135 in float32, four sampled requests produce the same tokens when each runs alone
  and when all four share a batch with staggered arrivals and chunked prefill.
"""

import mlx.core as mx
import numpy as np
import pytest
from runner_helpers import Pager, fp32_model, poisoned_runner
from scipy import stats

from slipstream.backend_mlx import sampling
from slipstream.core import rng, specmath
from slipstream.core.plan import StepPlan

pytestmark = pytest.mark.metal

DRAWS, TOY_VOCAB = 100_000, 50


def softmax64(x: np.ndarray) -> np.ndarray:
    z = np.exp(x - x.max())
    return z / z.sum()


def draw(logits: np.ndarray, temperature: float, seed: int) -> np.ndarray:
    u = rng.uniforms(seed, range(DRAWS), rng.STREAM_TOKEN).tolist()
    rows = mx.broadcast_to(mx.array(logits.astype(np.float32))[None, :], (DRAWS, TOY_VOCAB))
    tok, probs = sampling.sample(rows, [temperature] * DRAWS, [0] * DRAWS, [1.0] * DRAWS, u)
    assert probs is None
    return np.bincount(np.array(tok), minlength=TOY_VOCAB)


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_inverse_cdf_matches_the_exact_distribution(temperature, report):
    logits = np.random.default_rng(5).normal(0.0, 1.5, TOY_VOCAB)
    exact = softmax64(logits.astype(np.float32).astype(np.float64) / temperature)
    assert exact.min() * DRAWS >= 5
    counts = draw(logits, temperature, seed=1234)
    assert counts.sum() == DRAWS and (counts > 0).all()
    p_right = stats.chisquare(counts, exact * DRAWS).pvalue
    wrong = softmax64(logits.astype(np.float32).astype(np.float64) / (temperature * 0.9))
    p_wrong = stats.chisquare(counts, wrong * DRAWS).pvalue
    report(
        f"sampler chi-square, {DRAWS} draws over {TOY_VOCAB} tokens at T={temperature}: "
        f"p={p_right:.3f} against the exact distribution (needs > 0.001), p={p_wrong:.1e} "
        f"against T={temperature * 0.9:.2f} (control, needs < 1e-6)"
    )
    assert p_right > 0.001
    assert p_wrong < 1e-6


def reference_probs(logits: np.ndarray, t: float, top_k: int, top_p: float) -> np.ndarray:
    """float64: softmax at T, keep the k most probable, renormalize, keep the shortest
    most-probable-first run whose mass reaches top_p, renormalize."""
    p = softmax64(logits.astype(np.float64) / t)
    order = np.argsort(-p, kind="stable")
    if 0 < top_k < len(p):
        p[order[top_k:]] = 0.0
        p /= p.sum()
    if top_p < 1.0:
        ps = p[order]
        before = np.cumsum(ps) - ps
        drop = order[before >= top_p]
        p[drop[drop != order[0]]] = 0.0
        p /= p.sum()
    return p


def test_sample_matches_the_float64_reference(report):
    r, v = 2000, 200
    g = np.random.default_rng(11)
    logits = g.normal(0.0, 2.0, (r, v)).astype(np.float32)
    temperature = g.choice([0.0, 0.5, 1.0, 1.3], r).tolist()
    top_k = g.choice([0, 1, 5, 50, 500], r).tolist()
    top_p = g.choice([1.0, 0.9, 0.5, 0.1], r).tolist()
    u = rng.uniforms(77, range(r), rng.STREAM_TOKEN).tolist()
    tok, probs = sampling.sample(mx.array(logits), temperature, top_k, top_p, u, want_probs=True)
    tok, probs = np.array(tok), np.array(probs)
    assert tok.dtype == np.int32 and probs.shape == (r, v)
    np.testing.assert_allclose(probs.sum(axis=-1), 1.0, atol=1e-5)

    worst, boundary, compared, greedy_rows = 0.0, 0, 0, 0
    for i in range(r):
        if temperature[i] == 0:
            assert tok[i] == int(np.argmax(logits[i]))
            greedy_rows += 1
            continue
        ref = reference_probs(logits[i], temperature[i], top_k[i], top_p[i])
        assert (probs[i] > 0).sum() == (ref > 0).sum(), f"row {i}: kept sets differ in size"
        worst = max(worst, float(np.abs(probs[i] - ref).max()))
        assert ref[tok[i]] > 0, f"row {i}: sampled a token the filters removed"
        if top_k[i] == 1:
            assert tok[i] == int(np.argmax(logits[i]))
        if np.abs(np.cumsum(ref) - u[i]).min() < 1e-5:
            boundary += 1
            continue
        assert tok[i] == specmath.inverse_cdf(ref, u[i]), f"row {i}"
        compared += 1
    report(
        f"sampler against float64 reference: {compared} sampled rows equal, {greedy_rows} "
        f"greedy rows equal argmax, {boundary} rows within 1e-5 of a CDF step skipped, max "
        f"abs probability diff {worst:.2e}"
    )
    assert worst < 1e-5 and boundary < 0.01 * r and compared > 0.6 * r


def test_extreme_uniforms_stay_inside_the_kept_set():
    v = 300
    logits = mx.array(np.random.default_rng(2).normal(0, 1, (4, v)).astype(np.float32))
    top3 = np.argsort(-np.array(logits), axis=-1)[:, :3]
    for u in (0.0, 1.0 - 2.0**-53, 0.999999):
        tok, _ = sampling.sample(logits, [1.0] * 4, [3] * 4, [1.0] * 4, [u] * 4)
        for i, t in enumerate(np.array(tok).tolist()):
            assert t in top3[i]
    # u = 0 picks the first kept token in vocabulary order, the largest u the last one
    lo, _ = sampling.sample(logits, [1.0] * 4, [3] * 4, [1.0] * 4, [0.0] * 4)
    hi, _ = sampling.sample(logits, [1.0] * 4, [3] * 4, [1.0] * 4, [1.0 - 2.0**-53] * 4)
    assert np.array(lo).tolist() == top3.min(axis=-1).tolist()
    assert np.array(hi).tolist() == top3.max(axis=-1).tolist()


def test_all_greedy_rows_skip_the_distribution_and_bad_lengths_raise():
    logits = mx.array(np.random.default_rng(3).normal(0, 1, (5, 40)).astype(np.float32))
    best = np.argmax(np.array(logits), -1).tolist()
    args = ([0.0] * 5, [0] * 5, [1.0] * 5, [0.0] * 5)
    tok, probs = sampling.sample(logits, *args)
    assert probs is None and np.array(tok).tolist() == best
    tok, probs = sampling.sample(logits, *args, want_probs=True)
    assert probs.shape == (5, 40) and np.array(tok).tolist() == best
    with pytest.raises(ValueError):
        sampling.sample(logits, [0.0] * 4, [0] * 5, [1.0] * 5, [0.0] * 5)


# Requests on a real model: (prompt index, seed, temperature, top_k, top_p, arrival step)
REQUESTS = [
    (0, 11, 0.8, 0, 1.0, 0),
    (1, 22, 1.0, 40, 0.9, 1),
    (2, 33, 0.0, 0, 1.0, 3),
    (3, 44, 1.2, 0, 0.95, 4),
]
NEW_TOKENS, CHUNK, BS = 24, 48, 16


def generate(model, prompts, requests) -> dict[int, list[int]]:
    """Run the requests on one runner until each has NEW_TOKENS tokens: prefill in chunks of
    CHUNK rows, the last chunk samples, then one decode row per step. The uniform of the token
    that will occupy position t is rng.uniform(seed, t, STREAM_TOKEN)."""
    runner = poisoned_runner(model, 64, BS)
    pager = Pager(64, BS, seed=len(requests))
    out: dict[int, list[int]] = {i: [] for i, *_ in requests}
    step = 0
    while any(len(o) < NEW_TOKENS for o in out.values()):
        segs = []
        for i, seed, temperature, top_k, top_p, arrival in requests:
            if step < arrival or len(out[i]) == NEW_TOKENS:
                continue
            done = pager.lens.get(i, 0)
            prompt = prompts[i]
            if done < len(prompt):
                toks, kind = prompt[done : done + CHUNK], "prefill"
                sample = "last" if done + len(toks) == len(prompt) else "none"
            else:
                toks, kind, sample = [out[i][-1]], "decode", "last"
            kw = {}
            if sample == "last":
                u = rng.uniform(seed, done + len(toks), rng.STREAM_TOKEN)
                kw = dict(temperature=temperature, top_k=top_k, top_p=top_p, u=(u,))
            segs.append(pager.segment(i, toks, kind, sample, **kw))
        res = runner.execute(StepPlan("target", tuple(segs)))
        for i, toks in res.tokens.items():
            out[i].extend(toks)
        step += 1
    return out


@pytest.mark.weights
def test_same_seed_gives_the_same_tokens_alone_and_in_a_batch(report):
    model, prompts = fp32_model("smol135")
    together = generate(model, prompts, REQUESTS)
    same = 0
    for req in REQUESTS:
        alone = generate(model, prompts, [(*req[:5], 0)])[req[0]]
        assert len(alone) == NEW_TOKENS
        assert alone == together[req[0]], f"request {req[0]} depends on batch composition"
        same += 1
    # the sampled requests really sample: another seed and greedy both give other tokens
    i, seed, t, k, p, _ = REQUESTS[0]
    other_seed = generate(model, prompts, [(i, seed + 1, t, k, p, 0)])[i]
    greedy = generate(model, prompts, [(i, seed, 0.0, k, p, 0)])[i]
    assert other_seed != together[i] and greedy != together[i]
    report(
        f"sampling smol135 float32: {same}/{len(REQUESTS)} requests give the same "
        f"{NEW_TOKENS} tokens alone and in a batch of {len(REQUESTS)} (3 sampled, 1 greedy)"
    )
