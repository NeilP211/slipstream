"""O6c: speculative sampling on real models preserves the target distribution.

Pair: smol135 drafting for smol360, float32, temperature 1.0, top_k 4, K = 3.

Exact test. One 33-token wikitext prompt, 4 output tokens. The first output token is sampled
from the last prompt row (no speculation); tokens 2 to 4 come from speculative iterations. The
exact joint distribution of the 4 tokens over its 4^4 = 256 outcomes comes from 85 plain
forward passes of the target alone (1 + 4 + 16 + 64 prefixes, contiguous KV, no engine).
20,000 requests with seeds 0 to 19,999 run through the speculative engine, 24 at a time, and
their outcome counts are tested against the exact joint with a one-sample chi-square (bins
with expected count below 5 pooled); a sample outside the 256 outcomes fails the test.
Negative control on the same seeds: the token after a rejection is drawn from `p` instead of
the residual. The control must be rejected with p < 1e-6; if it is not, the test fails as
underpowered instead of passing. The two runs are about 300,000 sampled rows each over a
49,152-token vocabulary (minutes of GPU time), so this test is marked slow (`--runslow`).

Path test. With the uniforms keyed by (seed, position, stream), the engine's speculative
output is a deterministic function of the two models, so it can be compared token by token
with `core.specmath.generate_spec` driven by plain forward passes of both models. 8 prompts by
24 tokens, two sampling settings. The reference computes in float64 from contiguous logits and
the engine in float32 through the paged pool, so a decision within about 1e-4 of its threshold
may differ; at least 7 of the 8 prompts must agree on every token.
"""

from collections import Counter

import mlx.core as mx
import numpy as np
import pytest
from engine_helpers import spec_pair
from runner_helpers import contiguous_logits
from scipy import stats

from slipstream.backend_mlx import sampling
from slipstream.backend_mlx.loader import build_engine
from slipstream.core import specmath
from slipstream.core.scheduler import Request

pytestmark = [pytest.mark.metal, pytest.mark.weights]

N = 20_000
K = 3
HORIZON = 4
TEMPERATURE, TOP_K = 1.0, 4
# Oracle prompt and length (two full cached blocks plus one computed token). Of the 8 oracle
# prompts cut to 33 tokens, this is the first whose top-4 boundary is clear at all 85 prefixes
# (logit gap above 5e-3, checked below). It was picked on that gap alone, before any
# speculative sample was drawn.
PROMPT = (4, 33)
BATCH = 24  # sequences at once; keeps the distributions of one step near 0.4 GB


def lm_fn(model, temperature: float, top_k: int, top_p: float):
    """The model as a `specmath` language model: context tuple -> processed distribution
    (float64), from one plain forward pass over the whole context."""
    cache: dict[tuple[int, ...], np.ndarray] = {}
    t = mx.array([temperature], dtype=mx.float32)
    k = mx.array([top_k], dtype=mx.int32) if top_k or top_p < 1.0 else None
    tp = mx.array([top_p], dtype=mx.float32) if k is not None else None

    def f(ctx: tuple[int, ...]) -> np.ndarray:
        if ctx not in cache:
            logits = contiguous_logits(model, list(ctx), [len(ctx) - 1])
            p = sampling.processed_probs(logits, t, k, tp)
            cache[ctx] = np.array(p[0]).astype(np.float64)
        return cache[ctx]

    return f


def exact_joint(target, prompt: tuple[int, ...]) -> tuple[dict[tuple[int, ...], float], float]:
    """Outcome -> probability for the next HORIZON tokens, and the smallest logit gap between
    the 4th and 5th most probable token over the visited prefixes (a gap near the 1e-3 that
    paged and contiguous logits may differ by would let the engine's top-4 set differ from the
    reference's)."""
    lm = lm_fn(target, TEMPERATURE, TOP_K, 1.0)
    raw = lm_fn(target, TEMPERATURE, 0, 1.0)
    joint: dict[tuple[int, ...], float] = {}
    gap = [np.inf]

    def walk(ctx: tuple[int, ...], out: tuple[int, ...], mass: float) -> None:
        if len(out) == HORIZON:
            joint[out] = mass
            return
        p = lm(ctx)
        top = np.sort(raw(ctx))[::-1]
        gap[0] = min(gap[0], float(np.log(top[TOP_K - 1] / top[TOP_K])))
        for tok in np.flatnonzero(p):
            walk(ctx + (int(tok),), out + (int(tok),), mass * float(p[tok]))

    walk(prompt, (), 1.0)
    return joint, gap[0]


def sample_outcomes(target, draft, prompt) -> tuple[Counter, dict]:
    # every request may start in the step it arrives in (the default admits 4 prefills a step)
    engine = build_engine(
        target, 48, draft=draft, spec_k=K, max_seqs=BATCH, max_prefill_segments=BATCH
    )
    counts: Counter = Counter()
    for start in range(0, N, 1024):
        reqs = [
            Request(i, prompt, HORIZON, temperature=TEMPERATURE, top_k=TOP_K, seed=i,
                    ignore_eos=True)
            for i in range(start, min(start + 1024, N))
        ]  # fmt: skip
        for seq in engine.generate(reqs):
            assert seq.finish_reason == "length" and len(seq.generated) == HORIZON
            counts[tuple(seq.generated)] += 1
            del engine.scheduler.seqs[seq.seq_id]
    spec = engine.spec
    info = dict(rate=spec.accepted / spec.proposed, rows=spec.rows)
    return counts, info


def chi_square(counts: Counter, joint: dict) -> tuple[float, int, float, int]:
    outcomes = sorted(joint)
    obs = np.array([counts.get(o, 0) for o in outcomes])
    exp = np.array([joint[o] for o in outcomes]) * N
    impossible = sum(c for o, c in counts.items() if o not in joint)
    po, pe = specmath.pooled(obs, exp)
    pe = pe * (po.sum() / pe.sum())  # scipy wants equal totals; differs only by rounding
    stat, pval = stats.chisquare(po, pe)
    return float(stat), len(po), float(pval), impossible


@pytest.mark.slow
def test_o6c_speculative_sampling_matches_the_exact_joint(report, monkeypatch):
    target, draft, oracle = spec_pair()
    prompt = tuple(oracle[PROMPT[0]][: PROMPT[1]])
    joint, gap = exact_joint(target.model, prompt)
    assert len(joint) == TOP_K**HORIZON and abs(sum(joint.values()) - 1.0) < 1e-5
    assert gap > 5e-3, f"top-{TOP_K} boundary logit gap {gap:.2e}: pick another prompt"

    counts, info = sample_outcomes(target, draft, prompt)
    stat, bins, pval, impossible = chi_square(counts, joint)
    peak = mx.get_peak_memory() / 2**30
    report(
        f"O6c smol135 -> smol360 float32, T={TEMPERATURE} top_k={TOP_K} K={K}: {N} requests, "
        f"{HORIZON} tokens (first plain, 3 speculative), chi2 {stat:.1f} on {bins} bins, "
        f"p {pval:.4f} against the exact joint of {len(joint)} outcomes; impossible outcomes "
        f"{impossible}; draft acceptance {info['rate']:.3f}, {info['rows']} iterations, "
        f"smallest top-{TOP_K} boundary logit gap {gap:.4f}, MLX peak memory {peak:.2f} GiB"
    )
    assert impossible == 0
    assert pval > 0.001

    monkeypatch.setattr(sampling, "residual", lambda p, q: p)
    wrong, _ = sample_outcomes(target, draft, prompt)
    wstat, wbins, wpval, _ = chi_square(wrong, joint)
    report(
        f"O6c negative control (after a rejection the token is drawn from p), same {N} "
        f"seeds: chi2 {wstat:.1f} on {wbins} bins, p {wpval:.1e}"
    )
    if not wpval < 1e-6:
        pytest.fail(f"O6c is underpowered: the wrong rule gives p {wpval:.2e}, not below 1e-6")


def test_spec_sampling_follows_the_reference_path(report):
    target, draft, oracle = spec_pair()
    gen, k = 24, 3
    settings = [(1.0, 4, 1.0), (0.8, 0, 0.95)]
    engine = build_engine(target, 128, draft=draft, spec_k=k)
    reqs = []
    for i, toks in enumerate(oracle):
        t, top_k, top_p = settings[i % 2]
        reqs.append(Request(i, toks[: 20 + 3 * i], gen, temperature=t, top_k=top_k, top_p=top_p,
                            seed=1000 + i, ignore_eos=True))  # fmt: skip
    seqs = engine.generate(reqs)
    equal, lines = 0, []
    for req, seq in zip(reqs, seqs, strict=True):
        tl = lm_fn(target.model, req.temperature, req.top_k, req.top_p)
        dl = lm_fn(draft.model, req.temperature, req.top_k, req.top_p)
        first = specmath.generate_plain(tl, req.prompt, 1, req.seed)
        want = first + specmath.generate_spec(tl, dl, req.prompt + first, gen - 1, k, req.seed)
        got = tuple(seq.generated)
        if got == want:
            equal += 1
        else:
            j = next(i for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b)
            lines.append(f"request {req.req_id} differs from token {j}")
    spec = engine.spec
    report(
        f"speculative sampling path, smol135 -> smol360 float32 K={k}: {equal}/8 prompts equal "
        f"the float64 reference on all {gen} tokens ({'; '.join(lines) or 'no difference'}); "
        f"drafts accepted {spec.accepted}/{spec.proposed}, {spec.catch_up} catch-ups"
    )
    assert equal >= 7
    assert 0 < spec.accepted < spec.proposed and spec.catch_up > 0
