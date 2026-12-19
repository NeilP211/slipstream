"""O5: speculative greedy decoding equals plain greedy decoding, free running.

Pair: smol135 drafting for smol360, float32. 16 prompts (two windows of each of the 8 wikitext
oracle prompts, 16 to 59 tokens), 96 output tokens each, EOS ignored. The plain run is the
same engine without a draft; it also records the top-2 logit margin of every output token.
Each speculative run (K in 1, 2, 4, 7; every request alone on one engine, and all 16 batched
with staggered arrivals; one more batched run at K = 4 on a pool small enough to preempt) must
give, per prompt, the plain run's tokens up to the plain run's first near-tie (margin below
tau = 2e-3). At least 12 of the 16 prompts must match over all 96 tokens, so the comparison
cannot pass by cutting everything short at early near-ties.

The runs must also do real speculative work: drafts are both accepted and rejected, and fully
accepted iterations leave the draft one position behind (the two-row catch-up step).

The one-at-a-time runs at K = 1, 2 and 7 are marked slow (`--runslow`); K = 4 alone and every
batched run are in the default suite.
"""

import random

import mlx.core as mx
import pytest
from engine_helpers import drive, spec_pair
from runner_helpers import top2_margin

from slipstream.backend_mlx.loader import build_engine
from slipstream.core.plan import StepResult
from slipstream.core.scheduler import Request

pytestmark = [pytest.mark.metal, pytest.mark.weights]

GEN = 96
TAU = 2e-3
BLOCKS = 256
_plain: dict = {}


class MarginTap:
    """Greedy runner wrapper that keeps the top-2 logit margin of every sampled row."""

    def __init__(self, runner):
        self.runner = runner
        self.geometry = runner.geometry
        self.margins: dict[tuple[int, int], float] = {}

    def execute(self, plan):
        sampled, logits = self.runner.logits(plan)
        tok, margin = mx.argmax(logits, axis=-1), top2_margin(logits)
        mx.eval(tok, margin)
        tokens: dict[int, tuple[int, ...]] = {}
        for (sid, pos), t, m in zip(sampled, tok.tolist(), margin.tolist(), strict=True):
            assert (sid, pos) not in self.margins
            self.margins[(sid, pos)] = m
            tokens[sid] = tokens.get(sid, ()) + (t,)
        return StepResult(tokens)


def prompts16(oracle) -> list[list[int]]:
    out = []
    for i, toks in enumerate(oracle):
        half = len(toks) // 2
        out.append(list(toks[: 24 + 5 * i]))
        out.append(list(toks[half : half + 16 + 2 * i]))
    return out


def requests(prompts) -> list[Request]:
    return [Request(i, p, GEN, ignore_eos=True) for i, p in enumerate(prompts)]


def shuffled(engine, seed=0):
    random.Random(seed).shuffle(engine.scheduler.alloc._free)
    return engine


def plain_run():
    """Plain greedy tokens and, per prompt, the index of the first near-tie (GEN if none)."""
    if not _plain:
        target, _, oracle = spec_pair()
        prompts = prompts16(oracle)
        engine = shuffled(build_engine(target, BLOCKS))
        tap = engine.runner = MarginTap(engine.runner)
        drive(engine, requests(prompts), stagger=2)
        tokens, cut, near = [], [], 0
        for i, p in enumerate(prompts):
            seq = engine.seq(i)
            assert seq.finish_reason == "length" and len(seq.generated) == GEN
            margins = [tap.margins[(i, len(p) - 1 + j)] for j in range(GEN)]
            ties = [j for j, m in enumerate(margins) if m < TAU]
            near += len(ties)
            tokens.append(list(seq.generated))
            cut.append(ties[0] if ties else GEN)
        _plain.update(prompts=prompts, tokens=tokens, cut=cut, near=near)
    return _plain


def compare(engine, plain, label, report):
    full = short = 0
    for i, want in enumerate(plain["tokens"]):
        seq = engine.seq(i)
        assert seq.finish_reason == "length" and len(seq.generated) == GEN, (label, i)
        cut = plain["cut"][i]
        assert seq.generated[:cut] == want[:cut], (
            f"{label} prompt {i}: differs from plain greedy before its first near-tie ({cut})"
        )
        if seq.generated == want:
            full += 1
        elif cut < GEN:
            short += 1
    spec = engine.spec
    report(
        f"O5 {label}: {full}/16 prompts equal plain greedy over all {GEN} tokens, {short} part "
        f"after a near-tie of the plain run ({plain['near']} near-ties below {TAU:g} in "
        f"{16 * GEN} plain positions); {spec.rows} iterations, drafts accepted "
        f"{spec.accepted}/{spec.proposed}, {spec.catch_up} catch-ups, "
        f"{engine.scheduler.preemptions} preemptions"
    )
    assert full >= 12, f"{label}: only {full} of 16 prompts match over all tokens"
    assert 0 < spec.accepted < spec.proposed and spec.catch_up > 0
    return full


# one request at a time is about 9,000 runner steps over the four K; K = 4 stays in the default run
@pytest.mark.parametrize(
    "k", [pytest.param(1, marks=pytest.mark.slow), pytest.param(2, marks=pytest.mark.slow), 4,
          pytest.param(7, marks=pytest.mark.slow)],
)  # fmt: skip
def test_o5_spec_greedy_alone(k, report):
    plain = plain_run()
    target, draft, _ = spec_pair()
    engine = shuffled(build_engine(target, BLOCKS, draft=draft, spec_k=k))
    for req in requests(plain["prompts"]):
        engine.generate([req])
    compare(engine, plain, f"K={k} alone", report)


@pytest.mark.parametrize("k", [1, 2, 4, 7])
def test_o5_spec_greedy_batched(k, report):
    plain = plain_run()
    target, draft, _ = spec_pair()
    engine = shuffled(build_engine(target, BLOCKS, draft=draft, spec_k=k))
    drive(engine, requests(plain["prompts"]), stagger=2)
    compare(engine, plain, f"K={k} batched", report)
    assert engine.scheduler.preemptions == 0


def test_o5_spec_greedy_batched_with_preemption(report):
    plain = plain_run()
    target, draft, _ = spec_pair()
    engine = shuffled(build_engine(target, 48, draft=draft, spec_k=4))
    drive(engine, requests(plain["prompts"]), stagger=1)
    compare(engine, plain, "K=4 batched, pool of 48 blocks", report)
    assert engine.scheduler.preemptions > 0
