"""O3: batched equals unbatched, through the engine.

Twelve requests of mixed lengths (23 to 200 prompt tokens, cut from the 8 wikitext oracle
prompts at different offsets) run through `Engine` + `Scheduler` + `MLXRunner`:

- alone: each request by itself on a fresh engine with a roomy pool;
- together: all twelve with staggered arrivals (one every 3 steps), at most 6 running, a
  prefill budget of 64 tokens per step (96 when no sequence decodes), so prompts are chunked
  and prefill shares steps with decode rows, and a pool of 24 blocks (the largest request
  needs 15 with the watermark), so recompute preemption must happen. The prefix cache is off
  (`evict none`), so a preempted request recomputes every row it had. The free list is
  shuffled, so tables are fragmented.

Both runs are teacher forced with the contiguous reference's greedy continuation (20 tokens),
and the logits of every output position are compared, together against alone and each against
the contiguous reference, with the O2 gate (float32: max abs logit diff <= 1e-3; argmax equal
where the reference top-2 margin is >= 2e-3). A free-running greedy run with the same
preempting configuration, this time with the prefix cache on (a preempted request resumes
from its own published blocks), must match the reference continuation up to its first
near-tie.
"""

import pytest
from engine_helpers import (
    TAU,
    Gate,
    drive,
    forced_reference,
    forced_request,
    fp32_loaded,
    greedy_reference,
    sampled_positions,
    tapped_engine,
)

from slipstream.backend_mlx.loader import build_engine
from slipstream.core.scheduler import Request

pytestmark = [pytest.mark.metal, pytest.mark.weights]

GEN = 20
# (oracle prompt, offset, length): mixed lengths, no two requests share a block of tokens
CUTS = [
    (0, 0, 50), (1, 0, 90), (2, 0, 23), (3, 0, 150), (4, 0, 61), (5, 0, 200),
    (6, 0, 35), (7, 0, 180), (5, 210, 40), (6, 100, 120), (7, 250, 97), (4, 100, 77),
]  # fmt: skip
TOGETHER = dict(
    block_size=16, max_seqs=6, prefill_tokens=64, prefill_tokens_idle=96,
    max_prefill_segments=4,
)  # fmt: skip
TOGETHER_BLOCKS = 24
STAGGER = 3


@pytest.mark.parametrize("name", ["smol135", "smol360"])
def test_o3_batched_equals_unbatched(name, report):
    lm, oracle = fp32_loaded(name)
    prompts = [oracle[i][off : off + n] for i, off, n in CUTS]
    assert [len(p) for p in prompts] == [n for _, _, n in CUTS]
    refs = [greedy_reference(lm.model, p, GEN) for p in prompts]
    forced = [toks for toks, _ in refs]
    ref_logits = [forced_reference(lm.model, p, f) for p, f in zip(prompts, forced, strict=True)]

    def reqs():
        return [forced_request(i, p, forced[i]) for i, p in enumerate(prompts)]

    # alone
    alone = []
    for r in reqs():
        eng = tapped_engine(lm, 64, block_size=16)
        drive(eng, [r], 0)
        seq = eng.seq(r.req_id)
        assert seq.finish_reason == "forced" and seq.generated == forced[r.req_id]
        assert eng.scheduler.preemptions == 0
        alone.append(eng.runner.logits_of(r.req_id, sampled_positions(len(r.prompt), GEN)))

    # together
    eng = tapped_engine(lm, TOGETHER_BLOCKS, evict="none", **TOGETHER)
    drive(eng, reqs(), STAGGER)
    tap, sched = eng.runner, eng.scheduler
    g_ta, g_tr, g_ar = Gate("together vs alone"), Gate("together vs ref"), Gate("alone vs ref")
    preempted = recomputed = 0
    for i, p in enumerate(prompts):
        seq = eng.seq(i)
        assert seq.finish_reason == "forced" and seq.generated == forced[i]
        preempted += seq.preemptions > 0
        recomputed += seq.recomputed_tokens
        ours = tap.logits_of(i, sampled_positions(len(p), GEN))
        g_ta.add(ours, alone[i], f"req {i}")
        g_tr.add(ours, ref_logits[i], f"req {i}")
        g_ar.add(alone[i], ref_logits[i], f"req {i}")
    chunked = sum(n > 1 for n in tap.prefill_chunks.values())
    # the configuration really exercised batching, chunking and preemption
    assert sched.preemptions > 0 and preempted > 0 and recomputed > 0
    assert chunked >= 4 and tap.mixed_steps > 0 and tap.max_segments >= 4
    assert sched.alloc.peak_live_blocks <= TOGETHER_BLOCKS

    # free running, same preempting configuration, real in-graph sampler (greedy)
    free = build_engine(lm, TOGETHER_BLOCKS, evict="lru", **TOGETHER)
    free_reqs = [Request(i, p, GEN, ignore_eos=True) for i, p in enumerate(prompts)]
    drive(free, free_reqs, STAGGER)
    full = 0
    for i, (toks, margins) in enumerate(refs):
        out = free.seq(i).generated
        ties = [j for j, m in enumerate(margins) if m < TAU]
        cut = ties[0] if ties else GEN
        assert out[:cut] == toks[:cut], f"req {i}: free run diverges before {cut}"
        full += out == toks
    assert free.scheduler.preemptions > 0
    resumed_hits = sum(free.seq(i).preemptions > 0 for i in range(len(prompts)))

    report(
        f"O3 {name}: 12 requests x {GEN} forced tokens, together: {eng.steps} steps, "
        f"{sched.preemptions} preemptions ({preempted} requests, {recomputed} recomputed tokens), "
        f"{chunked} chunked prefills, {tap.mixed_steps} mixed steps, widest plan "
        f"{tap.max_segments} segments, peak live blocks {sched.alloc.peak_live_blocks}/"
        f"{TOGETHER_BLOCKS}; free run full match {full}/12 "
        f"({free.scheduler.preemptions} preemptions, {resumed_hits} requests resumed)"
    )
    for g in (g_ta, g_tr, g_ar):
        report(f"O3 {name} {g.line()}")
    for g in (g_ta, g_tr, g_ar):
        g.check()
