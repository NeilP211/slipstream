"""O2: the paged runner equals the contiguous reference.

The 8 oracle prompts run through `MLXRunner` on a pool whose blocks come from a shuffled free
list (fragmented, interleaved tables) and whose slots all start as NaN. Under teacher forcing
every position's logits are compared with the same sequence run alone through `ContiguousKV`.
Each prompt is fed as prefill chunks of uneven size, then 16 one-row decode steps, then verify
segments of 2 to 6 rows, and the prompts start two steps apart, so the steps mix all three
attention paths. Modes: kernel (with kernel_max_q 4, so 2 and 3 row segments use the kernel
and 5 and 6 row segments the batched gather) and gather. Block sizes 4, 16, 64.

Gate (float32): max abs logit diff <= 1e-3, and the argmax agrees wherever the reference top-2
margin is at least tau = 2e-3 (logits within 1e-3 cannot flip a larger margin). Near-ties are
counted and reported. The free-running greedy continuation (16 tokens, all prompts in one
batch) must equal the reference up to the reference's first near-tie.
"""

import mlx.core as mx
import numpy as np
import pytest
from runner_helpers import Pager, contiguous_logits, fp32_model, poisoned_runner, top2_margin

from slipstream.backend_mlx.model import PrefillGroup
from slipstream.core.plan import StepPlan, blocks_for

pytestmark = [pytest.mark.metal, pytest.mark.weights]

GATE, TAU = 1e-3, 2e-3
PREFILL_CHUNKS = (37, 100, 150)
DECODE_ROWS = 16
VERIFY_ROWS = (2, 3, 2, 5, 6, 3, 3)
TAIL = DECODE_ROWS + sum(VERIFY_ROWS)
GEN = 16
STAGGER = 2

_refs: dict[str, tuple] = {}


def script(length: int) -> list[tuple[str, int]]:
    out, left, i = [], length - TAIL, 0
    while left > 0:
        n = min(PREFILL_CHUNKS[i % len(PREFILL_CHUNKS)], left)
        out.append(("prefill", n))
        left -= n
        i += 1
    return out + [("decode", 1)] * DECODE_ROWS + [("verify", n) for n in VERIFY_ROWS]


def free_run_reference(model, prompt: list[int], n: int) -> tuple[list[int], list[float]]:
    kv = model.new_cache()
    logits = model.forward(mx.array(prompt, dtype=mx.int32), kv)
    toks, margins = [], []
    for _ in range(n):
        tok = mx.argmax(logits[-1]).astype(mx.int32)
        margin = top2_margin(logits[-1])
        mx.eval(tok, margin, *kv.arrays())
        toks.append(int(tok.item()))
        margins.append(float(margin.item()))
        logits = model.forward(tok[None], kv)
    return toks, margins


def references(name: str):
    """Per model, computed once: contiguous logits of every position of every prompt, and the
    contiguous greedy continuation with its top-2 margins."""
    if name not in _refs:
        _refs.clear()
        model, prompts = fp32_model(name)
        logits = [contiguous_logits(model, p) for p in prompts]
        runs = [free_run_reference(model, p, GEN) for p in prompts]
        _refs[name] = (logits, runs)
    return _refs[name]


@pytest.mark.parametrize("bs", [4, 16, 64])
@pytest.mark.parametrize("mode", ["kernel", "gather"])
@pytest.mark.parametrize("name", ["smol135", "smol360"])
def test_o2_paged_equals_contiguous(name, mode, bs, report):
    model, prompts = fp32_model(name)
    ref_logits, ref_runs = references(name)
    n = len(prompts)
    assert min(len(p) for p in prompts) > TAIL
    num_blocks = sum(blocks_for(len(p), bs) + blocks_for(len(p) + GEN, bs) for p in prompts) + 8
    runner = poisoned_runner(model, num_blocks, bs, attn_mode=mode, kernel_max_q=4)
    pager = Pager(num_blocks, bs, seed=bs)

    # teacher forcing, every position compared
    scripts = [script(len(p)) for p in prompts]
    cursor = [0] * n
    paths: set[tuple] = set()
    by_kind = {"prefill": 0.0, "decode": 0.0, "verify": 0.0}
    positions, near, disagree, bad, step = 0, 0, 0, 0, 0
    while any(cursor[i] < len(scripts[i]) for i in range(n)):
        segs, ref_rows = [], []
        for i in reversed(range(n)):  # longest prompt first in the plan
            if step < STAGGER * i or cursor[i] == len(scripts[i]):
                continue
            kind, rows = scripts[i][cursor[i]]
            cursor[i] += 1
            pos = pager.lens.get(i, 0)
            segs.append(pager.segment(i, prompts[i][pos : pos + rows], kind, "all"))
            ref_rows.append(ref_logits[i][pos : pos + rows])
        step += 1
        plan = StepPlan("target", tuple(segs))
        for g in runner.pack(plan).groups:
            if isinstance(g, PrefillGroup):
                paths.add(("prefill",))
            else:
                paths.add(("gather" if g.gather else "kernel", g.qn, g.pad is not None))
        sampled, ours = runner.logits(plan)
        ref = mx.concatenate(ref_rows, axis=0)
        assert ours.shape == ref.shape and len(sampled) == ref.shape[0]
        d = mx.max(mx.abs(ours - ref), axis=-1)
        ra, oa, rm = mx.argmax(ref, axis=-1), mx.argmax(ours, axis=-1), top2_margin(ref)
        mx.eval(d, ra, oa, rm)
        d, ra, oa, rm = np.array(d), np.array(ra), np.array(oa), np.array(rm)
        assert np.isfinite(d).all(), f"step {step}: non-finite logits (an unwritten slot was read)"
        r = 0
        for seg in segs:
            rows = len(seg.tokens)
            by_kind[seg.kind] = max(by_kind[seg.kind], float(d[r : r + rows].max()))
            r += rows
        positions += len(ra)
        near += int((rm < TAU).sum())
        disagree += int((ra != oa).sum())
        bad += int(((ra != oa) & (rm >= TAU)).sum())
        del ours, ref
    assert positions == sum(len(p) for p in prompts)
    assert pager.lens == {i: len(p) for i, p in enumerate(prompts)}

    # every path this mode should use was used
    kinds = {p[0] for p in paths}
    assert "prefill" in kinds and "gather" in kinds
    if mode == "kernel":
        assert ("kernel", 1, False) in paths
        assert any(p[0] == "kernel" and p[1] in (2, 3) for p in paths)
        assert any(p[0] == "kernel" and p[2] for p in paths), "no ragged kernel group"
        assert all(p[1] > 4 for p in paths if p[0] == "gather")
    else:
        assert "kernel" not in kinds and ("gather", 1, False) in paths

    # free-running greedy, all prompts in one batch, compared up to the first near-tie
    ids = [100 + i for i in range(n)]
    first = [pager.segment(s, p, "prefill", "last") for s, p in zip(ids, prompts, strict=True)]
    plan = StepPlan("target", tuple(first))
    out = [[] for _ in range(n)]
    for _ in range(GEN):
        res = runner.execute(plan)
        for i, s in enumerate(ids):
            assert len(res.tokens[s]) == 1
            out[i].append(res.tokens[s][0])
        plan = StepPlan(
            "target", tuple(pager.segment(s, [out[i][-1]], "decode", "last")
                            for i, s in enumerate(ids))
        )  # fmt: skip
    full = 0
    for i, (ref_toks, margins) in enumerate(ref_runs):
        ties = [j for j, m in enumerate(margins) if m < TAU]
        cut = ties[0] if ties else GEN
        assert out[i][:cut] == ref_toks[:cut], f"prompt {i}: free run diverges before {cut}"
        full += out[i] == ref_toks

    d_max = max(by_kind.values())
    report(
        f"O2 {name} {mode} BS{bs}: {positions} positions in {step} steps, max abs logit diff "
        f"{d_max:.3g} (gate {GATE:g}; prefill {by_kind['prefill']:.3g}, decode "
        f"{by_kind['decode']:.3g}, verify {by_kind['verify']:.3g}), near-ties {near}, argmax "
        f"disagreements {disagree} (outside near-ties {bad}), free run full match {full}/{n}"
    )
    assert d_max <= GATE, f"max abs logit diff {d_max} above {GATE}"
    assert bad == 0, f"{bad} argmax disagreements outside near-ties"
