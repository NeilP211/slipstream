"""One plan mixing every attention path equals each row run alone.

The mixed plan holds 3 decode rows (three sequences of different lengths), one 3-row verify
segment and 2 prefill segments (one continuing at a position above zero and sampling its last
row, one starting at zero and sampling every row), listed in an order different from the
packing order. For every sampled row the float32 logits must be within 1e-3 of the same row of
the same sequence run alone through `ContiguousKV`. The pool starts as NaN and tables come from
a shuffled free list.

The remaining tests need no weights: plan validation, and the mapping from sampled rows back
to sequences.
"""

import mlx.core as mx
import numpy as np
import pytest
from runner_helpers import Pager, contiguous_logits, fp32_model, poisoned_runner, tiny_model

from slipstream.backend_mlx.model import PrefillGroup, TableGroup
from slipstream.backend_mlx.runner import MLXRunner
from slipstream.core.plan import Segment, StepPlan

pytestmark = pytest.mark.metal

GATE = 1e-3
# sequence -> (prompt index, context rows already in the pool, rows in the mixed plan)
LAYOUT = {
    "d0": (0, 50, 1),
    "d1": (1, 77, 1),
    "d2": (2, 120, 1),
    "v": (3, 90, 3),
    "p1": (4, 64, 70),
    "p2": (5, 0, 45),
}
SEQ = {name: i for i, name in enumerate(LAYOUT)}
ORDER = ("p1", "d0", "v", "p2", "d1", "d2")  # plan order, not the packing order
KIND = {"d0": "decode", "d1": "decode", "d2": "decode", "v": "verify", "p1": "prefill",
        "p2": "prefill"}  # fmt: skip
SAMPLE = {"d0": "last", "d1": "last", "d2": "last", "v": "all", "p1": "last", "p2": "all"}


@pytest.mark.weights
@pytest.mark.parametrize(
    "mode,kernel_max_q,bs",
    [("kernel", 5, 16), ("kernel", 5, 4), ("kernel", None, 16), ("gather", None, 16)],
)
def test_mixed_plan_equals_each_row_alone(mode, kernel_max_q, bs, report):
    model, prompts = fp32_model("smol135")
    runner = poisoned_runner(model, 64 * 16 // bs, bs, attn_mode=mode, kernel_max_q=kernel_max_q)
    pager = Pager(runner.pool.num_blocks, bs, seed=7)

    # contexts, in two steps so the tables interleave
    for part in (slice(0, 30), slice(30, None)):
        segs = []
        for name, (pi, ctx, _) in LAYOUT.items():
            toks = prompts[pi][:ctx][part]
            if toks:
                segs.append(pager.segment(SEQ[name], toks, "prefill", "none"))
        res = runner.execute(StepPlan("target", tuple(segs)))
        assert res.tokens == {}

    segs = []
    for name in ORDER:
        pi, ctx, rows = LAYOUT[name]
        segs.append(
            pager.segment(SEQ[name], prompts[pi][ctx : ctx + rows], KIND[name], SAMPLE[name])
        )
    plan = StepPlan("target", tuple(segs))

    groups = runner.pack(plan).groups
    shape = [
        "prefill" if isinstance(g, PrefillGroup) else ("gather" if g.gather else "kernel", g.qn)
        for g in groups
    ]
    verify_path = "kernel" if mode == "kernel" and kernel_max_q == 5 else "gather"
    single_path = "kernel" if mode == "kernel" else "gather"
    assert shape == [(single_path, 1), (verify_path, 3), "prefill", "prefill"]
    assert isinstance(groups[0], TableGroup) and groups[0].table.shape[0] == 3

    sampled, ours = runner.logits(plan)
    expect = []
    for name in ORDER:
        pi, ctx, rows = LAYOUT[name]
        local = [rows - 1] if SAMPLE[name] == "last" else list(range(rows))
        expect.extend((SEQ[name], ctx + i) for i in local)
    assert sampled == expect and len(sampled) == 3 + 3 + 1 + 45

    worst = {}
    r = 0
    for name in ORDER:
        pi, ctx, rows = LAYOUT[name]
        positions = [p for s, p in sampled if s == SEQ[name]]
        ref = contiguous_logits(model, prompts[pi][: ctx + rows], positions)
        got = ours[r : r + len(positions)]
        r += len(positions)
        d = float(mx.max(mx.abs(got - ref)))
        assert np.isfinite(d), f"{name}: non-finite logits"
        worst[name] = d
    assert r == ours.shape[0]
    report(
        f"flat batch smol135 {mode} kernel_max_q {runner.kernel_max_q} BS{bs}: max abs logit "
        f"diff against each row alone, " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items())
        + f" (gate {GATE:g})"
    )
    assert max(worst.values()) <= GATE


def _tiny_runner(**kw) -> tuple[MLXRunner, Pager]:
    model = tiny_model(1, hidden=64, n_heads=4, n_kv_heads=2, head_dim=16, vocab=97,
                       dtype=mx.float32)  # fmt: skip
    runner = poisoned_runner(model, 32, 4, **kw)
    return runner, Pager(32, 4, seed=3)


def test_tokens_come_back_per_sequence_in_row_order():
    a, pa = _tiny_runner()
    b, pb = _tiny_runner()
    rng = np.random.default_rng(0)
    toks = {s: rng.integers(0, 97, 12).tolist() for s in range(4)}

    def plan_for(pager):
        return StepPlan("target", (
            pager.segment(3, toks[3][:9], "prefill", "all"),
            pager.segment(0, toks[0][:1], "decode", "last"),
            pager.segment(2, toks[2][:7], "prefill", "none"),
            pager.segment(1, toks[1][:4], "verify", "all"),
        ))  # fmt: skip

    sampled, logits = a.logits(plan_for(pa))
    best = mx.argmax(logits, axis=-1).tolist()
    res = b.execute(plan_for(pb))
    assert list(res.tokens) == [3, 0, 1] and res.dists is None
    assert [len(res.tokens[s]) for s in (3, 0, 1)] == [9, 1, 4]
    flat = [t for s in (3, 0, 1) for t in res.tokens[s]]
    assert flat == best
    assert sampled == [(3, i) for i in range(9)] + [(0, 0)] + [(1, i) for i in range(4)]
    assert res.t_build_s > 0 and res.t_eval_s > 0
    # a second step continues each sequence from the pool
    nxt = StepPlan("target", (pb.segment(2, toks[2][7:8], "prefill", "last"),
                              pb.segment(0, [res.tokens[0][0]], "decode", "last")))  # fmt: skip
    res2 = b.execute(nxt)
    assert set(res2.tokens) == {2, 0}
    assert b.execute(StepPlan("target", ())).tokens == {}


def test_bad_plans_are_rejected_before_any_write():
    runner, pager = _tiny_runner()
    good = pager.segment(0, [1, 2, 3, 4, 5], "prefill", "last")
    before = [np.array(a) for a in runner.pool.arrays()]

    def seg(**kw):
        base = dict(seq_id=1, kind="decode", pos=0, tokens=(7,), table=(9,), sample="last")
        return Segment(**{**base, **kw})

    bad_plans = [
        StepPlan("draft", (good,)),  # wrong KV space
        StepPlan("target", (good, good)),  # one sequence twice
        StepPlan("target", (seg(pos=4),)),  # table does not cover position 4
        StepPlan("target", (seg(table=(32,)),)),  # block outside the pool
        StepPlan("target", (seg(table=(-1,)),)),
        StepPlan("target", (seg(tokens=()),)),  # no rows
        StepPlan("target", (good, seg(table=(good.table[0],)))),  # two rows on one slot
        StepPlan("target", (seg(temperature=0.7),)),  # sampled row without a uniform
        StepPlan("target", (seg(temperature=0.7, u=(0.5,), top_p=0.0),)),
        StepPlan("target", (seg(sample="first"),)),
    ]
    for plan in bad_plans:
        with pytest.raises(ValueError):
            runner.execute(plan)
    for a, old in zip(runner.pool.arrays(), before, strict=True):
        assert np.array_equal(np.array(a), old, equal_nan=True)
    assert runner.execute(StepPlan("target", (good,))).tokens.keys() == {0}
    with pytest.raises(ValueError):
        MLXRunner(runner.model, 4, 4, attn_mode="dense")


def test_geometry_matches_the_pool():
    runner, _ = _tiny_runner(pool_dtype=mx.float16)
    g = runner.geometry
    assert (g.layers, g.n_kv_heads, g.head_dim, g.dtype_bytes, g.vocab_size) == (2, 2, 16, 2, 97)
    assert g.bytes_per_token() * runner.pool.num_slots == runner.pool.nbytes
