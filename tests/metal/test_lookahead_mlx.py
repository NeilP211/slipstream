"""Lookahead decode on the MLX runner: the same tokens as the synchronous engine.

Twelve requests of mixed lengths (wikitext prompt windows, greedy and sampled, some with an EOS
id taken from the synchronous run so that the step after the EOS is wasted) run through two
engines on the same float32 weights: synchronous and with lookahead. Every output must be
identical, lookahead steps must actually happen, and the allocator must end clean. The
runner's `launch` and `finish` must equal `execute` step by step."""

import pytest
from runner_helpers import fp32_model

from slipstream.backend_mlx.runner import MLXRunner
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine

pytestmark = [pytest.mark.metal, pytest.mark.weights]

BLOCKS, BS = 160, 16


def _engine(model, lookahead):
    cfg = SchedulerConfig(num_blocks=BLOCKS, block_size=BS, max_seq_len=BLOCKS * BS,
                          max_seqs=8, prefill_tokens_per_step=128)
    return Engine(Scheduler(cfg), MLXRunner(model, BLOCKS, BS), lookahead=lookahead)


def _requests(prompts, eos_from=None):
    reqs = []
    for i in range(12):
        p = prompts[i % len(prompts)][: 24 + 17 * i]
        temp = 0.0 if i % 3 else 0.9
        eos = frozenset()
        if eos_from is not None and i % 4 == 1:
            eos = frozenset({eos_from[i][5]})  # stop at (or before) the sixth token
        reqs.append(Request(i, p, 12 + 3 * i, temperature=temp, seed=100 + i, eos_ids=eos))
    return reqs


def _run(model, reqs, lookahead):
    eng = _engine(model, lookahead)
    for q in reqs[:6]:
        eng.submit(q)
    for _ in range(3):
        eng.step()
    for q in reqs[6:]:  # staggered arrivals: lookahead stops and restarts around admissions
        eng.submit(q)
    eng.run_until_idle()
    eng.scheduler.alloc.check([])
    return eng, {q.req_id: list(eng.seq(q.req_id).generated) for q in reqs}


def test_lookahead_engine_equals_synchronous(report):
    model, prompts = fp32_model("smol135")
    _, plain = _run(model, _requests(prompts), False)
    reqs = _requests(prompts, eos_from=plain)
    sync, out_sync = _run(model, reqs, False)
    ahead, out_ahead = _run(model, reqs, True)
    assert out_ahead == out_sync
    stopped = sum(sync.seq(q.req_id).finish_reason == "stop" for q in reqs)
    assert stopped >= 1
    assert ahead.lookahead_steps > 0
    report(f"lookahead equals synchronous: 12 requests, {sum(map(len, out_sync.values()))} "
           f"tokens, {stopped} stopped at EOS, {ahead.lookahead_steps} of {ahead.steps} steps "
           f"launched ahead")


def test_launch_finish_equals_execute():
    model, prompts = fp32_model("smol135")
    reqs = [Request(i, prompts[i][:40], 6) for i in range(3)]
    a, b = _engine(model, False), _engine(model, False)
    for q in reqs:
        a.submit(q)
        b.scheduler.submit(Request(q.req_id, q.prompt, q.max_new_tokens))
    while a.has_work():
        a.step()
        plan = b.scheduler.plan(b.now)
        if plan.segments:
            res = b.runner.finish(b.runner.launch(plan))
        else:
            res = b.runner.execute(plan)
        b.scheduler.commit(plan, res, b.now)
    for q in reqs:
        assert a.seq(q.req_id).generated == b.seq(q.req_id).generated
