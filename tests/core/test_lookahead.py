"""Lookahead decode (Scheduler.plan_ahead, Engine lookahead, FakeRunner.launch/finish) and the
engine's step-time breakdown.

The lookahead engine must produce exactly the outputs of the synchronous engine, and the
FakeRunner's KV-integrity check must hold on every row, including the wasted row a sequence
gets in the step after its EOS."""

import random

import pytest

from slipstream.core.fake import FakeRunner, ToyLM
from slipstream.core.plan import PENDING
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine


def make(lookahead, num_blocks=40, bs=4, max_seqs=4, prefill=8, expected=None):
    cfg = SchedulerConfig(num_blocks=num_blocks, block_size=bs, max_seq_len=96,
                          max_seqs=max_seqs, prefill_tokens_per_step=prefill)
    lm = ToyLM(16, seed=5)
    sched = Scheduler(cfg)
    runner = FakeRunner(num_blocks, bs, lm, expected_tokens=expected)
    return Engine(sched, runner, clock="sim", lookahead=lookahead), lm


def workload(seed):
    r = random.Random(seed)
    stem = [r.randrange(16) for _ in range(9)]
    reqs = []
    for i in range(r.randint(2, 9)):
        tail = [r.randrange(16) for _ in range(r.randint(1, 10))]
        prompt = (stem if r.random() < 0.5 else []) + tail
        eos = frozenset({r.randrange(16)}) if r.random() < 0.5 else frozenset()
        reqs.append(Request(i, prompt, r.randint(1, 30), temperature=r.choice([0.0, 0.8]),
                            seed=r.randrange(1000), eos_ids=eos))
    return reqs


def drive(eng, reqs, seed, cancel=False):
    """Submit with random gaps (and maybe one cancel); return every event."""
    r = random.Random(seed + 1000)
    pending = list(reqs)
    events = []
    cancelled = False
    while pending or eng.has_work():
        if pending and r.random() < 0.3:
            eng.submit(pending.pop(0))
        if cancel and not cancelled and eng.steps > 6:
            eng.cancel(reqs[0].req_id)
            cancelled = True
        if eng.has_work():
            events += eng.step()
        elif pending:
            eng.submit(pending.pop(0))
    return events


@pytest.mark.parametrize("num_blocks", [40, 12])  # 12 forces preemption on most seeds
@pytest.mark.parametrize("seed", range(30))
def test_lookahead_equals_synchronous_and_keeps_kv_integrity(seed, num_blocks):
    reqs = workload(seed)
    sync, lm = make(False, num_blocks=num_blocks)
    ahead, _ = make(True, num_blocks=num_blocks)
    ev_sync = drive(sync, reqs, seed)
    ev_ahead = drive(ahead, [Request(**vars_of(q)) for q in reqs], seed)
    for q in reqs:
        a, b = sync.seq(q.req_id), ahead.seq(q.req_id)
        if a is None:  # too large for the pool: rejected by both
            assert b is None and q.req_id in sync.errors and q.req_id in ahead.errors
            continue
        assert b.generated == a.generated, f"request {q.req_id}"
        assert b.finish_reason == a.finish_reason
        assert a.generated == lm.generate(q.prompt, q.max_new_tokens, q.temperature, q.seed,
                                          q.eos_ids)
    def per_request(evs):
        out = {}
        for e in evs:
            out.setdefault(e.req_id, []).append((e.token, e.finish_reason))
        return out

    assert per_request(ev_ahead) == per_request(ev_sync)
    ahead.scheduler.alloc.check([])
    assert not ahead.has_work()


def vars_of(q: Request) -> dict:
    return {f: getattr(q, f) for f in q.__dataclass_fields__}


def test_lookahead_steps_happen_and_eos_row_is_wasted_safely():
    # One long greedy request: after its prefill every decode step can look ahead.
    eng, lm = make(True)
    out = lm.generate([1, 2, 3], 20)
    eos = out[9]
    first = out.index(eos)
    eng.submit(Request(0, [1, 2, 3], 20, eos_ids=frozenset({eos})))
    eng.run_until_idle()
    s = eng.seq(0)
    assert s.finish_reason == "stop" and s.generated == out[: first + 1]
    assert first >= 3
    # one prefill step, then `first` decode steps; every decode step launched a lookahead step,
    # and the one launched with the EOS step ran and was dropped at commit
    assert eng.lookahead_steps == first
    assert eng.steps == first + 2 and eng.runner.step == eng.steps
    eng.scheduler.alloc.check([])


def test_lookahead_with_expected_history_check():
    reqs = workload(7)
    expected = {}
    eng, lm = make(True, expected=lambda sid: expected[sid])
    for q in reqs:
        expected[q.req_id] = list(q.prompt) + lm.generate(
            q.prompt, q.max_new_tokens, q.temperature, q.seed, q.eos_ids)
    drive(eng, reqs, 7)
    assert eng.lookahead_steps > 0


def test_lookahead_with_cancel():
    for seed in range(10):
        reqs = workload(seed)
        sync, _ = make(False)
        ahead, _ = make(True)
        drive(sync, reqs, seed, cancel=True)
        drive(ahead, [Request(**vars_of(q)) for q in reqs], seed, cancel=True)
        ahead.scheduler.alloc.check([])
        assert ahead.seq(0).finish_reason == sync.seq(0).finish_reason


def _decoding(eng, reqs):
    for q in reqs:
        eng.submit(q)
    for _ in range(50):
        eng.step()
        if all(not eng.seq(q.req_id).prefilling for q in reqs):
            return
    raise AssertionError("never reached decode")


def test_plan_ahead_refuses_unsafe_states():
    eng, _ = make(False)
    sched = eng.scheduler
    _decoding(eng, [Request(0, [1, 2, 3], 10), Request(1, [4, 5], 10)])
    plan = sched.plan(eng.now)
    ahead = sched.plan_ahead(plan)
    assert ahead is not None and ahead.follows
    assert [s.pos for s in ahead.segments] == [s.pos + 1 for s in plan.segments]
    assert all(s.tokens == (PENDING,) and s.sample == "last" for s in ahead.segments)
    # a waiting request: the next plan must be a normal one (admission)
    sched.submit(Request(2, [7, 7], 4))
    assert sched.plan_ahead(plan) is None


def test_plan_ahead_refuses_last_token_forced_and_prefill():
    eng, _ = make(False)
    sched = eng.scheduler
    _decoding(eng, [Request(0, [1, 2, 3], 10)])
    seq = eng.seq(0)
    plan = sched.plan(eng.now)
    assert sched.plan_ahead(plan) is not None
    # the planned step will be the request's last token: no lookahead
    seq.req = Request(0, [1, 2, 3], len(seq.generated) + 1)
    assert sched.plan_ahead(plan) is None
    seq.req = Request(0, [1, 2, 3], 10, forced=tuple(range(10)))
    assert sched.plan_ahead(plan) is None


def test_plan_ahead_needs_no_preemption():
    # pool with nothing to spare: the lookahead row needs a block the pool cannot give
    eng, _ = make(False, num_blocks=4, bs=2, max_seqs=1)
    sched = eng.scheduler
    sched.cfg.max_seq_len = 8
    _decoding(eng, [Request(0, [1, 2, 3], 3)])
    plan = sched.plan(eng.now)
    st = eng.seq(0).state
    end = plan.segments[0].pos + 2
    if sched.alloc.blocks_needed(st, end) > sched.alloc.available():
        assert sched.plan_ahead(plan) is None


def test_step_timing_breakdown():
    eng, _ = make(False)
    eng.submit(Request(0, [1, 2, 3, 4], 6))
    eng.run_until_idle()
    t = eng.timing()
    assert t["steps"] == eng.steps and t["steps"] > 0
    for k in ("plan_s", "build_s", "eval_s", "commit_s", "host_s", "step_s"):
        assert t[k] >= 0.0
    assert t["host_s"] == pytest.approx(t["step_s"] - t["build_s"] - t["eval_s"], abs=1e-9)
    assert eng.last_timing is not None and set(eng.last_timing) >= {"plan_s", "eval_s"}
