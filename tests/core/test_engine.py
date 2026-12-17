"""Engine loop over FakeRunner: outputs, rejections, cancels and the simulated clock."""

import random

import pytest

from slipstream.core.fake import CostModel, FakeRunner, ToyLM
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine


def make_engine(num_blocks=24, bs=4, max_seq_len=64, max_seqs=4, clock="sim"):
    cfg = SchedulerConfig(num_blocks=num_blocks, block_size=bs, max_seq_len=max_seq_len,
                          max_seqs=max_seqs, prefill_tokens_per_step=8)
    lm = ToyLM(16, seed=3)
    return Engine(Scheduler(cfg), FakeRunner(num_blocks, bs, lm), clock=clock), lm


@pytest.mark.parametrize("seed", range(20))
def test_outputs_equal_toy_lm_alone(seed):
    r = random.Random(seed)
    eng, lm = make_engine()
    reqs = []
    stem = [r.randrange(16) for _ in range(9)]
    for i in range(r.randint(3, 10)):
        tail = [r.randrange(16) for _ in range(r.randint(1, 8))]
        prompt = (stem if r.random() < 0.6 else []) + tail
        reqs.append(Request(i, prompt, r.randint(1, 12), temperature=r.choice([0.0, 1.0]),
                            seed=r.randrange(1000)))
    pending = list(reqs)
    seen = []
    while pending or eng.has_work():
        if pending and r.random() < 0.4:
            eng.submit(pending.pop(0))
        if eng.has_work():
            seen += eng.step()
        elif pending:
            eng.submit(pending.pop(0))
    for q in reqs:
        s = eng.seq(q.req_id)
        assert s.finish_reason == "length"
        assert s.generated == lm.generate(q.prompt, q.max_new_tokens, q.temperature, q.seed)
    assert sum(e.token is not None for e in seen) == sum(q.max_new_tokens for q in reqs)
    eng.scheduler.alloc.check([])


def test_rejected_request_becomes_an_error_event():
    eng, _ = make_engine(num_blocks=8, max_seq_len=1000)
    eng.submit(Request(0, list(range(40)), 4))  # needs 11 blocks plus the watermark
    eng.submit(Request(1, [1, 2, 3], 2))
    events = eng.run_until_idle()
    assert events[0].req_id == 0 and events[0].finish_reason == "error"
    assert "blocks" in eng.errors[0]
    assert eng.seq(0) is None
    assert eng.seq(1).finish_reason == "length"


def test_cancel_through_inbox():
    eng, _ = make_engine()
    eng.submit(Request(0, [1, 2, 3, 4, 5], 50))
    eng.step()
    eng.step()
    eng.cancel(0)
    events = eng.run_until_idle()
    assert events[-1].finish_reason == "cancelled"
    assert eng.seq(0).finish_reason == "cancelled"
    assert 0 < len(eng.seq(0).generated) < 50


def test_sim_clock_advances_by_cost_model_and_jumps_idle_gaps():
    eng, _ = make_engine()
    cost = CostModel()
    assert eng.now == 0.0
    eng.wait_until(2.5)
    assert eng.now == 2.5
    eng.submit(Request(0, [1, 2, 3], 3))
    eng.step()
    s = eng.seq(0)
    assert s.t_submit == 2.5 and s.t_admit == 2.5
    assert s.t_first == pytest.approx(2.5 + cost.fixed_s + 3 * cost.per_row_s + 6 * cost.per_kv_s)
    eng.run_until_idle()
    assert s.t_finish > s.t_first
    eng.wait_until(1.0)  # never goes back
    assert eng.now == s.t_finish


def test_peak_live_blocks_tracked():
    eng, _ = make_engine(bs=4)
    eng.submit(Request(0, list(range(10)), 6))  # 16 positions, 15 written -> 4 blocks
    eng.run_until_idle()
    assert eng.peak_live_blocks == 4


def test_peak_live_blocks_includes_allocation_before_same_plan_preemption():
    eng, _ = make_engine(num_blocks=5, bs=2)
    for rid in (0, 1):
        eng.submit(Request(rid, [rid], 7))
    eng.run_until_idle()
    assert eng.scheduler.preemptions == 1
    assert eng.peak_live_blocks == 5
    assert eng.scheduler.alloc.live_count() == 0


def test_on_event_callback_sees_every_event():
    got = []
    eng, _ = make_engine()
    eng.on_event = got.append
    eng.submit(Request(0, [5, 6], 3))
    events = eng.run_until_idle()
    assert got == events and len(events) == 3


def test_unknown_clock_rejected():
    with pytest.raises(ValueError):
        make_engine(clock="tsc")
