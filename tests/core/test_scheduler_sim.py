"""O9 without speculation: the scheduler driven by FakeRunner over random workloads, plus
targeted tests of admission, chunked prefill, preemption, cancels, forks and teacher forcing."""

from __future__ import annotations

import random
from collections import Counter

import pytest
from mutants import substitute_prefix
from schedsim import VOCAB, Expect, expected_output, run_sim

from slipstream.core.fake import FakeRunner, KVIntegrityError, ToyLM
from slipstream.core.plan import Segment, StepPlan, StepResult, blocks_for, slot_of
from slipstream.core.scheduler import Request, RequestRejected, Scheduler, SchedulerConfig

SEEDS = 200


def drive(sched: Scheduler, runner: FakeRunner, max_steps: int = 10_000) -> list[StepPlan]:
    plans = []
    for _ in range(max_steps):
        if not sched.has_work():
            return plans
        plan = sched.plan()
        result = runner.execute(plan) if plan.segments else StepResult({})
        sched.commit(plan, result)
        sched.alloc.check(sched.live_tables())
        plans.append(plan)
    raise AssertionError("did not finish")


def test_o9_random_workloads(report):
    total: Counter = Counter()
    for seed in range(SEEDS):
        total += run_sim(seed)
    # the workloads must exercise what O9 claims, or the pass is vacuous
    assert total["preemptions"] > 0
    assert total["cancelled"] > 0
    assert total["forks"] > 0 and total["copies"] > 0
    assert total["cached_tokens"] > 0
    assert total["finished"] + total["cancelled"] == total["requests"]
    report(
        f"O9 sim {SEEDS} seeds: {total['requests']} requests ({total['finished']} finished, "
        f"{total['cancelled']} cancelled), {total['preemptions']} preemptions, "
        f"{total['forks']} forks ({total['inherited_tokens']} inherited KV tokens), "
        f"{total['copies']} block copies, {total['cached_tokens']} cached prompt tokens, "
        f"{total['kv_reads_checked']} KV reads checked, 0 integrity violations"
    )


def test_liveness_pool_holds_exactly_one_max_length_request_plus_watermark():
    bs, max_len = 4, 32
    cfg = SchedulerConfig(
        num_blocks=blocks_for(max_len, bs) + 1, block_size=bs, max_seqs=6, max_seq_len=max_len,
        prefill_tokens_per_step=8, prefill_tokens_idle=16, max_prefill_segments=4,
    )
    assert cfg.watermark == 1 and cfg.num_blocks == blocks_for(max_len, bs) + cfg.watermark
    r = random.Random(7)
    reqs = []
    for rid in range(12):
        plen = r.randint(1, 8) if rid else max_len - 1  # every request is maximum length
        reqs.append((0, Request(rid, [r.randrange(VOCAB) for _ in range(plen)], max_len - plen,
                                temperature=1.0, seed=rid, ignore_eos=True)))
    stats = run_sim(11, cfg, reqs, cancels=0.0, forks=0.0)
    assert stats["finished"] == 12
    assert stats["preemptions"] > 0  # the pool is tight enough to force recompute


def test_request_larger_than_pool_or_max_len_is_rejected():
    cfg = SchedulerConfig(num_blocks=5, block_size=4, max_seq_len=100)
    s = Scheduler(cfg)
    with pytest.raises(RequestRejected):
        s.submit(Request(0, [1] * 14, 4))  # 18 tokens = 5 blocks, plus watermark = 6 > 5
    s.submit(Request(1, [1] * 12, 4))  # 16 tokens = 4 blocks + 1
    cfg2 = SchedulerConfig(num_blocks=50, block_size=4, max_seq_len=10)
    with pytest.raises(RequestRejected):
        Scheduler(cfg2).submit(Request(0, [1] * 8, 3))


def test_chunked_prefill_respects_budget_and_segment_cap():
    cfg = SchedulerConfig(
        num_blocks=64, block_size=4, max_seqs=8,
        prefill_tokens_per_step=10, prefill_tokens_idle=10, max_prefill_segments=2,
    )
    s = Scheduler(cfg)
    for rid in range(3):
        s.submit(Request(rid, list(range(1, 15)), 2))
    plan = s.plan()
    assert [g.seq_id for g in plan.segments] == [0]  # 14 > 10: first request takes the budget
    assert plan.rows == 10 and plan.segments[0].sample == "none"
    s.commit(plan, FakeRunner(64, 4).execute(plan))
    plan = s.plan()
    assert [(g.seq_id, len(g.tokens)) for g in plan.segments] == [(0, 4), (1, 6)]
    assert plan.segments[0].sample == "last"


def test_decode_rows_come_first_and_get_a_sample_uniform():
    cfg = SchedulerConfig(num_blocks=64, block_size=4, prefill_tokens_per_step=4)
    s = Scheduler(cfg)
    runner = FakeRunner(64, 4)
    s.submit(Request(0, [3, 1, 4], 5, temperature=1.0, seed=9))
    s.commit(p := s.plan(), runner.execute(p))
    s.submit(Request(1, list(range(12)), 5))
    plan = s.plan()
    assert [g.kind for g in plan.segments] == ["decode", "prefill"]
    d = plan.segments[0]
    assert d.pos == 3 and len(d.tokens) == 1 and d.sample == "last" and len(d.u) == 1
    assert plan.segments[1].tokens == tuple(range(4))  # budget 4 with decode rows present


def test_admission_is_fcfs_without_skip_ahead():
    cfg = SchedulerConfig(num_blocks=12, block_size=4, max_seqs=8, prefill_tokens_idle=64)
    s = Scheduler(cfg)
    s.submit(Request(0, [1] * 20, 4))  # needs 6 blocks + 1 watermark
    s.submit(Request(1, [2] * 20, 4))  # does not fit beside request 0
    s.submit(Request(2, [3] * 2, 1))  # would fit, but must not jump ahead
    s.plan()
    assert [q.seq_id for q in s.running] == [0]
    assert [q.seq_id for q in s.waiting] == [1, 2]


def test_prefix_hit_reports_cached_tokens_and_leaves_one_token_to_compute():
    cfg = SchedulerConfig(num_blocks=32, block_size=4)
    s = Scheduler(cfg)
    runner = FakeRunner(32, 4)
    prompt = list(range(1, 13))  # 3 full blocks
    s.submit(Request(0, prompt, 2))
    drive(s, runner)
    s.submit(Request(1, prompt, 2))
    s.submit(Request(2, prompt[:9], 2))
    drive(s, runner)
    assert s.seqs[1].cached_tokens == 8  # never the whole prompt: 12 - 1 = 11 -> 2 blocks
    assert s.seqs[2].cached_tokens == 8
    assert s.seqs[1].computed_tokens == 4
    lm = runner.lm
    for rid in (1, 2):
        e = Expect(s.seqs[rid].req)
        assert s.seqs[rid].generated == expected_output(lm, e)


def test_preemption_takes_the_most_recently_admitted_and_never_the_earliest():
    bs = 2
    cfg = SchedulerConfig(num_blocks=9, block_size=bs, max_seqs=4, max_seq_len=16,
                          prefill_tokens_idle=64, prefill_tokens_per_step=64)
    s = Scheduler(cfg)
    runner = FakeRunner(9, bs)
    for rid in range(3):
        s.submit(Request(rid, [rid + 1] * 2, 12, ignore_eos=True))
    victims = []
    for _ in range(200):
        if not s.has_work():
            break
        before = [q.seq_id for q in s.running]
        plan = s.plan()
        after = [q.seq_id for q in s.running]
        gone = [rid for rid in before if rid not in after and s.seqs[rid].finish_reason is None]
        assert not gone or before[0] not in gone, "the earliest running sequence was preempted"
        assert gone == before[len(before) - len(gone) :], "victims are not the latest admitted"
        victims += gone
        s.commit(plan, runner.execute(plan) if plan.segments else StepResult({}))
        s.alloc.check(s.live_tables())
    assert victims, "pool was meant to force preemption"
    assert all(s.seqs[r].finish_reason == "length" for r in range(3))
    assert sum(s.seqs[r].recomputed_tokens for r in range(3)) > 0


@pytest.mark.parametrize(
    "bs, prompt_len, budget, positions, repeated",
    [
        # Interrupted prefill: four of eight committed positions survive.
        (4, 11, 1, [*range(8), *range(4, 11)], 4),
        # Decode: the pending token at position four has never been run.
        (2, 1, 7, [*range(4), *range(2, 7)], 2),
    ],
)
def test_recomputation_counts_only_repeated_rows(bs, prompt_len, budget, positions, repeated):
    s = Scheduler(SchedulerConfig(
        num_blocks=5, block_size=bs, prefill_tokens_idle=1, prefill_tokens_per_step=1,
    ))
    s.submit(Request(0, [0], 4 * bs - 1))
    victim = s.submit(Request(1, [1] * prompt_len, budget))
    plans = drive(s, FakeRunner(5, bs))
    assert victim.preemptions == 1
    assert [g.pos for p in plans for g in p.segments if g.seq_id == 1] == positions
    assert victim.recomputed_tokens == repeated


def test_repeated_preemption_charges_only_committed_work_and_keeps_high_water_mark():
    s = Scheduler(SchedulerConfig(num_blocks=5, block_size=2, prefill_tokens_idle=2,
                                  evict="none"))
    runner = FakeRunner(5, 2)
    seq = s.submit(Request(0, [1] * 5, 1))
    for _ in range(2):
        s.commit(p := s.plan(), runner.execute(p))
    assert seq.state.len_t == 4
    s._preempt(seq)
    plan = s.plan()
    assert seq.recomputed_tokens == 0
    s.commit(plan, runner.execute(plan))
    assert seq.recomputed_tokens == 2
    s._preempt(seq)
    drive(s, runner)
    assert seq.recomputed_tokens == 2 + 4


def test_cancel_releases_blocks_and_keeps_published_ones_cached():
    cfg = SchedulerConfig(num_blocks=16, block_size=2)
    s = Scheduler(cfg)
    runner = FakeRunner(16, 2)
    s.submit(Request(0, [5, 6, 7, 8, 9], 10, ignore_eos=True))
    for _ in range(3):
        s.commit(p := s.plan(), runner.execute(p))
    s.cancel(0)
    s.commit(p := s.plan(), runner.execute(p) if p.segments else StepResult({}))
    assert s.seqs[0].finish_reason == "cancelled"
    assert s.alloc.live_count() == 0 and s.index.cached_count() > 0
    assert not s.has_work()


def test_teacher_forcing_replaces_sampled_tokens():
    cfg = SchedulerConfig(num_blocks=16, block_size=4)
    s = Scheduler(cfg)
    s.submit(Request(0, [1, 2, 3], 10, eos_ids={7}, forced=[7, 7, 1, 2]))
    drive(s, FakeRunner(16, 4))
    assert s.seqs[0].generated == [7, 7, 1, 2]  # EOS ignored, length is min(10, 4)
    assert s.seqs[0].finish_reason == "forced"


def test_fork_does_not_repeat_the_parents_cache_admission():
    cfg = SchedulerConfig(num_blocks=8, block_size=2)
    calls = [(0, Request(0, [1, 2], 1)), (1, Request(1, [1, 2, 3], 2))]
    stats = run_sim(0, cfg, calls, cancels=0.0, forks=1.0)
    assert stats["forks"] == 1
    assert stats["cached_tokens"] == 2
    assert stats["inherited_tokens"] == 3


def test_fork_shares_blocks_and_the_first_write_copies_once():
    bs = 4
    cfg = SchedulerConfig(num_blocks=16, block_size=bs)
    s = Scheduler(cfg)
    runner = FakeRunner(16, bs)
    s.submit(Request(0, [1, 2, 3, 4, 5, 6], 6, temperature=1.0, seed=1, ignore_eos=True))
    s.commit(p := s.plan(), runner.execute(p))  # prefill, 6 positions pending 1
    parent = s.seqs[0]
    child = s.fork(0, 1, seed=2)
    assert child.state.table == parent.state.table
    assert child.computed_tokens == child.cached_tokens == 0
    assert child.inherited_tokens == 6
    plan = s.plan()
    assert len(plan.copies) == 1  # parent's write into the shared tail block
    s.commit(plan, runner.execute(plan))
    assert s.seqs[0].state.table[0] == s.seqs[1].state.table[0]  # full block still shared
    assert s.seqs[0].state.table[1] != s.seqs[1].state.table[1]
    drive(s, runner)
    lm = runner.lm
    prefix = [parent.generated[0]]
    assert s.seqs[1].generated == expected_output(lm, Expect(s.seqs[1].req, prefix))
    assert s.seqs[0].generated == expected_output(lm, Expect(s.seqs[0].req))


@pytest.mark.mutants
def test_fake_runner_rejects_another_requests_valid_prefix():
    # Both full blocks exist. A wrong hit has a coherent hash chain and teacher
    # forcing hides any change in the sampled token from the output comparison.
    calls = [
        (0, Request(0, [1, 2], 1)),
        (0, Request(1, [3, 4], 1)),
        (1, Request(2, [3, 4, 7], 1, forced=[5])),
    ]
    cfg = SchedulerConfig(num_blocks=8, block_size=2)
    with substitute_prefix((3, 4, 7), (1, 2, 7)):
        with pytest.raises(KVIntegrityError, match="seq 2 .*position 0 disagrees"):
            run_sim(0, cfg, calls, cancels=0.0, forks=0.0)


def test_fake_runner_rejects_a_read_through_a_wrong_table():
    lm = ToyLM(VOCAB, 0)
    runner = FakeRunner(8, 2, lm)
    seg = Segment(0, "prefill", 0, (1, 2, 3), (0, 1), "last", u=(0.5,))
    runner.execute(StepPlan("target", (seg,)))
    bad = Segment(1, "decode", 3, (4,), (0, 2), "last", u=(0.5,))  # block 2 never written
    with pytest.raises(KVIntegrityError):
        runner.execute(StepPlan("target", (bad,)))
    assert slot_of((5, 3), 2, 2) == 6
