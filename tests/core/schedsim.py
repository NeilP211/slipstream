"""Test helper: random workloads run through Scheduler plus FakeRunner, with every check of O9.

`run_sim(seed)` builds a random configuration (block size, tiny pool, batch limits, prefill
budget, eviction policy, cache cap) and workload (arrivals, shared prompt stems, greedy and
sampled requests, EOS, teacher forcing, cancels, forks), then steps the scheduler until every
request has finished. It raises on the first violation:
- KV integrity (FakeRunner): every visible position resolves to the right record;
- I5: no planned row writes into a published or shared block;
- allocator invariants I1, I2, I3, I6 after every step;
- liveness: a step cap, and no empty plan while requests wait and nothing is running;
- outputs: each request equals the toy LM run alone (a prefix of it if cancelled);
- teardown: all blocks free or cached with ref 0.
It returns counters so callers can check the workloads exercised what they claim to.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from slipstream.core.fake import FakeRunner, ToyLM
from slipstream.core.plan import StepResult, blocks_for
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig

VOCAB = 16
MAX_STEPS = 20_000


class SimFailure(AssertionError):
    pass


@dataclass
class Expect:
    """What a request must produce: `prefix` tokens already fixed, then the toy LM run alone."""

    req: Request
    prefix: list[int] = field(default_factory=list)


def make_config(r: random.Random) -> SchedulerConfig:
    bs = r.choice([1, 2, 4, 8])
    max_seq_len = r.choice([16, 24, 40])
    base = blocks_for(max_seq_len, bs) + 1  # one maximum-length request plus the watermark
    num_blocks = min(base + r.choice([0, 0, 1, 3, 8, 20]), 99)  # under 100 keeps watermark 1
    return SchedulerConfig(
        num_blocks=num_blocks,
        block_size=bs,
        max_seqs=r.randint(1, 6),
        max_seq_len=max_seq_len,
        prefill_tokens_per_step=r.choice([1, bs, 2 * bs + 1, 8, 32]),
        prefill_tokens_idle=r.choice([4, 16, 64]),
        max_prefill_segments=r.randint(1, 4),
        evict=r.choice(["lru", "lru", "fifo", "none"]),
        cache_blocks=r.choice([None, None, 0, 2, 5]),
    )


def make_requests(r: random.Random, cfg: SchedulerConfig, n: int) -> list[tuple[int, Request]]:
    stems = [[r.randrange(VOCAB) for _ in range(r.randint(0, 3 * cfg.block_size + 2))]
             for _ in range(3)]
    out = []
    for rid in range(n):
        stem = r.choice(stems) if r.random() < 0.7 else []
        tail = [r.randrange(VOCAB) for _ in range(r.randint(0, 10))]
        prompt = (stem + tail)[: cfg.max_seq_len - 1] or [r.randrange(VOCAB)]
        room = cfg.max_seq_len - len(prompt)
        max_new = r.randint(1, min(12, room))
        forced = None
        if r.random() < 0.15:
            forced = [r.randrange(VOCAB) for _ in range(r.randint(1, max_new + 2))]
        req = Request(
            rid,
            prompt,
            max_new,
            temperature=r.choice([0.0, 0.0, 1.0]),
            seed=r.randrange(1 << 30),
            eos_ids=frozenset({r.randrange(VOCAB)}) if r.random() < 0.3 else frozenset(),
            ignore_eos=r.random() < 0.2,
            forced=forced,
        )
        out.append((r.randint(0, 30), req))
    return out


def expected_output(lm: ToyLM, e: Expect) -> list[int]:
    req = e.req
    if req.forced is not None:
        return list(req.forced[: req.budget])
    rest = lm.generate(
        list(req.prompt) + e.prefix,
        req.max_new_tokens - len(e.prefix),
        req.temperature,
        req.seed if req.seed is not None else req.req_id,
        req.eos_ids,
        req.ignore_eos,
    )
    return e.prefix + rest


def check_i5(sched: Scheduler, plan) -> None:
    bs = sched.bs
    for seg in plan.segments:
        for i in range(seg.pos // bs, blocks_for(seg.end, bs)):
            b = seg.table[i]
            blk = sched.alloc.blocks[b]
            # copies scheduled in this plan land in fresh private blocks, also ref 1
            if blk.ref != 1 or blk.hash is not None:
                raise SimFailure(
                    f"I5: seq {seg.seq_id} writes block {b} with ref {blk.ref}, hash {blk.hash!r}"
                )


def run_sim(
    seed: int,
    cfg: SchedulerConfig | None = None,
    requests: list[tuple[int, Request]] | None = None,
    cancels: float = 0.1,
    forks: float = 0.15,
) -> Counter:
    r = random.Random(seed)
    cfg = cfg or make_config(r)
    lm = ToyLM(VOCAB, seed)
    requests = requests if requests is not None else make_requests(r, cfg, r.randint(4, 14))
    sched = Scheduler(cfg, salt=b"sim")
    runner = FakeRunner(
        cfg.num_blocks, cfg.block_size, lm, expected_tokens=lambda rid: sched.seqs[rid].tokens
    )
    arrivals: dict[int, list[Request]] = {}
    for step, req in requests:
        arrivals.setdefault(step, []).append(req)
    cancel_at: dict[int, list[int]] = {}
    for step, req in requests:
        if r.random() < cancels:
            cancel_at.setdefault(step + r.randint(0, 15), []).append(req.req_id)
    expect: dict[int, Expect] = {req.req_id: Expect(req) for _, req in requests}
    stats: Counter = Counter()
    next_id = 1000
    now = 0.0
    last_arrival = max(arrivals) if arrivals else 0
    for step in range(MAX_STEPS):
        for req in arrivals.get(step, []):
            sched.submit(req, now)
        for rid in cancel_at.get(step, []):
            sched.cancel(rid)
            stats["cancel_requests"] += 1
        decoding = [s for s in sched.running if not s.prefilling]
        if decoding and r.random() < forks:
            parent = r.choice(decoding)
            child_seed = r.randrange(1 << 30)
            child = sched.fork(parent.seq_id, next_id, seed=child_seed)
            expect[next_id] = Expect(child.req, list(parent.generated))
            next_id += 1
            stats["forks"] += 1
        if not sched.has_work():
            if step > last_arrival:
                break
            continue
        plan = sched.plan(now)
        check_i5(sched, plan)
        if plan.segments:
            result = runner.execute(plan)
        else:
            if sched.waiting and not sched.running and step > last_arrival:
                raise SimFailure(f"stall at step {step}: requests wait and nothing runs")
            result = StepResult({})
        stats["copies"] += len(plan.copies)
        stats["rows"] += plan.rows
        sched.commit(plan, result, now)
        now += result.t_eval_s
        sched.alloc.check(sched.live_tables())
    else:
        raise SimFailure(f"seed {seed}: not finished after {MAX_STEPS} steps")

    for rid, e in expect.items():
        seq = sched.seqs[rid]
        if seq.finish_reason is None:
            raise SimFailure(f"request {rid} never finished")
        want = expected_output(lm, e)
        got = seq.generated
        if seq.finish_reason == "cancelled":
            if got != want[: len(got)]:
                raise SimFailure(f"request {rid} (cancelled): {got} is not a prefix of {want}")
            stats["cancelled"] += 1
            continue
        if got != want:
            raise SimFailure(f"request {rid}: output {got} != alone {want}")
        req = e.req
        if req.forced is not None:
            reason = "forced"
        elif got[-1] in req.eos_ids and not req.ignore_eos:
            reason = "stop"
        else:
            reason = "length"
        if seq.finish_reason != reason:
            raise SimFailure(f"request {rid}: finish {seq.finish_reason}, expected {reason}")
        stats["finished"] += 1
        stats["preempted_requests"] += seq.preemptions > 0
        if e.prefix:  # a fork continues from output already generated by its parent
            if seq.cached_tokens or seq.computed_tokens:
                raise SimFailure(f"fork {rid} charged for prompt admission")
            stats["inherited_tokens"] += seq.inherited_tokens
        else:
            stats["cached_tokens"] += seq.cached_tokens
    if any(b.ref for b in sched.alloc.blocks) or sched.alloc.available() != cfg.num_blocks:
        raise SimFailure("teardown: a block is still referenced")
    stats["preemptions"] += sched.preemptions
    stats["requests"] += len(expect)
    stats["kv_reads_checked"] += runner.rows_checked
    stats["steps"] += sched.steps
    return stats
