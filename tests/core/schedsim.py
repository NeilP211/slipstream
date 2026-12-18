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

With `spec_k >= 1` the same workloads run with speculation: a target `FakeRunner` and a draft
`FakeRunner` (a noisy copy of the toy LM) mirror one block table, `SpecController` runs each
iteration, I5 is checked on every draft and verify plan, and the expected output of a request
is the speculative reference run alone (`spec_expected`). After every step the harness also
checks that no running sequence has a published block past its committed length in every KV
space (tentative rows are never published).
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from slipstream.core import rng, specmath
from slipstream.core.fake import DraftToyLM, FakeRunner, ToyLM
from slipstream.core.plan import SpecResult, StepResult, blocks_for
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.spec import SpecController

VOCAB = 16
MAX_STEPS = 20_000
NOISE = [0.0, 0.0, 0.3, 1.0, 3.0]  # draft noise; 0 means every draft is accepted


class SimFailure(AssertionError):
    pass


@dataclass
class Expect:
    """What a request must produce: `prefix` tokens already fixed, then the toy LM run alone."""

    req: Request
    prefix: list[int] = field(default_factory=list)


def make_config(r: random.Random, spec_k: int = 0) -> SchedulerConfig:
    bs = r.choice([1, 2, 4, 8])
    max_seq_len = r.choice([16, 24, 40])
    base = blocks_for(max_seq_len + spec_k, bs) + 1  # one maximum-length request + watermark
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
        spec_k=spec_k,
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


def spec_expected(target: ToyLM, draft: ToyLM, e: Expect, k: int) -> list[int]:
    """Output of a request run alone under speculation with draft length `k`: the first token
    is sampled after the prefill (stream 0), then every iteration is `specmath.spec_iteration`
    (or its greedy case) from the committed tokens, cut at EOS or `max_new_tokens`."""
    req = e.req
    if req.forced is not None:
        return list(req.forced[: req.budget])
    seed = req.seed if req.seed is not None else req.req_id
    temp = req.temperature
    t_dist = temp if temp > 0 else 1.0
    out = list(e.prefix)

    def done() -> bool:
        stop = bool(out) and out[-1] in req.eos_ids and not req.ignore_eos
        return stop or len(out) >= req.max_new_tokens

    def p_target(ctx):
        return target.probs(target.prefix_hash(ctx), t_dist)

    def q_draft(ctx):
        return draft.probs(draft.prefix_hash(ctx), t_dist)

    if not out:
        h = target.prefix_hash(req.prompt)
        out.append(target.sample(h, temp, rng.uniform(seed, len(req.prompt), rng.STREAM_TOKEN)))
    while not done():
        ctx = tuple(req.prompt) + tuple(out)
        if temp > 0:
            toks = specmath.spec_iteration(p_target, q_draft, ctx, k, seed)
        else:
            toks = specmath.spec_iteration_greedy(p_target, q_draft, ctx, k)
        for t in toks:
            out.append(t)
            if done():
                break
    return out


class CheckedRunner:
    """Checks I5 on every plan before the wrapped runner executes it."""

    def __init__(self, inner: FakeRunner, sched: Scheduler):
        self.inner = inner
        self.sched = sched
        self.geometry = inner.geometry

    def execute(self, plan):
        check_i5(self.sched, plan)
        return self.inner.execute(plan)

    def accept(self, verify, drafts, req):
        return self.inner.accept(verify, drafts, req)


def check_published(sched: Scheduler) -> None:
    for s in sched.running:
        st = s.state
        if st.published * sched.bs > st.committed():
            raise SimFailure(
                f"tentative rows published: seq {s.seq_id} has {st.published} published blocks "
                f"but {st.committed()} positions committed in every KV space"
            )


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
    spec_k: int = 0,
    noise: float | None = None,
) -> Counter:
    r = random.Random(seed)
    cfg = cfg or make_config(r, spec_k)
    lm = ToyLM(VOCAB, seed)
    requests = requests if requests is not None else make_requests(r, cfg, r.randint(4, 14))
    sched = Scheduler(cfg, salt=b"sim")

    def history(rid):
        return sched.seqs[rid].tokens

    runner = FakeRunner(cfg.num_blocks, cfg.block_size, lm, expected_tokens=history)
    spec = None
    if cfg.spec_k:
        dlm = DraftToyLM(lm, noise if noise is not None else r.choice(NOISE), seed)
        runner = FakeRunner(cfg.num_blocks, cfg.block_size, lm, expected_tokens=history,
                            space="target")
        draft = FakeRunner(cfg.num_blocks, cfg.block_size, dlm, expected_tokens=history,
                           space="draft")
        spec = SpecController(CheckedRunner(runner, sched), CheckedRunner(draft, sched))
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
        if spec is None:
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
        else:
            behind = {s.seq_id: (s.preemptions, s.state.len_d < s.state.len_t)
                      for s in sched.running if not s.prefilling}
            sp = sched.plan_spec(now)
            for sid, (n, was_behind) in behind.items():
                if sched.seqs[sid].preemptions > n:
                    stats["preempted_decoding"] += 1
                    stats["preempted_behind"] += was_behind
            if not sp.empty:
                res = spec.execute(sp)
            else:
                if sched.waiting and not sched.running and step > last_arrival:
                    raise SimFailure(f"stall at step {step}: requests wait and nothing runs")
                res = SpecResult.empty()
            stats["copies"] += len(sp.target.copies)
            stats["draft_copies"] += len(sp.draft.copies)
            sched.commit_spec(sp, res, now)
            now += res.t_s
        sched.alloc.check(sched.live_tables())
        check_published(sched)
    else:
        raise SimFailure(f"seed {seed}: not finished after {MAX_STEPS} steps")

    for rid, e in expect.items():
        seq = sched.seqs[rid]
        if seq.finish_reason is None:
            raise SimFailure(f"request {rid} never finished")
        want = spec_expected(lm, dlm, e, cfg.spec_k) if spec else expected_output(lm, e)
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
    if spec is not None:
        stats["kv_reads_checked"] += draft.rows_checked
        stats["spec_rows"] += spec.rows
        stats["catch_up"] += spec.catch_up
        stats["drafts_proposed"] += spec.proposed
        stats["drafts_accepted"] += spec.accepted
        stats["preempted_planned"] += sched.preempted_planned
    return stats
