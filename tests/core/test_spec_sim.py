"""O9 with speculation: the scheduler, SpecController and two fake runners (target and draft on
mirrored pools) over random workloads, the exact distribution of simulated speculative output,
and targeted tests of catch-up, preemption, forks and teacher forcing under speculation."""

from __future__ import annotations

import random
from collections import Counter

import numpy as np
import pytest
from schedsim import VOCAB, Expect, run_sim, spec_expected
from scipy import stats

from slipstream.core import specmath
from slipstream.core.fake import DraftToyLM, FakeRunner, ToyLM
from slipstream.core.plan import (
    AcceptRequest,
    AcceptRow,
    SpecResult,
    StepPlan,
    StepResult,
    blocks_for,
)
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine
from slipstream.spec import SpecController

SEEDS = 200


def test_o9_spec_random_workloads(report):
    for k in (1, 4, 7):
        total: Counter = Counter()
        for seed in range(SEEDS):
            total += run_sim(seed, spec_k=k)
        assert total["finished"] + total["cancelled"] == total["requests"]
        # the workloads must exercise what O9 claims, or the pass is vacuous
        assert total["preemptions"] > 0 and total["preempted_behind"] > 0
        assert total["catch_up"] > 0  # fully accepted iterations leave the draft one behind
        assert 0 < total["drafts_accepted"] < total["drafts_proposed"]
        assert total["forks"] > 0 and total["copies"] > 0 and total["draft_copies"] > 0
        assert total["cancelled"] > 0 and total["cached_tokens"] > 0
        report(
            f"O9 spec K={k} {SEEDS} seeds: {total['requests']} requests "
            f"({total['finished']} finished, {total['cancelled']} cancelled), "
            f"{total['spec_rows']} speculative rows, {total['catch_up']} catch-ups, "
            f"drafts accepted {total['drafts_accepted']}/{total['drafts_proposed']}, "
            f"{total['preemptions']} preemptions ({total['preempted_behind']} with the draft "
            f"behind), {total['forks']} forks, {total['copies']} target and "
            f"{total['draft_copies']} draft block copies, {total['cached_tokens']} cached prompt "
            f"tokens, {total['kv_reads_checked']} KV reads checked, 0 integrity violations"
        )


def test_preemption_drops_rows_planned_in_the_same_iteration(report):
    """A prefilling earliest sequence preempts a later one whose verify rows were already
    planned in the same iteration. Rare in the default mix, so forks are frequent here."""
    total: Counter = Counter()
    for seed in range(SEEDS):
        total += run_sim(seed, spec_k=1, forks=0.7)
    assert total["preempted_planned"] > 0
    report(f"O9 spec K=1 fork rate 0.7 {SEEDS} seeds: {total['preempted_planned']} preemptions "
           f"dropped rows planned in the same iteration, {total['preemptions']} in all")


def _tight_config(k: int) -> SchedulerConfig:
    bs, max_len = 4, 32
    return SchedulerConfig(
        num_blocks=blocks_for(max_len + k, bs) + 1, block_size=bs, max_seqs=6, max_seq_len=max_len,
        prefill_tokens_per_step=8, prefill_tokens_idle=16, max_prefill_segments=4, spec_k=k,
    )


def _max_length_requests(temperature: float, n: int = 12) -> list[tuple[int, Request]]:
    r = random.Random(7)
    reqs = []
    for rid in range(n):
        plen = r.randint(1, 8) if rid else 31
        reqs.append((0, Request(rid, [r.randrange(VOCAB) for _ in range(plen)], 32 - plen,
                                temperature=temperature, seed=rid, ignore_eos=True)))
    return reqs


@pytest.mark.parametrize("temperature", [0.0, 1.0])
def test_full_acceptance_catch_up_and_preemption_while_behind(temperature):
    """With the draft equal to the target every draft is accepted, so after each iteration the
    draft is one position behind and the next first draft step has two rows. The pool holds one
    maximum-length request plus the watermark, so sequences are preempted in that state."""
    k = 4
    stats_ = run_sim(3, _tight_config(k), _max_length_requests(temperature), cancels=0.0,
                     forks=0.0, spec_k=k, noise=0.0)
    assert stats_["finished"] == 12
    assert stats_["drafts_accepted"] == stats_["drafts_proposed"] > 0
    assert stats_["catch_up"] > 0
    assert stats_["preempted_behind"] > 0


def test_liveness_with_speculation():
    for k in (1, 4, 7):
        cfg = _tight_config(k)
        assert cfg.num_blocks == blocks_for(cfg.max_seq_len + k, cfg.block_size) + cfg.watermark
        s = run_sim(11, cfg, _max_length_requests(1.0), cancels=0.0, forks=0.0, spec_k=k,
                    noise=1.0)
        assert s["finished"] == 12 and s["preemptions"] > 0


def test_greedy_speculation_equals_plain_greedy():
    """Greedy speculation is exact: whatever the draft, the output is the target's greedy run."""
    lm = ToyLM(VOCAB, 5)
    r = random.Random(5)
    for k in (1, 4, 7):
        for noise in (0.0, 1.0, 3.0):
            dlm = DraftToyLM(lm, noise, 5)
            for rid in range(20):
                prompt = [r.randrange(VOCAB) for _ in range(r.randint(1, 12))]
                req = Request(rid, prompt, 24, seed=rid, ignore_eos=True)
                assert spec_expected(lm, dlm, Expect(req), k) == lm.generate(prompt, 24)
            reqs = [(i, Request(i, [r.randrange(VOCAB) for _ in range(r.randint(1, 12))], 20,
                                seed=i, ignore_eos=True)) for i in range(8)]
            cfg = SchedulerConfig(num_blocks=64, block_size=4, max_seq_len=40, spec_k=k)
            # run_sim checks every output against spec_expected, which equals plain greedy
            assert run_sim(5, cfg, reqs, cancels=0.0, forks=0.0, spec_k=k, noise=noise)[
                "finished"] == 8


def _drive_spec(sched: Scheduler, spec: SpecController, max_steps: int = 100_000) -> None:
    for _ in range(max_steps):
        if not sched.has_work():
            return
        sp = sched.plan_spec()
        res = spec.execute(sp) if not sp.empty else SpecResult.empty()
        sched.commit_spec(sp, res)
    raise AssertionError("did not finish")


def _joint_samples(n: int, k: int, accept_fn=specmath.accept, vocab: int = 12):
    """Four output tokens of `n` speculative requests (seeds 0 .. n-1, temperature 1) through
    the scheduler, the controller and two fake runners, plus the controller (for its counters).
    The first token comes from the prefill; tokens 2 to 4 come from speculative iterations,
    including catch-up iterations after a full acceptance."""
    lm = ToyLM(vocab, 3)
    dlm = DraftToyLM(lm, 1.0, 3)
    prompt = (5, 9)
    bs, batch = 4, 256
    cfg = SchedulerConfig(num_blocks=batch * blocks_for(len(prompt) + 4 + k, bs) + 64,
                          block_size=bs, max_seqs=batch, max_seq_len=16, evict="none",
                          prefill_tokens_per_step=4 * batch, prefill_tokens_idle=4 * batch,
                          max_prefill_segments=batch, spec_k=k)
    sched = Scheduler(cfg)
    target = FakeRunner(cfg.num_blocks, bs, lm, space="target", accept_fn=accept_fn)
    draft = FakeRunner(cfg.num_blocks, bs, dlm, space="draft")
    spec = SpecController(target, draft)
    for i in range(n):
        sched.submit(Request(i, prompt, 4, temperature=1.0, seed=i, ignore_eos=True))
    _drive_spec(sched, spec)
    out = np.array([sched.seqs[i].generated for i in range(n)])
    return lm, prompt, out, spec


def _chi2(lm: ToyLM, prompt, out: np.ndarray):
    """Chi-square of output tokens 2 to 4 against their exact joint under the target alone:
    `sum over t1 of p(t1 | prompt) * joint(t2, t3, t4 | prompt, t1)`, by enumeration."""
    v = lm.vocab

    def target(c):
        return lm.probs(lm.prefix_hash(c), 1.0)

    first = target(prompt)
    joint = sum(first[t] * specmath.exact_joint(target, prompt + (t,), 3) for t in range(v))
    idx = out[:, 1] * v * v + out[:, 2] * v + out[:, 3]
    observed = np.bincount(idx, minlength=v**3)
    obs, exp = specmath.pooled(observed, joint.ravel() * len(out))
    res = stats.chisquare(obs, exp)
    return float(res.statistic), len(obs), float(res.pvalue)


def _resample_from_p(p, q, drafts, u_acc, u_res):
    # wrong rule: after a rejection the next token is drawn from p instead of the residual
    a = specmath.count_accepts(p, q, drafts, u_acc)
    return a, specmath.inverse_cdf(p[a], u_res)


def test_simulated_speculation_matches_exact_three_token_distribution(report):
    lm, prompt, out, spec = _joint_samples(100_000, k=1)
    assert out.shape == (100_000, 4)
    chi2, bins, p = _chi2(lm, prompt, out)
    rate = spec.accepted / spec.proposed
    assert 0.2 < rate < 0.95 and spec.catch_up > 0  # rejections and full accepts both occur
    report(f"spec sim K=1 vocab 12 T=1.0: 100,000 requests through scheduler + controller, "
           f"tokens 2-4: chi2 {chi2:.1f} on {bins} bins, p {p:.4f} against the exact target "
           f"joint (draft acceptance {rate:.3f}, {spec.catch_up} catch-up iterations)")
    assert p > 0.001


def test_wrong_acceptance_rule_fails_the_same_test(report):
    lm, prompt, out, _ = _joint_samples(20_000, k=1, accept_fn=_resample_from_p)
    chi2, bins, p = _chi2(lm, prompt, out)
    report(f"spec sim negative control (residual drawn from p), 20,000 requests: chi2 {chi2:.1f} "
           f"on {bins} bins, p {p:.1e}")
    assert p < 1e-6


def test_fake_accept_equals_specmath_on_random_cases():
    rnd = np.random.default_rng(0)
    runner = FakeRunner(4, 4, ToyLM(12, 0))
    for case in range(1000):
        k = int(rnd.integers(1, 8))
        p = rnd.dirichlet(np.ones(12) * 0.5, size=k + 1)
        q = rnd.dirichlet(np.ones(12) * 0.5, size=k)
        drafts = tuple(int(rnd.choice(12, p=q[i])) for i in range(k))
        u_acc = tuple(float(x) for x in rnd.random(k))
        u_res = tuple(float(x) for x in rnd.random(k + 1))
        greedy = case % 5 == 0
        verify = StepResult({}, {7: p})
        steps = [StepResult({}, {7: q[i : i + 1]}) for i in range(k)]
        got = runner.accept(verify, steps, AcceptRequest((AcceptRow(7, drafts, u_acc, u_res,
                                                                    greedy),))).accepted[7]
        if greedy:
            want = specmath.accept_greedy(p, drafts)
        else:
            a = specmath.count_accepts(p, q, drafts, u_acc)
            want = specmath.accept(p, q, drafts, u_acc, u_res[a])
        assert got == want


def _one_seq_scheduler(k: int, num_blocks: int = 32, bs: int = 4) -> Scheduler:
    return Scheduler(SchedulerConfig(num_blocks=num_blocks, block_size=bs, max_seq_len=64,
                                     spec_k=k, evict="lru"))


def test_plan_spec_rows_and_lengths_after_partial_and_full_acceptance():
    k, bs = 3, 4
    sched = _one_seq_scheduler(k)
    sched.submit(Request(0, [1, 2, 3, 4, 5], 20, ignore_eos=True))
    sp = sched.plan_spec()
    assert sp.spec == () and len(sp.target.segments) == 1 and len(sp.draft.segments) == 1
    assert sp.draft.segments[0].sample == "none" and sp.target.segments[0].sample == "last"
    sched.commit_spec(sp, SpecResult(StepResult({0: (9,)}), {}, {}, []))
    st = sched.seqs[0].state
    assert (st.len_t, st.len_d, sched.seqs[0].tokens[-1]) == (5, 5, 9)
    # partial acceptance: a = 1 of 3
    sp = sched.plan_spec()
    (row,) = sp.spec
    assert (row.pos, row.lead, len(row.table)) == (5, (9,), blocks_for(5 + k + 1, bs))
    sched.commit_spec(sp, SpecResult(StepResult({}), {0: (6, 7, 8)}, {0: (1, 11)}, []))
    assert (st.len_t, st.len_d, sched.seqs[0].generated) == (7, 7, [9, 6, 11])
    # full acceptance: the draft ends one position behind
    sp = sched.plan_spec()
    (row,) = sp.spec
    assert row.lead == (11,)
    sched.commit_spec(sp, SpecResult(StepResult({}), {0: (1, 2, 3)}, {0: (3, 4)}, []))
    assert (st.len_t, st.len_d) == (11, 10)
    # published blocks never reach past min(len_t, len_d)
    assert st.published == 10 // bs
    sp = sched.plan_spec()
    (row,) = sp.spec
    assert row.pos == 11 and row.lead == (3, 4)  # catch-up: d_3 at 10, then the new x at 11


def test_scheduler_refuses_the_wrong_api():
    with pytest.raises(ValueError):
        _one_seq_scheduler(2).plan()
    with pytest.raises(ValueError):
        Scheduler(SchedulerConfig(num_blocks=8, block_size=4)).plan_spec()
    with pytest.raises(ValueError):
        Scheduler(SchedulerConfig(num_blocks=8, block_size=4, spec_k=-1))


def test_fork_while_behind_copies_each_space_up_to_its_own_length():
    k, bs = 3, 4
    sched = _one_seq_scheduler(k, bs=bs)
    sched.submit(Request(0, [1, 2, 3, 4, 5], 20, ignore_eos=True))
    sp = sched.plan_spec()
    sched.commit_spec(sp, SpecResult(StepResult({0: (9,)}), {}, {}, []))
    sp = sched.plan_spec()
    sched.commit_spec(sp, SpecResult(StepResult({}), {0: (6, 7, 8)}, {0: (1, 11)}, []))
    sp = sched.plan_spec()
    sched.commit_spec(sp, SpecResult(StepResult({}), {0: (1, 2, 3)}, {0: (3, 4)}, []))
    st = sched.seqs[0].state
    assert (st.len_t, st.len_d) == (11, 10)  # position 10 holds target KV only
    child = sched.fork(0, 1, seed=5)
    # the child shares the block of position 10 even though it is not committed in the draft
    assert child.state.table == st.table[: blocks_for(11, bs)]
    sp = sched.plan_spec()
    assert len(sp.spec) == 2
    # the parent writes first and copies the shared block: 3 target slots, 2 draft slots
    (tcopy,), (dcopy,) = sp.target.copies, sp.draft.copies
    assert tcopy[2] == 11 - 2 * bs and dcopy[2] == 10 - 2 * bs and tcopy[:2] == dcopy[:2]


def test_teacher_forcing_commits_recorded_tokens_k_plus_one_at_a_time():
    k = 3
    lm = ToyLM(VOCAB, 1)
    forced = [3, 1, 4, 1, 5, 9, 2, 6, 5]
    cfg = SchedulerConfig(num_blocks=32, block_size=4, max_seq_len=64, spec_k=k)
    s = run_sim(1, cfg, [(0, Request(0, [7, 7, 7], 20, forced=forced))], cancels=0.0,
                forks=0.0, spec_k=k, noise=3.0)
    assert s["finished"] == 1
    sched = Scheduler(cfg)
    spec = SpecController(FakeRunner(32, 4, lm, space="target"),
                          FakeRunner(32, 4, DraftToyLM(lm, 3.0), space="draft"))
    sched.submit(Request(0, [7, 7, 7], 20, forced=forced))
    _drive_spec(sched, spec)
    assert sched.seqs[0].generated == forced and sched.seqs[0].finish_reason == "forced"
    # one prefill step, then 8 tokens in iterations of K + 1 = 4: 2 iterations
    assert sched.steps == 3 and spec.rows == 2


def test_engine_with_a_draft_runner_runs_speculation():
    k = 4
    lm = ToyLM(VOCAB, 2)
    dlm = DraftToyLM(lm, 0.5, 2)
    cfg = SchedulerConfig(num_blocks=64, block_size=4, max_seq_len=64, spec_k=k)
    sched = Scheduler(cfg)
    eng = Engine(sched, FakeRunner(64, 4, lm, space="target"), clock="sim",
                 draft=FakeRunner(64, 4, dlm, space="draft"))
    reqs = [Request(i, [i + 1, 2, 3], 16, temperature=float(i % 2), seed=i, ignore_eos=True)
            for i in range(6)]
    seqs = eng.generate(reqs)
    for req, seq in zip(reqs, seqs, strict=True):
        assert seq.generated == spec_expected(lm, dlm, Expect(req), k)
    assert eng.spec.rows > 0 and eng.now > 0
    with pytest.raises(ValueError):
        Engine(Scheduler(cfg), FakeRunner(64, 4, lm))
    with pytest.raises(ValueError):
        Engine(Scheduler(SchedulerConfig(num_blocks=8, block_size=4)), FakeRunner(8, 4, lm),
               draft=FakeRunner(8, 4, dlm))


def test_fake_runner_refuses_a_plan_for_the_other_space():
    runner = FakeRunner(4, 4, ToyLM(), space="draft")
    with pytest.raises(ValueError):
        runner.execute(StepPlan("target", ()))
