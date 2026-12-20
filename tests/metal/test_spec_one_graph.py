"""Fused speculative iterations (`MLXRunner.spec_iteration`): `"full"` builds all K draft
steps, the verify step and the acceptance rule as one lazy graph with one eval; `"tail"` runs
the first K - 1 draft steps one eval each and fuses the last draft step, verify and accept.

1. Both must give exactly the tokens of the step-by-step iteration (K draft evals, one verify
   eval, one accept eval): P1 pair in float32, greedy and sampled requests (with and without
   top-k) batched with staggered arrivals, so prefill chunks share iterations with
   speculating rows, at K = 1 and K = 4, and at K = 4 on a pool small enough to preempt. The
   speculation counters (iterations, accepted drafts, catch-ups) must match too, and the fused
   run must actually have taken the fused path.
2. Pool guard (O10 with speculation). Random-weight target and draft with the O10 geometry,
   8 speculating sequences, iterations on 64 MB and 1 GB pools interleaved, peak minus active
   memory taken per iteration. `"steps"` and `"tail"` write each pool once per eval and must
   pass O10's gates on the medians (iteration time ratio at most 1.5, peak minus active at
   most 64 MB). `"full"` writes the draft pool K times inside one eval; MLX keeps every buffer
   an earlier kernel of the same eval read until that command buffer completes, so the later
   writes cannot be in place, and the test asserts that the memory gate sees those copies (the
   reason `"full"` is never the default). Gated on medians because a whole-window peak also
   caught, in some runs of both `"steps"` and `"tail"`, a one-off transient of about one 1 GB
   pool; a one-off shows here as the max and the count above 64 MB, while a copy on every
   write shows in most iterations.
"""

import time

import mlx.core as mx
import numpy as np
import pytest
from engine_helpers import drive, spec_pair
from runner_helpers import tiny_model
from test_spec_greedy import prompts16

from slipstream.backend_mlx.loader import build_engine
from slipstream.backend_mlx.runner import MLXRunner
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine

GEN = 40
MB = 1 << 20
_steps: dict = {}


def _requests(prompts) -> list[Request]:
    out = []
    for i, p in enumerate(prompts):
        kw = {}
        if i % 3 == 1:
            kw = dict(temperature=0.8, seed=100 + i)
        elif i % 3 == 2:
            kw = dict(temperature=1.0, top_k=4, seed=200 + i)
        out.append(Request(i, p, GEN, ignore_eos=True, **kw))
    return out


def _run(target, draft, prompts, k, graph, blocks):
    engine = build_engine(target, blocks, draft=draft, spec_k=k, spec_graph=graph)
    drive(engine, _requests(prompts), stagger=2)
    toks = [list(engine.seq(i).generated) for i in range(len(prompts))]
    s = engine.spec
    stats = (s.iterations, s.rows, s.accepted, s.proposed, s.catch_up)
    return toks, stats, s.one_graph_iterations, engine.scheduler.preemptions


@pytest.mark.metal
@pytest.mark.weights
@pytest.mark.parametrize("graph", ["full", "tail"])
@pytest.mark.parametrize("k,blocks", [(1, 256), (4, 256), (4, 20)])
def test_fused_equals_step_by_step(graph, k, blocks, report):
    target, draft, oracle = spec_pair()
    prompts = prompts16(oracle)[:9]
    key = (k, blocks)
    if key not in _steps:
        _steps[key] = _run(target, draft, prompts, k, "steps", blocks)
    a_toks, a_stats, a_fused, a_pre = _steps[key]
    b_toks, b_stats, b_fused, b_pre = _run(target, draft, prompts, k, graph, blocks)
    report(
        f"fused speculation {graph} K={k}, pool {blocks} blocks, 9 requests (3 greedy, "
        f"3 T=0.8, 3 T=1 top-k 4) x {GEN} tokens: tokens equal {a_toks == b_toks}; "
        f"step-by-step (iterations, rows, accepted, proposed, catch-ups) {a_stats}, fused "
        f"{b_stats}; fused iterations {b_fused}; preemptions {a_pre} and {b_pre}"
    )
    assert a_fused == 0 and b_fused > 0
    assert all(len(t) == GEN for t in a_toks)
    assert a_toks == b_toks
    assert a_stats == b_stats and a_pre == b_pre
    assert 0 < a_stats[2] < a_stats[3]  # drafts both accepted and rejected
    if blocks < 100:
        assert a_pre > 0, "the small pool was meant to force preemption"


LAYERS, HQ, NKV, D, BS = 2, 16, 8, 128, 16
BATCH, PROMPT, WARMUP, STEPS, K = 8, 200, 6, 30, 4


class SpecDecoder:
    """8 greedy and sampled requests on a speculative engine of two random-weight models,
    prefilled, then one speculative iteration per step."""

    def __init__(self, target, draft, pool_bytes: int, seed: int, graph: str):
        per_slot = 2 * LAYERS * NKV * D * 2
        nb = pool_bytes // per_slot // BS
        cfg = SchedulerConfig(
            num_blocks=nb, block_size=BS, max_seqs=BATCH, max_seq_len=nb * BS,
            max_prefill_segments=BATCH, spec_k=K,
        )  # fmt: skip
        tr = MLXRunner(target, nb, BS, keep_dists=True)
        dr = MLXRunner(draft, nb, BS, space="draft", keep_dists=True)
        assert tr.pool.nbytes == pool_bytes
        self.engine = Engine(Scheduler(cfg), tr, draft=dr, spec_graph=graph)
        g = np.random.default_rng(seed)
        new = (WARMUP + STEPS + 4) * (K + 1)
        for b in range(BATCH):
            prompt = g.integers(0, target.cfg.vocab_size, PROMPT).tolist()
            kw = dict(temperature=0.8, seed=seed + b) if b % 2 else {}
            self.engine.submit(Request(b, prompt, new, ignore_eos=True, **kw))
        while not all(
            (s := self.engine.seq(b)) is not None and s.generated for b in range(BATCH)
        ):
            self.engine.step()

    def step(self) -> float:
        t0 = time.perf_counter()
        self.engine.step()
        return time.perf_counter() - t0


def _o10(graph: str, report) -> tuple[float, float]:
    """Median over iterations of each iteration's peak minus active memory (a pool written
    by copy shows in every iteration), and the median iteration time ratio."""
    target = tiny_model(0, n_layers=LAYERS, n_heads=HQ, n_kv_heads=NKV, head_dim=D)
    draft = tiny_model(1, n_layers=LAYERS, n_heads=HQ, n_kv_heads=NKV, head_dim=D)
    small = SpecDecoder(target, draft, 64 * MB, seed=1, graph=graph)
    big = SpecDecoder(target, draft, 1024 * MB, seed=2, graph=graph)
    for _ in range(WARMUP):
        small.step(), big.step()
    mx.clear_cache()
    t_small, t_big, slack = [], [], []
    for _ in range(STEPS):
        for dec, times in ((small, t_small), (big, t_big)):
            mx.reset_peak_memory()
            times.append(dec.step())
            slack.append((mx.get_peak_memory() - mx.get_active_memory()) / MB)
    med = float(np.median(slack))
    ratio = float(np.median(t_big) / np.median(t_small))
    fused = small.engine.spec.one_graph_iterations, big.engine.spec.one_graph_iterations
    report(
        f"O10 speculation graph={graph} K={K}, {STEPS} iterations B{BATCH} from T{PROMPT}, "
        f"{LAYERS} layers, target and draft pools of 64 MB and 1 GB each: median iteration "
        f"{np.median(t_small) * 1e3:.2f} ms and {np.median(t_big) * 1e3:.2f} ms, ratio "
        f"{ratio:.2f} (gate 1.5); peak minus active per iteration: median {med:.1f} MB "
        f"(gate 64), max {max(slack):.1f} MB, {sum(x > 64 for x in slack)} of {len(slack)} "
        f"iterations above 64 MB; fused iterations {fused}; timing provisional"
    )
    if graph != "steps":
        assert min(fused) >= WARMUP + STEPS
    del small, big
    mx.clear_cache()
    return med, ratio


@pytest.mark.metal
@pytest.mark.parametrize("graph", ["steps", "tail"])
def test_o10_speculation_stays_in_place(graph, report):
    slack, ratio = _o10(graph, report)
    assert slack <= 64.0, f"peak minus active memory {slack:.1f} MB: a pool was copied"
    assert ratio <= 1.5, f"iteration time grows with pool size: ratio {ratio:.2f}"


@pytest.mark.metal
def test_o10_full_graph_copies_the_draft_pool(report):
    slack, _ = _o10("full", report)
    assert slack > 64.0, "the full graph no longer copies the draft pool: revisit the default"
