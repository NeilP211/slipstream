"""KV pool basics and O10 on the bare pool: decode steps write the pool in place.

O10: 40 decode steps (scatter one new row per sequence into every layer, read through the
block-table kernel, one eval) on a 64 MB pool and on a 1 GB pool, interleaved. A pool that is
copied instead of updated in place costs time and memory in proportion to its size, so the
gates are: median step time ratio (1 GB over 64 MB) at most 1.5, and peak minus active memory
over the measured steps at most 64 MB. A third test breaks rule R3 on purpose and checks that
the same memory measurement sees the copy.

The same two gates and the same control are then applied with the runner in the loop: a
random-weight model with the bare test's KV geometry, every step a `StepPlan` of 8 decode
segments through `MLXRunner.execute` (packing, the full layer stack, the kernel, sampling, one
eval), half of the rows greedy and half sampled.
"""

import time

import mlx.core as mx
import numpy as np
import pytest
from runner_helpers import tiny_model

from slipstream.backend_mlx.attention import paged_attention
from slipstream.backend_mlx.kvpool import KVPool, slots_of
from slipstream.backend_mlx.runner import MLXRunner
from slipstream.core import rng
from slipstream.core.plan import Segment, StepPlan

pytestmark = pytest.mark.metal

MB = 1 << 20
LAYERS, HQ, NKV, D, BS = 2, 16, 8, 128, 16
BATCH, START_LEN, WARMUP, STEPS = 8, 200, 8, 40


def test_slots_of():
    assert slots_of([5, 2], 0, 6, 4) == [20, 21, 22, 23, 8, 9]
    assert slots_of([5, 2], 3, 5, 4) == [23, 8]
    assert slots_of([5, 2], 8, 8, 4) == []
    with pytest.raises(ValueError):
        slots_of([5, 2], 0, 9, 4)


def test_write_then_read_round_trips_and_casts():
    pool = KVPool(2, 3, 8, num_blocks=6, block_size=4, dtype=mx.float16)
    assert pool.num_slots == 24 and pool.nbytes == 2 * 2 * 3 * 24 * 8 * 2
    assert pool.k(1).shape == (3, 24, 8) and pool.k(1).dtype == mx.float16
    slots = mx.array([20, 3, 9], dtype=mx.int32)
    k = mx.random.normal((3, 3, 8)).astype(mx.bfloat16)
    v = mx.random.normal((3, 3, 8)).astype(mx.bfloat16)
    pool.write(1, slots, k, v)
    mx.eval(*pool.arrays())
    rk, rv = pool.read(1, slots)
    assert rk.dtype == mx.float16 and rk.shape == (3, 3, 8)
    assert mx.array_equal(rk.astype(mx.bfloat16), k) and mx.array_equal(rv.astype(mx.bfloat16), v)
    # nothing else was touched: layer 0 and the other slots of layer 1 are still zero
    assert float(mx.abs(pool.k(0)).sum()) == 0.0
    rest = mx.array([s for s in range(24) if s not in (20, 3, 9)], dtype=mx.int32)
    assert float(mx.abs(pool.read(1, rest)[1].astype(mx.float32)).sum()) == 0.0


def test_copy_blocks_copies_a_prefix_of_a_block_in_every_layer():
    pool = KVPool(2, 2, 4, num_blocks=5, block_size=4, dtype=mx.float32)
    every = mx.arange(20, dtype=mx.int32)
    for layer in range(2):
        pool.write(layer, every, mx.random.normal((20, 2, 4)), mx.random.normal((20, 2, 4)))
    mx.eval(*pool.arrays())
    before = [np.array(a) for a in pool.arrays()]
    pool.copy_blocks([(1, 3, 4), (4, 0, 2)])
    for a, old in zip(pool.arrays(), before, strict=True):
        new = np.array(a)
        expect = old.copy()
        expect[:, 12:16] = old[:, 4:8]
        expect[:, 0:2] = old[:, 16:18]
        assert (new == expect).all()
    pool.copy_blocks([])
    for bad in ([(1, 5, 4)], [(1, 3, 5)], [(1, 3, 4), (2, 3, 4)]):
        with pytest.raises(ValueError):
            pool.copy_blocks(bad)


class Decoder:
    """B sequences decoding on one pool: every step appends one row per sequence."""

    def __init__(self, pool_bytes: int, seed: int):
        per_slot = 2 * LAYERS * NKV * D * 2
        self.pool = KVPool(LAYERS, NKV, D, pool_bytes // per_slot // BS, BS, mx.float16)
        assert self.pool.nbytes == pool_bytes
        rng = np.random.default_rng(seed)
        per_seq = -(-(START_LEN + WARMUP + STEPS) // BS)
        # blocks drawn from the whole pool, so reads and writes are spread over all of it
        ids = rng.choice(self.pool.num_blocks, BATCH * per_seq, replace=False)
        self.table_py = ids.reshape(BATCH, per_seq).tolist()
        self.table = mx.array(self.table_py, dtype=mx.int32)
        self.len = START_LEN
        mx.random.seed(seed)
        for layer in range(LAYERS):
            for row in self.table_py:
                slots = mx.array(slots_of(row, 0, START_LEN, BS), dtype=mx.int32)
                k = mx.random.normal((START_LEN, NKV, D)).astype(mx.float16)
                self.pool.write(layer, slots, k, 0.5 * k)
            mx.eval(*self.pool.arrays())
        self.q = mx.random.normal((BATCH, 1, HQ, D)).astype(mx.float16)
        self.new = mx.random.normal((BATCH, NKV, D)).astype(mx.float16)
        mx.eval(self.q, self.new)

    def build(self) -> mx.array:
        slots = mx.array([r[self.len // BS] * BS + self.len % BS for r in self.table_py], mx.int32)
        self.len += 1
        lens = mx.full((BATCH,), self.len, dtype=mx.int32)
        q = self.q
        for layer in range(LAYERS):
            self.pool.write(layer, slots, self.new, self.new)
            q = self.q + paged_attention(
                q, self.pool.k(layer), self.pool.v(layer), self.table, lens,
                block_size=BS, scale=D**-0.5,
            )  # fmt: skip
        return q

    def step(self) -> float:
        t0 = time.perf_counter()
        out = self.build()
        mx.eval(out, *self.pool.arrays())
        return time.perf_counter() - t0


def test_o10_bare_pool_stays_in_place(report):
    small, big = Decoder(64 * MB, seed=1), Decoder(1024 * MB, seed=2)
    for _ in range(WARMUP):
        small.step(), big.step()
    mx.clear_cache()
    mx.reset_peak_memory()
    t_small, t_big = [], []
    for _ in range(STEPS):
        t_small.append(small.step())
        t_big.append(big.step())
    slack = (mx.get_peak_memory() - mx.get_active_memory()) / MB
    ratio = float(np.median(t_big) / np.median(t_small))
    report(
        f"O10 bare pool, {STEPS} decode steps B{BATCH} from T{START_LEN + WARMUP}, {LAYERS} "
        f"layers: median step {np.median(t_small) * 1e3:.2f} ms at 64 MB, "
        f"{np.median(t_big) * 1e3:.2f} ms at 1 GB, ratio {ratio:.2f} (gate 1.5); peak minus "
        f"active {slack:.1f} MB (gate 64); timing provisional"
    )
    assert np.isfinite(np.array(small.build().astype(mx.float32))).all()
    del small, big
    mx.clear_cache()
    assert slack <= 64.0, f"peak minus active memory {slack:.1f} MB: a pool was copied"
    assert ratio <= 1.5, f"step time grows with pool size: ratio {ratio:.2f}"


def test_o10_memory_gate_sees_a_broken_rule(report):
    # Rule R3 broken on purpose: a lazy reader of the old pool is alive when the step is
    # evaluated, so MLX has to keep the old contents and write into a copy.
    dec = Decoder(1024 * MB, seed=3)
    for _ in range(3):
        dec.step()
    mx.clear_cache()
    mx.reset_peak_memory()
    for _ in range(3):
        stale = dec.pool.k(0) + 0
        dec.step()
        del stale
    slack = (mx.get_peak_memory() - mx.get_active_memory()) / MB
    array_mb = dec.pool.nbytes / (2 * LAYERS) / MB
    report(
        f"O10 control: with a stale reader of one {array_mb:.0f} MB pool array, peak minus "
        f"active is {slack:.1f} MB"
    )
    del dec
    mx.clear_cache()
    assert slack > 64.0, "the memory gate did not notice a forced pool copy"


class RunnerDecoder:
    """The same workload through the runner: B sequences prefilled to START_LEN in one plan,
    then one decode segment per sequence per step, each feeding back its own sampled token."""

    def __init__(self, model, pool_bytes: int, seed: int):
        per_slot = 2 * LAYERS * NKV * D * 2
        self.runner = MLXRunner(model, pool_bytes // per_slot // BS, BS)
        assert self.runner.pool.nbytes == pool_bytes and self.runner.attn_mode == "kernel"
        g = np.random.default_rng(seed)
        per_seq = -(-(START_LEN + WARMUP + STEPS + 4) // BS)
        ids = g.choice(self.runner.pool.num_blocks, BATCH * per_seq, replace=False)
        self.tables = [tuple(row) for row in ids.reshape(BATCH, per_seq).tolist()]
        self.seed = seed
        self.len = START_LEN
        prompts = g.integers(0, model.cfg.vocab_size, (BATCH, START_LEN)).tolist()
        res = self.runner.execute(StepPlan("target", tuple(
            Segment(b, "prefill", 0, tuple(prompts[b]), self.tables[b], "last")
            for b in range(BATCH)
        )))  # fmt: skip
        self.last = [res.tokens[b][0] for b in range(BATCH)]

    def plan(self) -> StepPlan:
        segs = []
        for b in range(BATCH):
            kw = {}
            if b % 2:  # odd sequences sample, even ones are greedy
                u = rng.uniform(self.seed + b, self.len + 1, rng.STREAM_TOKEN)
                kw = dict(temperature=0.8, u=(u,))
            segs.append(
                Segment(b, "decode", self.len, (self.last[b],), self.tables[b], "last", **kw)
            )
        return StepPlan("target", tuple(segs))

    def step(self) -> float:
        plan = self.plan()
        t0 = time.perf_counter()
        res = self.runner.execute(plan)
        dt = time.perf_counter() - t0
        self.last = [res.tokens[b][0] for b in range(BATCH)]
        self.len += 1
        return dt


def _runner_model():
    return tiny_model(0, n_layers=LAYERS, n_heads=HQ, n_kv_heads=NKV, head_dim=D, dtype=mx.float16)


def test_o10_runner_in_the_loop_stays_in_place(report):
    model = _runner_model()
    small, big = RunnerDecoder(model, 64 * MB, seed=1), RunnerDecoder(model, 1024 * MB, seed=2)
    for _ in range(WARMUP):
        small.step(), big.step()
    mx.clear_cache()
    mx.reset_peak_memory()
    t_small, t_big = [], []
    for _ in range(STEPS):
        t_small.append(small.step())
        t_big.append(big.step())
    slack = (mx.get_peak_memory() - mx.get_active_memory()) / MB
    ratio = float(np.median(t_big) / np.median(t_small))
    report(
        f"O10 runner in the loop, {STEPS} decode steps B{BATCH} from T{START_LEN + WARMUP}, "
        f"{LAYERS} layers: median step {np.median(t_small) * 1e3:.2f} ms at 64 MB, "
        f"{np.median(t_big) * 1e3:.2f} ms at 1 GB, ratio {ratio:.2f} (gate 1.5); peak minus "
        f"active {slack:.1f} MB (gate 64); timing provisional"
    )
    assert small.len == big.len == START_LEN + WARMUP + STEPS
    assert all(0 <= t < model.cfg.vocab_size for t in small.last + big.last)
    del small, big
    mx.clear_cache()
    assert slack <= 64.0, f"peak minus active memory {slack:.1f} MB: a pool was copied"
    assert ratio <= 1.5, f"step time grows with pool size: ratio {ratio:.2f}"


def test_o10_runner_memory_gate_sees_a_broken_rule(report):
    dec = RunnerDecoder(_runner_model(), 1024 * MB, seed=3)
    for _ in range(3):
        dec.step()
    mx.clear_cache()
    mx.reset_peak_memory()
    for _ in range(3):
        stale = dec.runner.pool.k(0) + 0  # rule R3 broken on purpose
        dec.step()
        del stale
    slack = (mx.get_peak_memory() - mx.get_active_memory()) / MB
    report(
        f"O10 runner control: with a stale reader of one pool array, peak minus active is "
        f"{slack:.1f} MB"
    )
    del dec
    mx.clear_cache()
    assert slack > 64.0, "the memory gate did not notice a forced pool copy"
