"""O4: prefix-cached equals uncached, through the engine.

Nine requests share a 100-token wikitext prefix: requests 0 to 7 add suffixes of 5 to 60
tokens, and request 8 is a second turn of request 0 (its prompt, its 16 output tokens, then 20
new tokens), so it can reuse blocks that request 0 filled with decode rows. All are teacher
forced with the contiguous reference's greedy continuation (16 tokens).

- cache on (`lru`) against cache off (`none`), same arrival schedule: request 0 first, the
  others one per step once request 0 has its first token, request 8 when request 0 is done.
  Requests 1 to 7 must hit the 6 full blocks of the shared prefix (96 tokens) and request 8
  the 8 blocks request 0 committed (128 tokens, 8 of them decode output); with `none` every
  hit is 0.
- eviction pressure, one request at a time: `lru` with at most 3 cached blocks, and `fifo` on a
  pool of 16 blocks where allocation has to evict cached blocks. Evictions must happen, and
  hits are partial.
- fork: request 0 forks after 3 output tokens, inside a partly filled shared block; the child
  is then forced along a different continuation, so parent and child write different K and V
  into what was one block. Exactly one block copy must happen, and both must match their own
  contiguous reference.

Every output position is compared with the O2 gate (float32: max abs logit diff <= 1e-3;
argmax equal where the reference top-2 margin is >= 2e-3), against the uncached run and
against the contiguous reference.
"""

import pytest
from engine_helpers import (
    Gate,
    forced_reference,
    forced_request,
    fp32_loaded,
    greedy_reference,
    sampled_positions,
    tapped_engine,
)

pytestmark = [pytest.mark.metal, pytest.mark.weights]

GEN = 16
PREFIX = (7, 0, 100)
# (oracle prompt, offset, length) of the suffixes of requests 0 to 7
SUFFIXES = [(6, 200, 20), (0, 0, 5), (1, 10, 30), (2, 20, 17), (3, 30, 60), (4, 40, 44),
            (5, 50, 12), (6, 60, 25)]  # fmt: skip
TURN2 = (5, 100, 20)  # new tokens of request 8
ALT = (3, 100, 40)  # continuation the fork child is forced along
FORK_AFTER = 3
FORK_ID = 100

_cases: dict[str, tuple] = {}


def cut(oracle, c):
    i, off, n = c
    return list(oracle[i][off : off + n])


def case(name: str):
    """Prompts, forced outputs and contiguous reference logits, computed once per model."""
    if name not in _cases:
        _cases.clear()
        lm, oracle = fp32_loaded(name)
        prefix = cut(oracle, PREFIX)
        prompts = [prefix + cut(oracle, s) for s in SUFFIXES]
        forced = [greedy_reference(lm.model, p, GEN)[0] for p in prompts]
        prompts.append(prompts[0] + forced[0] + cut(oracle, TURN2))
        forced.append(greedy_reference(lm.model, prompts[8], GEN)[0])
        refs = [forced_reference(lm.model, p, f) for p, f in zip(prompts, forced, strict=True)]
        _cases[name] = (lm, oracle, prompts, forced, refs)
    return _cases[name]


def run_concurrent(engine, reqs):
    engine.submit(reqs[0])
    engine.step()
    while engine.seq(0).t_first is None:
        engine.step()
    k, sent_turn2 = 1, False
    while k < 8 or not sent_turn2 or engine.has_work():
        if k < 8:
            engine.submit(reqs[k])
            k += 1
        if not sent_turn2 and engine.seq(0).finish_reason is not None:
            engine.submit(reqs[8])
            sent_turn2 = True
        engine.step()


def run_sequential(engine, reqs):
    for r in reqs:
        engine.submit(r)
        engine.run_until_idle()


def outputs(engine, prompts):
    tap = engine.runner
    return [tap.logits_of(i, sampled_positions(len(p), GEN)) for i, p in enumerate(prompts)]


@pytest.mark.parametrize("name", ["smol135", "smol360"])
def test_o4_cached_equals_uncached(name, report):
    lm, _, prompts, forced, refs = case(name)

    def reqs():
        return [forced_request(i, p, forced[i]) for i, p in enumerate(prompts)]

    runs = {}
    for evict in ("none", "lru"):
        eng = tapped_engine(lm, 64, block_size=16, evict=evict)
        run_concurrent(eng, reqs())
        runs[evict] = eng
    for label, kw, blocks in (
        ("lru cap 3", dict(evict="lru", cache_blocks=3), 64),
        ("fifo pool 16", dict(evict="fifo"), 16),
    ):
        eng = tapped_engine(lm, blocks, block_size=16, **kw)
        run_sequential(eng, reqs())
        runs[label] = eng

    uncached = outputs(runs["none"], prompts)
    lines, gates = [], []
    for label, eng in runs.items():
        cached = [eng.seq(i).cached_tokens for i in range(len(prompts))]
        for i in range(len(prompts)):
            s = eng.seq(i)
            assert s.finish_reason == "forced" and s.generated == forced[i], (label, i)
            assert s.computed_tokens == len(prompts[i]) - s.cached_tokens
        ours = outputs(eng, prompts)
        g_ref = Gate(f"{label} vs ref")
        for i in range(len(prompts)):
            g_ref.add(ours[i], refs[i], f"req {i}")
        gates.append(g_ref)
        if label != "none":
            g_un = Gate(f"{label} vs none")
            for i in range(len(prompts)):
                g_un.add(ours[i], uncached[i], f"req {i}")
            gates.append(g_un)
        ev = eng.scheduler.index.evictions
        lines.append(f"O4 {name} {label}: cached tokens {cached}, evictions {ev}")
        if label == "none":
            assert cached == [0] * 9
        elif label == "lru":
            assert cached == [0] + [96] * 7 + [128]
        else:
            assert ev > 0 and sum(cached) > 0
            assert any(0 < c < full for c, full in zip(cached, [0] + [96] * 7 + [128], strict=True))
    for line in lines:
        report(line)
    for g in gates:
        report(f"O4 {name} {g.line()}")
    for g in gates:
        g.check()


@pytest.mark.parametrize("name", ["smol135", "smol360"])
def test_o4_fork_writes_through_copy_on_write(name, report):
    lm, oracle, prompts, forced, refs = case(name)
    p0 = prompts[0]
    alt = cut(oracle, ALT)
    child_forced = forced[0][:FORK_AFTER] + [t for t in alt if t != forced[0][FORK_AFTER]][
        : GEN - FORK_AFTER
    ]
    assert child_forced[FORK_AFTER] != forced[0][FORK_AFTER]
    child_ref = forced_reference(lm.model, p0, child_forced)[FORK_AFTER:]

    eng = tapped_engine(lm, 64, block_size=16, evict="lru")
    eng.submit(forced_request(0, p0, forced[0]))
    eng.step()
    while len(eng.seq(0).generated) < FORK_AFTER:
        eng.step()
    parent = eng.seq(0)
    assert parent.state.len_t % 16 != 0, "fork point must sit inside a partly filled block"
    shared = parent.state.table[parent.state.len_t // 16]
    child = eng.scheduler.fork(0, FORK_ID)
    assert eng.scheduler.alloc.blocks[shared].ref == 2
    # test-only: the child is forced along another continuation from here on
    child.req.forced = tuple(child_forced)
    eng.run_until_idle()

    tap = eng.runner
    assert tap.copies == 1, f"{tap.copies} block copies"
    assert parent.generated == forced[0] and child.generated == child_forced
    assert child.cached_tokens == 0 and child.computed_tokens == 0 and child.inherited_tokens > 0
    g_parent, g_child = Gate("fork parent vs ref"), Gate("fork child vs ref")
    g_parent.add(tap.logits_of(0, sampled_positions(len(p0), GEN)), refs[0], "parent")
    first = len(p0) - 1 + FORK_AFTER
    g_child.add(tap.logits_of(FORK_ID, range(first, first + GEN - FORK_AFTER)), child_ref, "child")
    report(
        f"O4 {name} fork after {FORK_AFTER} tokens at position {first}: block copies "
        f"{tap.copies}, child inherited {child.inherited_tokens} positions"
    )
    for g in (g_parent, g_child):
        report(f"O4 {name} {g.line()}")
    for g in (g_parent, g_child):
        g.check()
