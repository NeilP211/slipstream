"""The demo page: the recorder on the toy model, and the page's numbers against the results."""

import json
import sys
from pathlib import Path

import pytest

from slipstream.core.fake import FakeRunner, ToyLM
from slipstream.core.scheduler import Request, Scheduler, SchedulerConfig
from slipstream.engine import Engine

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "demo"))
import record as rec  # noqa: E402

BS, POOL = 4, 24
STEM = [3, 1, 4, 1, 5, 9, 2, 6, 5]


def replay(recording: dict) -> list[list]:
    """The state of every block after every step, rebuilt from the changes alone."""
    state = [rec.FREE] * recording["pool_blocks"]
    out = []
    for step in recording["steps"]:
        for b, s in step.get("blocks", {}).items():
            state[int(b)] = s
        out.append(list(state))
    return out


@pytest.fixture
def run():
    """A toy run with a shared stem, a request that waits for another, and evictions."""
    sched = Scheduler(SchedulerConfig(num_blocks=POOL, block_size=BS, prefill_tokens_per_step=8,
                                      prefill_tokens_idle=8))  # fmt: skip
    engine = Engine(sched, FakeRunner(POOL, BS, ToyLM()), clock="sim")
    truth = []
    commit = sched.commit

    def spy(*a, **k):
        events = commit(*a, **k)
        sched.alloc.check(sched.live_tables())
        truth.append(rec.block_states(sched))
        return events

    sched.commit = spy
    arrivals = [
        rec.Arrival(0, 0, lambda: Request(0, STEM + [7], 20, ignore_eos=True)),
        rec.Arrival(1, 5, lambda: Request(1, STEM + [8], 24, ignore_eos=True)),
        rec.Arrival(2, 2, lambda: Request(2, STEM + [7] + list(engine.seq(0).generated), 30,
                                          ignore_eos=True), after=0),
        rec.Arrival(3, 0, lambda: Request(3, [11] * 21, 30, ignore_eos=True), after=1),
    ]  # fmt: skip
    return engine, rec.record(engine, arrivals, lambda r, t: f"{t} "), truth


def test_changes_rebuild_every_step(run):
    _, recording, truth = run
    assert replay(json.loads(json.dumps(recording))) == truth


def test_recording_covers_sharing_reuse_and_eviction(run):
    _, recording, truth = run
    assert any(isinstance(s, list) and len(s) > 1 for state in truth for s in state)
    assert any(s == rec.KEPT for state in truth for s in state)
    assert sum(s.get("evicted", 0) for s in recording["steps"]) > 0
    cached = {r["req_id"]: r["cached_tokens"] for r in recording["requests"]}
    assert cached[0] == 0 and cached[1] == 8 and cached[2] > 8


def test_recorded_tokens_and_life_cycle(run):
    engine, recording, _ = run
    for r in recording["requests"]:
        i = r["req_id"]
        text = "".join(t for s in recording["steps"] for q, t in s.get("tokens", []) if q == i)
        assert text.split() == [str(t) for t in engine.seq(i).generated]
        at = {k: [n for n, s in enumerate(recording["steps"])
                  if i in [x[0] if isinstance(x, list) else x for x in s.get(k, [])]]
              for k in ("arrived", "admitted", "tokens", "finished")}  # fmt: skip
        assert len(at["arrived"]) == len(at["admitted"]) == len(at["finished"]) == 1
        assert at["arrived"] <= at["admitted"] <= at["tokens"][:1]
        assert at["tokens"][-1] == at["finished"][0]


def test_written_blocks_belong_to_a_request_that_ran(run):
    _, recording, truth = run
    for n, s in enumerate(recording["steps"]):
        done = set(s.get("finished", []))
        for b in s.get("written", []):
            assert isinstance(truth[n][b], list) or done
