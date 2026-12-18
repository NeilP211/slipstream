"""Seeded bugs for checking that the property tests can fail.

Each mutant is a small monkeypatch of one method. `test_mutants.py` runs the property tests
with each mutant applied and fails if any mutant survives. Run them alone with
`uv run pytest -q tests/core -m mutants`.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Iterator

from slipstream import replay
from slipstream.core import plan as planmod
from slipstream.core.blocks import BlockAllocator
from slipstream.core.prefix import PrefixIndex
from slipstream.core.scheduler import Scheduler


@contextlib.contextmanager
def _patched(owner, name: str, fn: Callable) -> Iterator[None]:
    original = owner.__dict__[name]
    setattr(owner, name, fn)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _release_without_decref(self: BlockAllocator, seq) -> None:
    # bug: a finishing sequence drops its table but never decrefs its head block
    for b in reversed(seq.table[1:]):
        self.decref(b)
    seq.table.clear()


def _incref_keeps_cached_block_in_queue(self: BlockAllocator, b: int) -> None:
    # bug: reviving a cached block leaves it evictable, so eviction can take a live block
    self.blocks[b].ref += 1


def _publish_partial_block(self: BlockAllocator, seq, tokens, upto: int) -> int:
    # bug: the last block is published as soon as it holds any committed token
    bs = self.block_size
    done = 0
    while seq.published * bs < upto:
        i = seq.published
        chunk = list(tokens[i * bs : min((i + 1) * bs, upto)])
        chunk += [0] * (bs - len(chunk))
        h = self.index.chain(seq.chain, chunk)
        b = seq.table[i]
        if self.blocks[b].hash is None:
            self.publish(b, h)
        seq.chain = h
        seq.published += 1
        done += 1
    return done


def _evict_leaves_hash_entry(self: PrefixIndex) -> int | None:
    # bug: the evicted block forgets its hash but the hash still maps to it
    import heapq

    while self._heap:
        key, b = heapq.heappop(self._heap)
        if self._queue.get(b) != key:
            continue
        del self._queue[b]
        self._hash.pop(b)
        del self._pub_seq[b]
        self.evictions += 1
        return b
    return None


ALLOCATOR_MUTANTS: dict[str, Callable[[], contextlib.AbstractContextManager]] = {
    "missing_decref_on_finish": lambda: _patched(
        BlockAllocator, "release", _release_without_decref
    ),
    "evicts_live_block": lambda: _patched(
        BlockAllocator, "incref", _incref_keeps_cached_block_in_queue
    ),
    "publishes_partial_block": lambda: _patched(
        BlockAllocator, "publish_committed", _publish_partial_block
    ),
    "hash_entry_left_after_eviction": lambda: _patched(
        PrefixIndex, "evict_one", _evict_leaves_hash_entry
    ),
}


# scheduler mutants (O9)
_add_segment = Scheduler.__dict__["_add_segment"]
_preempt = Scheduler.__dict__["_preempt"]


def _publish_before_commit(self: Scheduler, seq, kind, start, end) -> None:
    # bug: blocks are published when the rows are planned, before the runner has written them
    _add_segment(self, seq, kind, start, end)
    self.alloc.publish_committed(seq.state, seq.tokens, end)


def _slot_off_by_one_at_boundary(table, t: int, block_size: int) -> int:
    # bug: the first position of a block is resolved through the previous table entry
    return table[(t - 1) // block_size if t else 0] * block_size + t % block_size


def _preempt_keeps_a_block(self: Scheduler, seq) -> None:
    # bug: the victim's last block is dropped from its table without a decref
    if seq.state.table:
        seq.state.table.pop()
    _preempt(self, seq)


SCHEDULER_MUTANTS: dict[str, Callable[[], contextlib.AbstractContextManager]] = {
    "publish_before_commit": lambda: _patched(Scheduler, "_add_segment", _publish_before_commit),
    "wrong_slot_at_block_boundary": lambda: _patched(
        planmod, "slot_of", _slot_off_by_one_at_boundary
    ),
    "preempted_victim_keeps_a_block": lambda: _patched(
        Scheduler, "_preempt", _preempt_keeps_a_block
    ),
}


# speculation mutant (O9 with speculation)


def _publish_tentative_rows(self: Scheduler, seq, written: int) -> int:
    # bug: blocks are published through every row the step wrote, accepted or not
    return written


SPEC_MUTANTS: dict[str, Callable[[], contextlib.AbstractContextManager]] = {
    "publishes_tentative_rows": lambda: _patched(
        Scheduler, "_publish_bound", _publish_tentative_rows
    ),
}


def substitute_prefix(prompt, other):
    """Return another prompt's valid, populated blocks for this lookup."""
    lookup = PrefixIndex.lookup

    def wrong_hit(index, root, tokens, max_blocks):
        if tuple(tokens) == prompt:
            tokens = other
        return lookup(index, root, tokens, max_blocks)

    return _patched(PrefixIndex, "lookup", wrong_hit)


def drop_replay_salt():
    def without_salt(cfg, **kwargs):
        kwargs.pop("salt", None)
        return Scheduler(cfg, **kwargs)

    return _patched(replay, "Scheduler", without_salt)
