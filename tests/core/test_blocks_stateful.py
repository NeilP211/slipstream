"""O8: stateful property test of the block allocator and prefix index.

A hypothesis state machine admits, appends to, forks, finishes and preempts sequences on tiny
pools, looks prefixes up and forces evictions. After every step it checks invariants I1 to I6,
reads every visible position back through the block tables, and compares every lookup with a
naive reference: a dict from full token tuples to blocks, with no hashing and no ref counts.
At the end every sequence is released and every block must be free or cached with ref 0.
"""

from __future__ import annotations

import hypothesis.strategies as st
from hypothesis.stateful import (
    RuleBasedStateMachine,
    initialize,
    invariant,
    precondition,
    rule,
)
from kvsim import Driver

from slipstream.core.blocks import BlockAllocator
from slipstream.core.prefix import PrefixIndex

# A few shared stems so prompts collide on full blocks often.
STEMS = [(), (0, 0, 0, 0, 0, 0), (0, 1, 0, 1, 0, 1, 0, 1), (2, 1, 0, 2, 1, 0), (1,) * 9]
tok = st.integers(0, 2)
prompts = st.builds(
    lambda stem, n, tail: (list(stem) + tail)[: max(1, n)] or [0],
    st.sampled_from(STEMS),
    st.integers(1, 12),
    st.lists(tok, min_size=0, max_size=10),
)


class AllocatorMachine(RuleBasedStateMachine):
    @initialize(
        num_blocks=st.integers(2, 12),
        bs=st.sampled_from([1, 2, 3, 4]),
        policy=st.sampled_from(["lru", "fifo", "none"]),
        cap=st.one_of(st.none(), st.integers(0, 4)),
    )
    def setup(self, num_blocks, bs, policy, cap):
        self.bs = bs
        self.policy = policy
        self.alloc = BlockAllocator(num_blocks, PrefixIndex(bs, policy, b"fp", "float32"), cap)
        self.drv = Driver(self.alloc)
        self.waiting: list[list[int]] = []  # token lists of preempted sequences
        # naive reference: full token prefix -> (block, hash object seen when it was published)
        self.ref: dict[tuple[int, ...], tuple[int, bytes]] = {}
        self.ref_pub: dict[int, int] = {}  # seq id -> leading blocks the reference has handled

    # reference bookkeeping
    def _ref_valid(self) -> dict[tuple[int, ...], int]:
        """Entries whose block still carries the hash it was published with (else evicted)."""
        for k, (b, h) in list(self.ref.items()):
            if self.alloc.blocks[b].hash is not h:
                del self.ref[k]
        return {k: b for k, (b, _) in self.ref.items()}

    def _ref_lookup(self, tokens) -> list[int]:
        valid = self._ref_valid()
        out = []
        for k in range(1, (len(tokens) - 1) // self.bs + 1):
            b = valid.get(tuple(tokens[: k * self.bs]))
            if b is None:
                break
            out.append(b)
        return out

    def _ref_after_commit(self, seq) -> None:
        """Predict, independently of the index, which blocks of `seq` were just published."""
        st_ = seq.state
        valid = self._ref_valid()
        done = self.ref_pub[st_.seq_id]
        while (done + 1) * self.bs <= st_.len_t:
            key = tuple(seq.tokens[: (done + 1) * self.bs])
            b = st_.table[done]
            expect = self.policy != "none" and key not in valid
            got = self.alloc.blocks[b].hash is not None
            assert got == expect, f"block {b} for prefix {key}: published {got}, expected {expect}"
            if expect:
                self.ref[key] = (b, self.alloc.blocks[b].hash)
                valid[key] = b
            done += 1
        self.ref_pub[st_.seq_id] = done

    def _admit(self, tokens) -> None:
        want = self._ref_lookup(tokens)
        got = self.alloc.index.lookup(self.drv.root, tokens, (len(tokens) - 1) // self.bs)
        assert got == want, f"lookup {tokens}: index {got}, reference {want}"
        s = self.drv.admit(tokens)
        if s is None:
            return
        assert s.state.table[: len(want)] == want
        assert s.state.len_t == len(tokens)
        self.ref_pub[s.state.seq_id] = len(want)
        self._ref_after_commit(s)

    # rules
    @rule(tokens=prompts)
    def admit(self, tokens):
        self._admit(tokens)

    @precondition(lambda self: self.drv.seqs)
    @rule(data=st.data(), new=st.lists(tok, min_size=1, max_size=5))
    def append(self, data, new):
        sid = data.draw(st.sampled_from(sorted(self.drv.seqs)))
        if self.drv.append(sid, new):
            self._ref_after_commit(self.drv.seqs[sid])

    @precondition(lambda self: self.drv.seqs)
    @rule(data=st.data())
    def fork(self, data):
        sid = data.draw(st.sampled_from(sorted(self.drv.seqs)))
        child = self.drv.fork(sid)
        self.ref_pub[child.state.seq_id] = self.ref_pub[sid]

    @precondition(lambda self: self.drv.seqs)
    @rule(data=st.data())
    def finish(self, data):
        sid = data.draw(st.sampled_from(sorted(self.drv.seqs)))
        self.drv.finish(sid)
        del self.ref_pub[sid]

    @precondition(lambda self: self.drv.seqs)
    @rule(data=st.data())
    def preempt(self, data):
        sid = data.draw(st.sampled_from(sorted(self.drv.seqs)))
        self.waiting.append(list(self.drv.seqs[sid].tokens))
        self.drv.finish(sid)
        del self.ref_pub[sid]

    @precondition(lambda self: self.waiting)
    @rule()
    def resume(self):
        self._admit(self.waiting.pop(0))

    @rule(tokens=prompts)
    def lookup(self, tokens):
        want = self._ref_lookup(tokens)
        got = self.alloc.index.lookup(self.drv.root, tokens, (len(tokens) - 1) // self.bs)
        assert got == want, f"lookup {tokens}: index {got}, reference {want}"
        assert len(got) * self.bs <= len(tokens) - 1
        for i, b in enumerate(got):  # the matched blocks really hold these tokens
            for o in range(self.bs):
                assert self.drv.store.data.get((b, o)) == tokens[i * self.bs + o]

    @rule(n=st.integers(1, 3))
    def evict(self, n):
        before = self.alloc.index.cached_count()
        moved = self.alloc.evict(n)
        assert moved == min(n, before)

    # invariants
    @invariant()
    def invariants(self):
        self.alloc.check(self.drv.tables())
        self.drv.check_data()
        for s in self.drv.seqs.values():
            for i, b in enumerate(s.state.table):
                if self.alloc.blocks[b].hash is not None:
                    assert (i + 1) * self.bs <= s.state.len_t, f"partial block {b} is published"

    def teardown(self):
        if not hasattr(self, "drv"):
            return
        for sid in list(self.drv.seqs):
            self.drv.finish(sid)
        self.alloc.check([])
        assert all(b.ref == 0 for b in self.alloc.blocks)
        assert self.alloc.available() == self.alloc.num_blocks


TestAllocatorMachine = AllocatorMachine.TestCase
