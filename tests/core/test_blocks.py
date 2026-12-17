"""BlockAllocator: reference counts, the free list, the cache and copy-on-write."""

import pytest
from kvsim import Driver

from slipstream.core.blocks import BlockAllocator, SeqState
from slipstream.core.prefix import PrefixIndex

BS = 4


def make(num_blocks=8, policy="lru", cache_blocks=None):
    idx = PrefixIndex(BS, policy=policy, fingerprint=b"m", dtype="float32")
    return BlockAllocator(num_blocks, idx, cache_blocks=cache_blocks)


def toks(n, base=0):
    return [base + i for i in range(n)]


def test_fresh_pool():
    a = make(5)
    assert a.available() == 5
    assert a.live_count() == 0
    a.check([])


def test_peak_live_blocks_counts_revival_once():
    a = make(3)
    b = a.alloc()
    a.publish(b, b"cached")
    a.decref(b)
    other = a.alloc()
    assert a.live_count() == 1
    a.incref(b)
    a.incref(b)
    a.check([[other], [b], [b]])
    assert a.peak_live_blocks == a.live_count() == 2


def test_alloc_until_empty_then_none():
    a = make(3)
    got = [a.alloc() for _ in range(3)]
    assert sorted(got) == [0, 1, 2]
    assert a.alloc() is None
    assert all(a.blocks[b].ref == 1 for b in got)
    a.check([[b] for b in got])
    for b in got:
        a.decref(b)
    assert a.available() == 3
    a.check([])


def test_decref_below_zero_and_bad_incref_raise():
    a = make(2)
    b = a.alloc()
    a.decref(b)
    with pytest.raises(AssertionError):
        a.decref(b)
    with pytest.raises(AssertionError):
        a.incref(b)  # a free block cannot be revived, only a cached one


def test_alloc_prefers_free_list_over_cached_blocks():
    a = make(4)
    d = Driver(a)
    s = d.admit(toks(9))  # 3 blocks, 2 full and published
    d.finish(s.state.seq_id)
    assert a.index.cached_count() == 2
    b = a.alloc()
    assert a.blocks[b].hash is None
    assert a.index.cached_count() == 2  # took a free block, kept the cache


def test_admit_publishes_full_blocks_and_second_admit_hits():
    a = make(8)
    d = Driver(a)
    s1 = d.admit(toks(10))
    assert s1.state.published == 2 and s1.state.len_t == 10
    assert all(a.blocks[b].hash is not None for b in s1.state.table[:2])
    assert a.blocks[s1.state.table[2]].hash is None
    s2 = d.admit(toks(10) + [50, 51])
    assert s2.state.table[:2] == s1.state.table[:2]
    assert a.blocks[s1.state.table[0]].ref == 2
    a.check(d.tables())
    d.check_data()


def test_lookup_never_matches_the_whole_prompt():
    a = make(8)
    d = Driver(a)
    s1 = d.admit(toks(8))  # exactly two full blocks, both published
    assert s1.state.published == 2
    t1 = list(s1.state.table)
    d.finish(s1.state.seq_id)
    for n in (8, 4, 1):
        st = a.match(99, d.root, toks(n))
        assert st.len_t <= n - 1
        assert len(st.table) == (n - 1) // BS
        a.release(st)
    s2 = d.admit(toks(8))
    assert s2.state.table[0] == t1[0]
    # the last block was recomputed into a free block; its cached twin keeps the hash
    assert s2.state.len_t == 8 and a.blocks[s2.state.table[1]].hash is None
    a.check(d.tables())
    d.check_data()


def test_tail_first_release_order():
    a = make(8, policy="lru")
    d = Driver(a)
    s = d.admit(toks(13))  # blocks 0..2 full, block 3 partial
    table = list(s.state.table)
    d.finish(s.state.seq_id)
    # deeper blocks were released first, so they sit at the eviction end
    assert [a.index.evict_one() for _ in range(3)] == [table[2], table[1], table[0]]


def test_fifo_ignores_hits_and_lru_does_not():
    for policy in ("lru", "fifo"):
        a = make(16, policy=policy)
        d = Driver(a)
        x = d.admit([1] * BS + [9])
        y = d.admit([2] * BS + [9])
        bx, by = x.state.table[0], y.state.table[0]
        d.finish(x.state.seq_id)
        d.finish(y.state.seq_id)
        hit = d.admit([1] * BS + [7])  # hit on x's block, then release it again
        assert hit.state.table[0] == bx
        d.finish(hit.state.seq_id)
        first = a.index.evict_one()
        assert first == (bx if policy == "fifo" else by), policy


def test_cache_blocks_cap_holds():
    a = make(16, cache_blocks=2)
    d = Driver(a)
    s = d.admit(toks(17))  # 4 full published blocks
    table = list(s.state.table)
    d.finish(s.state.seq_id)
    assert a.index.cached_count() == 2
    # tail first release plus lru: the two head blocks survive
    assert {b for b in table[:2]} == set(a.index._queue)
    assert a.available() == 16
    a.check([])
    for i in range(5):
        t = d.admit(toks(5, base=100 * (i + 1)))
        d.finish(t.state.seq_id)
        assert a.index.cached_count() <= 2
    a.check([])


def test_cache_blocks_zero_keeps_nothing():
    a = make(8, cache_blocks=0)
    d = Driver(a)
    s = d.admit(toks(9))
    d.finish(s.state.seq_id)
    assert a.index.cached_count() == 0
    assert a.available() == 8
    a.check([])


def test_eviction_never_returns_a_block_with_ref_above_zero():
    a = make(6)
    d = Driver(a)
    keep = d.admit(toks(9))  # 3 blocks, 2 published and live
    gone = d.admit(toks(9, base=50))  # 3 more blocks
    gone_table = list(gone.state.table)
    d.finish(gone.state.seq_id)  # its 2 published blocks become cached, 1 free
    live = set(keep.state.table)
    seen = []
    while (b := a.alloc()) is not None:
        seen.append(b)
        assert b not in live
        assert a.blocks[b].ref == 1 and a.blocks[b].hash is None
    assert sorted(seen) == sorted(gone_table)
    assert a.index.evict_one() is None
    a.check(d.tables() + [[b] for b in seen])


def test_prepare_write_is_atomic_when_the_pool_is_short():
    a = make(3)
    st = SeqState(0, [])
    assert a.prepare_write(st, 13) is None  # needs 4 blocks
    assert st.table == [] and a.available() == 3
    assert a.prepare_write(st, 12) == []
    assert len(st.table) == 3


def test_fork_then_write_triggers_exactly_one_copy_and_leaves_sibling_untouched():
    a = make(8)
    d = Driver(a)
    parent = d.admit(toks(6))  # block 0 full and published, block 1 holds 2 tokens
    child = d.fork(parent.state.seq_id)
    assert child.state.table == parent.state.table
    assert all(a.blocks[b].ref == 2 for b in parent.state.table)
    before = {t: d.store.read(parent.state, t) for t in range(6)}
    assert d.append(child.state.seq_id, [500, 501, 502])
    assert d.store.copies == 1
    assert child.state.table[0] == parent.state.table[0]  # full shared block is not copied
    assert child.state.table[1] != parent.state.table[1]
    assert {t: d.store.read(parent.state, t) for t in range(6)} == before
    assert a.blocks[parent.state.table[1]].ref == 1
    assert d.append(parent.state.seq_id, [600, 601])  # now private again: no copy
    assert d.store.copies == 1
    d.check_data()
    a.check(d.tables())
    d.finish(parent.state.seq_id)
    d.finish(child.state.seq_id)
    a.check([])


def test_fork_at_block_boundary_needs_no_copy():
    a = make(8)
    d = Driver(a)
    p = d.admit(toks(8))
    c = d.fork(p.state.seq_id)
    assert d.append(c.state.seq_id, [1, 2])
    assert d.append(p.state.seq_id, [3, 4])
    assert d.store.copies == 0
    d.check_data()
    a.check(d.tables())


def test_duplicate_prefix_computed_twice_publishes_once():
    a = make(8)
    d = Driver(a)
    s1 = d.admit(toks(3))
    s2 = d.admit(toks(3))  # nothing cached yet: both compute the same first block
    assert d.append(s1.state.seq_id, [3])
    assert d.append(s2.state.seq_id, [3])
    b1, b2 = s1.state.table[0], s2.state.table[0]
    assert a.blocks[b1].hash is not None and a.blocks[b2].hash is None
    d.finish(s2.state.seq_id)
    assert a.blocks[b2].ref == 0 and b2 in a._free  # unpublished duplicate goes to the free list
    a.check(d.tables())


def test_policy_none_frees_everything_on_release():
    a = make(8, policy="none")
    d = Driver(a)
    s = d.admit(toks(9))
    d.finish(s.state.seq_id)
    assert a.index.cached_count() == 0
    s2 = d.admit(toks(9))
    assert s2.state.published == 2 and s2.state.len_t == 9
    a.check(d.tables())


def test_check_detects_a_broken_ref_count():
    a = make(4)
    d = Driver(a)
    s = d.admit(toks(5))
    a.blocks[s.state.table[0]].ref += 1
    with pytest.raises(AssertionError):
        a.check(d.tables())
