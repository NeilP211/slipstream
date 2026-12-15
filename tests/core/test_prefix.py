"""PrefixIndex: chained block hashes, lookup and eviction order."""

import hashlib
import struct

import pytest

from slipstream.core.prefix import PrefixIndex

BS = 4


def make(policy="lru", **kw):
    return PrefixIndex(BS, policy=policy, fingerprint=b"model-x", dtype="bfloat16", **kw)


def test_chain_hash_is_blake2b_128_over_le_uint32():
    idx = make()
    parent = idx.root(b"")
    h = idx.chain(parent, [1, 2, 3, 70000])
    want = hashlib.blake2b(parent + struct.pack("<4I", 1, 2, 3, 70000), digest_size=16).digest()
    assert h == want
    assert len(h) == 16


def test_chain_rejects_partial_block_and_bad_tokens():
    idx = make()
    root = idx.root(b"")
    with pytest.raises(ValueError):
        idx.chain(root, [1, 2, 3])
    with pytest.raises((ValueError, OverflowError, struct.error)):
        idx.chain(root, [1, 2, 3, -1])


def test_root_depends_on_salt_fingerprint_dtype_and_block_size():
    a = make().root(b"")
    assert a == make().root(b"")
    assert a != make().root(b"tenant-2")
    assert a != PrefixIndex(BS, fingerprint=b"model-y", dtype="bfloat16").root(b"")
    assert a != PrefixIndex(BS, fingerprint=b"model-x", dtype="float16").root(b"")
    assert a != PrefixIndex(8, fingerprint=b"model-x", dtype="bfloat16").root(b"")
    # field boundaries are unambiguous: moving a byte between salt and fingerprint changes the root
    left = PrefixIndex(BS, fingerprint=b"bc").root(b"a")
    assert left != PrefixIndex(BS, fingerprint=b"c").root(b"ab")


def test_chain_depends_on_parent_and_order():
    idx = make()
    r = idx.root(b"")
    h1 = idx.chain(r, [1, 2, 3, 4])
    assert idx.chain(h1, [5, 6, 7, 8]) != idx.chain(r, [5, 6, 7, 8])
    assert idx.chain(r, [1, 2, 3, 4]) != idx.chain(r, [4, 3, 2, 1])


def publish_prompt(idx, root, tokens, first_block):
    """Publish every full block of `tokens` at block ids first_block, first_block + 1, ..."""
    h = root
    for i in range(len(tokens) // BS):
        h = idx.chain(h, tokens[i * BS : (i + 1) * BS])
        assert idx.publish(h, first_block + i)
    return h


def test_lookup_walks_from_root_and_stops_at_first_miss():
    idx = make()
    root = idx.root(b"")
    toks = list(range(12))
    publish_prompt(idx, root, toks, 10)
    assert idx.lookup(root, toks + [99], max_blocks=3) == [10, 11, 12]
    assert idx.lookup(root, toks, max_blocks=2) == [10, 11]
    changed = toks[:4] + [77] + toks[5:]
    assert idx.lookup(root, changed, max_blocks=3) == [10]
    assert idx.lookup(idx.root(b"other"), toks, max_blocks=3) == []


def test_lookup_respects_max_blocks_and_partial_tail():
    idx = make()
    root = idx.root(b"")
    publish_prompt(idx, root, list(range(8)), 0)
    assert idx.lookup(root, list(range(7)), max_blocks=5) == [0]
    assert idx.lookup(root, list(range(8)), max_blocks=0) == []


def test_publish_refuses_a_second_block_for_the_same_hash():
    idx = make()
    h = idx.chain(idx.root(b""), [1, 1, 1, 1])
    assert idx.publish(h, 3)
    assert not idx.publish(h, 4)
    assert idx.block_of(h) == 3
    assert idx.hash_of(4) is None


def test_policy_none_never_publishes():
    idx = make("none")
    h = idx.chain(idx.root(b""), [1, 2, 3, 4])
    assert not idx.publish(h, 0)
    assert idx.lookup(idx.root(b""), [1, 2, 3, 4, 5], 1) == []


def test_unknown_policy_rejected():
    with pytest.raises(ValueError):
        PrefixIndex(BS, policy="lfu")


def three_cached(policy):
    idx = make(policy)
    root = idx.root(b"")
    hs = []
    h = root
    for i in range(3):
        h = idx.chain(h, [i] * BS)
        assert idx.publish(h, i)
        hs.append(h)
    return idx, hs


def test_evict_one_removes_hash_entry_and_returns_block():
    idx, hs = three_cached("lru")
    for b in (2, 1, 0):
        idx.enqueue(b)
    assert idx.cached_count() == 3
    b = idx.evict_one()
    assert b == 2
    assert idx.block_of(hs[2]) is None and idx.hash_of(2) is None
    assert idx.cached_count() == 2
    assert idx.evictions == 1


def test_lru_orders_by_last_release_and_fifo_by_first_publish():
    for policy, want in (("lru", [1, 2, 0]), ("fifo", [0, 1, 2])):
        idx, _ = three_cached(policy)
        for b in (0, 1, 2):
            idx.enqueue(b)
        idx.dequeue(0)  # a hit: the block goes live
        idx.enqueue(0)  # and is released again
        assert [idx.evict_one() for _ in range(3)] == want, policy
        assert idx.evict_one() is None


def test_dequeue_of_unqueued_block_is_an_error():
    idx, _ = three_cached("lru")
    with pytest.raises(KeyError):
        idx.dequeue(1)


def test_heap_stays_bounded_under_churn():
    idx, _ = three_cached("fifo")
    for _ in range(1000):
        idx.enqueue(1)
        idx.dequeue(1)
    assert len(idx._heap) < 200
