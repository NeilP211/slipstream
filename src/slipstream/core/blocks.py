"""Block allocator for the paged KV pool, and per-sequence block tables.

The pool has `num_blocks` blocks of `block_size` token slots. Every block is in exactly one
state:
- free: ref 0, no hash, on the free list;
- cached: ref 0, published (hash set), in the prefix index's eviction queue;
- live: ref > 0, referenced by the tables of `ref` live sequences.

A block is published (given a hash) only when all of its slots hold committed tokens, and a
published or shared block is never written again: a writer that needs such a block gets a
private copy instead (copy-on-write). With full-block sharing that only happens after `fork`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from slipstream.core.prefix import PrefixIndex

Copy = tuple[int, int, int]  # (source block, destination block, slots to copy)


@dataclass(slots=True)
class Block:
    id: int
    ref: int = 0
    hash: bytes | None = None  # set means published and full


@dataclass(slots=True)
class SeqState:
    seq_id: int
    table: list[int] = field(default_factory=list)
    len_t: int = 0  # committed positions in the target KV space
    len_d: int | None = None  # committed positions in the draft KV space, if there is one
    published: int = 0  # leading blocks already hashed (published here or by a twin)
    chain: bytes = b""  # hash of block `published - 1`, or the root

    def committed(self) -> int:
        return self.len_t if self.len_d is None else min(self.len_t, self.len_d)


class BlockAllocator:
    def __init__(self, num_blocks: int, index: PrefixIndex, cache_blocks: int | None = None):
        if num_blocks < 1:
            raise ValueError("num_blocks must be at least 1")
        if cache_blocks is not None and cache_blocks < 0:
            raise ValueError("cache_blocks must be non-negative")
        self.num_blocks = num_blocks
        self.peak_live_blocks = 0
        self.index = index
        self.cache_blocks = cache_blocks
        self.blocks = [Block(i) for i in range(num_blocks)]
        self._free: list[int] = list(range(num_blocks - 1, -1, -1))  # pop() gives block 0 first

    @property
    def block_size(self) -> int:
        return self.index.block_size

    # counts
    def available(self) -> int:
        """Blocks an allocation can obtain: free plus evictable."""
        return len(self._free) + self.index.cached_count()

    def live_count(self) -> int:
        return self.num_blocks - self.available()

    def _record_peak(self) -> None:
        # A later preemption in the same plan can hide this peak from the engine.
        self.peak_live_blocks = max(self.peak_live_blocks, self.live_count())

    # single-block operations
    def alloc(self) -> int | None:
        """A block with ref 1 and no hash: from the free list, else by evicting a cached block."""
        if self._free:
            b = self._free.pop()
        else:
            b = self.index.evict_one()
            if b is None:
                return None
            self.blocks[b].hash = None
        self.blocks[b].ref = 1
        self._record_peak()
        return b

    def incref(self, b: int) -> None:
        blk = self.blocks[b]
        if blk.ref == 0:
            if blk.hash is None:
                raise AssertionError(f"incref of free block {b}")
            self.index.dequeue(b)  # a cached block is revived
        blk.ref += 1
        if blk.ref == 1:
            self._record_peak()

    def decref(self, b: int) -> None:
        blk = self.blocks[b]
        if blk.ref <= 0:
            raise AssertionError(f"decref of block {b} with ref {blk.ref}")
        blk.ref -= 1
        if blk.ref:
            return
        if blk.hash is None:
            self._free.append(b)
            return
        self.index.enqueue(b)
        if self.cache_blocks is not None:
            self.evict(self.index.cached_count() - self.cache_blocks)

    def evict(self, n: int = 1) -> int:
        """Move up to `n` cached blocks to the free list in policy order. Returns how many moved."""
        moved = 0
        while moved < n:
            b = self.index.evict_one()
            if b is None:
                break
            self.blocks[b].hash = None
            self._free.append(b)
            moved += 1
        return moved

    def publish(self, b: int, h: bytes) -> bool:
        """Give live block `b` the hash `h`. False if the index declines (policy none, or
        another block already holds the same prefix): `b` then stays private."""
        blk = self.blocks[b]
        if blk.ref < 1 or blk.hash is not None:
            raise AssertionError(f"publish of block {b} with ref {blk.ref}, hash {blk.hash!r}")
        if not self.index.publish(h, b):
            return False
        blk.hash = h
        return True

    # sequence-level operations
    def match(self, seq_id: int, root: bytes, tokens: Sequence[int]) -> SeqState:
        """New sequence state holding the longest cached prefix of `tokens`. At least one
        token is always left to compute, because its logits are needed."""
        max_blocks = (len(tokens) - 1) // self.block_size
        blocks = self.index.lookup(root, tokens, max_blocks)
        for b in blocks:
            self.incref(b)
        chain = self.blocks[blocks[-1]].hash if blocks else root
        n = len(blocks) * self.block_size
        return SeqState(seq_id, list(blocks), len_t=n, published=len(blocks), chain=chain)

    def _first_write_block(self, seq: SeqState) -> int:
        return seq.committed() // self.block_size

    def blocks_needed(self, seq: SeqState, end: int) -> int:
        """Allocations `prepare_write(seq, end)` would make: new table entries plus copies."""
        bs = self.block_size
        first = self._first_write_block(seq)
        last = (end - 1) // bs
        need = max(0, last + 1 - len(seq.table))
        for i in range(first, min(last + 1, len(seq.table))):
            blk = self.blocks[seq.table[i]]
            if blk.ref != 1 or blk.hash is not None:
                need += 1
        return need

    def prepare_write(self, seq: SeqState, end: int) -> list[Copy] | None:
        """Make every slot from the committed length up to `end` writable by `seq`: extend the
        table and replace shared or published blocks by private copies. All or nothing:
        returns None, changing nothing, if the pool cannot supply the blocks. Otherwise
        returns the block copies to run before the step writes. A copy covers the slots that
        hold target KV (below `len_t`); with a draft space one behind, the caller trims the
        draft pool's copy to `len_d`."""
        bs = self.block_size
        if end <= seq.committed():
            return []
        if self.blocks_needed(seq, end) > self.available():
            return None
        copies: list[Copy] = []
        start = seq.committed()
        last = (end - 1) // bs
        for i in range(start // bs, min(last + 1, len(seq.table))):
            old = seq.table[i]
            blk = self.blocks[old]
            if blk.ref == 1 and blk.hash is None:
                continue
            new = self.alloc()
            assert new is not None
            filled = min(bs, seq.len_t - i * bs)
            if filled > 0:
                copies.append((old, new, filled))
            seq.table[i] = new
            self.decref(old)
        while len(seq.table) <= last:
            b = self.alloc()
            assert b is not None
            seq.table.append(b)
        return copies

    def publish_committed(self, seq: SeqState, tokens: Sequence[int], upto: int) -> int:
        """Publish every block of `seq` whose slots all lie below `upto` committed positions
        (the caller passes the minimum over KV spaces). Returns how many were newly hashed."""
        bs = self.block_size
        done = 0
        while (seq.published + 1) * bs <= upto:
            i = seq.published
            h = self.index.chain(seq.chain, tokens[i * bs : (i + 1) * bs])
            b = seq.table[i]
            if self.blocks[b].hash is None:
                self.publish(b, h)
            seq.chain = h
            seq.published += 1
            done += 1
        return done

    def fork(self, seq: SeqState, new_id: int) -> SeqState:
        """A sibling sharing every block of `seq` that holds committed positions in some KV
        space (the target can be one position ahead of the draft)."""
        nb = -(-seq.len_t // self.block_size)
        table = seq.table[:nb]
        for b in table:
            self.incref(b)
        return SeqState(new_id, list(table), seq.len_t, seq.len_d, seq.published, seq.chain)

    def release(self, seq: SeqState) -> None:
        """Drop every block of `seq`, deepest first, so descendants are evicted before their
        ancestors under lru."""
        for b in reversed(seq.table):
            self.decref(b)
        seq.table.clear()

    # invariants
    def check(self, tables: Iterable[Sequence[int]] | None = None) -> None:
        """Assert invariants I1, I3, I6, and I2 when the live tables are given."""
        free = set(self._free)
        assert len(free) == len(self._free), "free list has duplicates"
        queued = set(self.index._queue)
        live = {b.id for b in self.blocks if b.ref > 0}
        # I1: exactly one state per block
        assert not (free & queued) and not (free & live) and not (queued & live), (
            "I1: a block is in two states"
        )
        assert free | queued | live == set(range(self.num_blocks)), "I1: a block has no state"
        for b in free:
            assert self.blocks[b].ref == 0 and self.blocks[b].hash is None, f"I1: free block {b}"
        for b in queued:
            assert self.blocks[b].hash is not None, f"I1: cached block {b} has no hash"
        # I3: the index maps h to b iff block b is published with hash h
        idx_map = self.index._map
        published = {b.id: b.hash for b in self.blocks if b.hash is not None}
        assert len(idx_map) == len(published), "I3: index and blocks disagree on count"
        for h, b in idx_map.items():
            assert published.get(b) == h, f"I3: index maps a hash to block {b}"
        assert self.index._hash == published, "I3: reverse map out of date"
        # I6
        assert self.available() + len(live) == self.num_blocks, "I6"
        if self.cache_blocks is not None:
            assert len(queued) <= self.cache_blocks, "cache_blocks cap exceeded"
        # I2
        if tables is not None:
            counts = [0] * self.num_blocks
            for t in tables:
                for b in t:
                    counts[b] += 1
            for blk in self.blocks:
                assert blk.ref == counts[blk.id], (
                    f"I2: block {blk.id} has ref {blk.ref} but {counts[blk.id]} table entries"
                )
