"""Prefix index: chained hashes over full KV blocks, and the eviction queue of cached blocks.

A block's hash commits to every token before it: h_0 = blake2b(salt, model fingerprint, dtype,
block size) and h_i = blake2b(h_{i-1} | tokens of block i as little-endian uint32). Only full
blocks are hashed. The index maps a hash to the one block that holds those tokens.

Blocks with reference count 0 that are still published sit in the eviction queue. Order:
- lru: a block enters at the most recent end each time it is released. A hit takes it out of
  the queue (it goes live), so a later release puts it back at the recent end.
- fifo: order of first publish. Hits and releases never change a block's position.
- none: nothing is ever published, so nothing is cached.

The queue is a heap of (key, block) with lazy deletion; `_queue` holds the current key of
every queued block, and an entry is live only if its key still matches.
"""

from __future__ import annotations

import hashlib
import heapq
import struct
from collections.abc import Sequence

POLICIES = ("lru", "fifo", "none")
DIGEST = 16


def _field(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


class PrefixIndex:
    def __init__(
        self, block_size: int, policy: str = "lru", fingerprint: bytes = b"", dtype: str = ""
    ):
        if policy not in POLICIES:
            raise ValueError(f"unknown eviction policy {policy!r}; expected one of {POLICIES}")
        if block_size < 1:
            raise ValueError("block_size must be at least 1")
        self.block_size = block_size
        self.policy = policy
        self._base = _field(fingerprint) + _field(dtype.encode()) + struct.pack("<I", block_size)
        self._pack = struct.Struct(f"<{block_size}I").pack
        self._map: dict[bytes, int] = {}  # hash -> block
        self._hash: dict[int, bytes] = {}  # block -> hash
        self._pub_seq: dict[int, int] = {}  # block -> order of first publish (fifo key)
        self._queue: dict[int, int] = {}  # cached block -> its current key
        self._heap: list[tuple[int, int]] = []
        self._counter = 0
        self.evictions = 0

    # hashing
    def root(self, salt: bytes) -> bytes:
        return hashlib.blake2b(_field(salt) + self._base, digest_size=DIGEST).digest()

    def chain(self, parent: bytes, tokens: Sequence[int]) -> bytes:
        if len(tokens) != self.block_size:
            raise ValueError(f"only full blocks are hashed: got {len(tokens)} tokens")
        return hashlib.blake2b(parent + self._pack(*tokens), digest_size=DIGEST).digest()

    # mapping
    def lookup(self, root: bytes, tokens: Sequence[int], max_blocks: int) -> list[int]:
        """Blocks holding the longest cached prefix of `tokens`, at most `max_blocks` of them.
        Read only: it does not touch the eviction order (admission increfs the blocks)."""
        out: list[int] = []
        if self.policy == "none":
            return out
        bs = self.block_size
        n = min(max_blocks, len(tokens) // bs)
        h = root
        for i in range(n):
            h = self.chain(h, tokens[i * bs : (i + 1) * bs])
            b = self._map.get(h)
            if b is None:
                break
            out.append(b)
        return out

    def publish(self, h: bytes, block: int) -> bool:
        """Map `h` to `block`. False if the policy is none or `h` already maps to a block."""
        if self.policy == "none" or h in self._map:
            return False
        if block in self._hash:
            raise AssertionError(f"block {block} is already published")
        self._map[h] = block
        self._hash[block] = h
        self._pub_seq[block] = self._counter
        self._counter += 1
        return True

    def block_of(self, h: bytes) -> int | None:
        return self._map.get(h)

    def hash_of(self, block: int) -> bytes | None:
        return self._hash.get(block)

    def published_count(self) -> int:
        return len(self._map)

    # eviction queue
    def enqueue(self, block: int) -> None:
        """A published block's reference count reached 0: it becomes evictable."""
        if block in self._queue:
            raise AssertionError(f"block {block} is already queued")
        if self.policy == "fifo":
            key = self._pub_seq[block]
        else:
            key = self._counter
            self._counter += 1
        self._queue[block] = key
        heapq.heappush(self._heap, (key, block))
        if len(self._heap) > 2 * len(self._queue) + 64:
            self._heap = [(k, b) for b, k in self._queue.items()]
            heapq.heapify(self._heap)

    def dequeue(self, block: int) -> None:
        """A cached block was hit: it goes live again and leaves the queue."""
        del self._queue[block]

    def is_cached(self, block: int) -> bool:
        return block in self._queue

    def cached_count(self) -> int:
        return len(self._queue)

    def evict_one(self) -> int | None:
        """Remove the next cached block in policy order: drop its hash entry, return its id."""
        while self._heap:
            key, b = heapq.heappop(self._heap)
            if self._queue.get(b) != key:
                continue  # stale entry
            del self._queue[b]
            del self._map[self._hash.pop(b)]
            del self._pub_seq[b]
            self.evictions += 1
            return b
        return None
