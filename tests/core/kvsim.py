"""Test helper: a slot-level stand-in for the KV pool, driven through a BlockAllocator.

`SlotStore` records which token was written to every slot, applies block copies and refuses
writes that would break invariant I5 (no slot of a published block or of a shared block is
written). `Driver` runs whole sequences (admit, append, fork, release) the way the scheduler
will, so tests can check that every visible position still reads back the right token.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from slipstream.core.blocks import BlockAllocator, SeqState


class SlotStore:
    def __init__(self, block_size: int):
        self.bs = block_size
        self.data: dict[tuple[int, int], int] = {}
        self.copies = 0

    def copy(self, src: int, dst: int, n: int) -> None:
        self.copies += 1
        for o in range(n):
            self.data[(dst, o)] = self.data[(src, o)]

    def write(self, alloc: BlockAllocator, seq: SeqState, pos: int, token: int) -> None:
        b = seq.table[pos // self.bs]
        blk = alloc.blocks[b]
        if blk.ref != 1 or blk.hash is not None:
            raise AssertionError(f"I5: write to block {b} with ref {blk.ref}, hash {blk.hash!r}")
        self.data[(b, pos % self.bs)] = token

    def read(self, seq: SeqState, pos: int) -> int | None:
        return self.data.get((seq.table[pos // self.bs], pos % self.bs))


@dataclass
class Seq:
    state: SeqState
    tokens: list[int] = field(default_factory=list)


class Driver:
    def __init__(self, alloc: BlockAllocator, salt: bytes = b""):
        self.alloc = alloc
        self.bs = alloc.block_size
        self.store = SlotStore(self.bs)
        self.root = alloc.index.root(salt)
        self.seqs: dict[int, Seq] = {}
        self.next_id = 0

    def admit(self, prompt: list[int]) -> Seq | None:
        """Match the cached prefix, then compute the rest of the prompt. None if it does not fit."""
        st = self.alloc.match(self.next_id, self.root, prompt)
        s = Seq(st, list(prompt))
        if not self._extend(s, len(prompt)):
            self.alloc.release(st)
            return None
        self.seqs[self.next_id] = s
        self.next_id += 1
        return s

    def append(self, seq_id: int, new_tokens: list[int]) -> bool:
        s = self.seqs[seq_id]
        s.tokens.extend(new_tokens)
        if self._extend(s, len(s.tokens)):
            return True
        del s.tokens[len(s.tokens) - len(new_tokens) :]
        return False

    def _extend(self, s: Seq, end: int) -> bool:
        st = s.state
        copies = self.alloc.prepare_write(st, end)
        if copies is None:
            return False
        for src, dst, n in copies:
            self.store.copy(src, dst, n)
        for t in range(st.len_t, end):
            self.store.write(self.alloc, st, t, s.tokens[t])
        st.len_t = end
        self.alloc.publish_committed(st, s.tokens, end)
        return True

    def fork(self, seq_id: int) -> Seq:
        s = self.seqs[seq_id]
        child = Seq(self.alloc.fork(s.state, self.next_id), list(s.tokens))
        self.seqs[self.next_id] = child
        self.next_id += 1
        return child

    def finish(self, seq_id: int) -> None:
        self.alloc.release(self.seqs.pop(seq_id).state)

    def tables(self):
        return [s.state.table for s in self.seqs.values()]

    def check_data(self) -> None:
        for s in self.seqs.values():
            for t in range(s.state.len_t):
                got = self.store.read(s.state, t)
                if got != s.tokens[t]:
                    raise AssertionError(f"seq {s.state.seq_id} pos {t}: slot has {got}")
