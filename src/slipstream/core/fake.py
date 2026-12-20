"""FakeRunner: a toy language model over a simulated KV pool that checks KV integrity.

Every slot of the simulated pool holds a record `(token, position, prefix hash, writer, step)`.
The prefix hash of position `t` chains every token at positions `0 .. t`, so a record proves
which whole prefix produced it. For each segment the runner:

1. applies the plan's block copies;
2. writes one record per row through the block table;
3. walks every visible position `0 .. end-1` through the table and checks that the record is
   there, sits at the right position, chains onto the record before it, matches the row's
   input token for this step's rows, and was written in an earlier step for positions before
   the segment (a sequence may only read KV that was committed before the step, or its own
   rows). With an expected token history it also checks every position against that request,
   so even a consistent chain from a different request fails;
4. samples the next token from the toy LM at the last row's prefix hash (`sample="last"`),
   or at every row (`sample="all"`, verify segments), and returns the distributions it
   sampled from.

The toy LM's next-token distribution is a function of the prefix hash alone, so a corrupted
table changes the output, and `ToyLM.generate` gives the expected output of a request run
alone. Times come from a fixed cost model; they are simulated, never measurements.

Speculation uses two runners, one per KV space: the target runner holds a `ToyLM` and the
draft runner a `DraftToyLM` (the target's logits plus seeded noise). `FakeRunner.accept`
applies the acceptance rule of `core.specmath` to the logged distributions. The toy models
ignore top-k and top-p.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np

from slipstream.core import plan as planmod
from slipstream.core import rng, specmath
from slipstream.core.plan import (
    AcceptRequest,
    AcceptResult,
    KVGeometry,
    Segment,
    StepPlan,
    StepResult,
)
from slipstream.core.specmath import inverse_cdf


class KVIntegrityError(AssertionError):
    """A row read or wrote KV that does not belong to its sequence's prefix."""


class ToyLM:
    """Deterministic toy LM: the next-token distribution depends only on the prefix hash."""

    def __init__(self, vocab: int = 16, seed: int = 0):
        if not 2 <= vocab <= 64:
            raise ValueError("vocab must be in [2, 64]")
        self.vocab = vocab
        self._root = hashlib.blake2b(b"toylm" + struct.pack("<Q", seed), digest_size=16).digest()

    def root(self) -> bytes:
        return self._root

    @staticmethod
    def advance(h: bytes, token: int) -> bytes:
        return hashlib.blake2b(h + struct.pack("<I", token), digest_size=16).digest()

    def prefix_hash(self, tokens: Iterable[int]) -> bytes:
        h = self._root
        for t in tokens:
            h = self.advance(h, t)
        return h

    def logits(self, h: bytes) -> np.ndarray:
        raw = hashlib.blake2b(b"logits" + h, digest_size=64).digest()[: self.vocab]
        return np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 32.0

    def probs(self, h: bytes, temperature: float) -> np.ndarray:
        z = self.logits(h) / temperature
        z = np.exp(z - z.max())
        return z / z.sum()

    def sample(self, h: bytes, temperature: float, u: float) -> int:
        if temperature <= 0:
            return int(np.argmax(self.logits(h)))
        return inverse_cdf(self.probs(h, temperature), u)

    def generate(
        self,
        tokens: Sequence[int],
        max_new: int,
        temperature: float = 0.0,
        seed: int = 0,
        eos_ids: Iterable[int] = (),
        ignore_eos: bool = False,
    ) -> list[int]:
        """Output of a request run alone: the reference every scheduled run must equal."""
        eos = set(eos_ids)
        h = self.prefix_hash(tokens)
        out: list[int] = []
        while len(out) < max_new:
            pos = len(tokens) + len(out)
            tok = self.sample(h, temperature, rng.uniform(seed, pos, rng.STREAM_TOKEN))
            out.append(tok)
            if tok in eos and not ignore_eos:
                break
            h = self.advance(h, tok)
        return out


class DraftToyLM(ToyLM):
    """Stand-in for a draft model: the target's logits plus `noise` times seeded noise. It
    shares the target's root, so prefix hashes agree. With noise 0 it equals the target and
    every draft is accepted."""

    def __init__(self, target: ToyLM, noise: float, seed: int = 1):
        if noise < 0:
            raise ValueError("noise must be non-negative")
        self.vocab = target.vocab
        self._root = target.root()
        self._target = target
        self.noise = noise
        self._salt = b"draft" + struct.pack("<Q", seed)

    def logits(self, h: bytes) -> np.ndarray:
        raw = hashlib.blake2b(self._salt + h, digest_size=64).digest()[: self.vocab]
        extra = np.frombuffer(raw, dtype=np.uint8).astype(np.float64) / 32.0
        return self._target.logits(h) + self.noise * extra


@dataclass(frozen=True, slots=True)
class Record:
    token: int
    pos: int
    phash: bytes
    writer: int  # seq_id
    step: int


@dataclass(frozen=True, slots=True)
class CostModel:
    """Simulated step time: fixed cost, per-row cost, and per attended KV position."""

    fixed_s: float = 2e-3
    per_row_s: float = 5e-5
    per_kv_s: float = 2e-8

    def step_time(self, plan: StepPlan) -> float:
        kv = 0
        for s in plan.segments:
            n = len(s.tokens)
            kv += n * s.pos + n * (n + 1) // 2
        return self.fixed_s + self.per_row_s * plan.rows + self.per_kv_s * kv


class FakeRunner:
    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        lm: ToyLM | None = None,
        cost: CostModel | None = None,
        *,
        expected_tokens: Callable[[int], Sequence[int]] | None = None,
        space: str | None = None,
        accept_fn: specmath.AcceptFn = specmath.accept,
    ):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.lm = lm or ToyLM()
        self.cost = cost or CostModel()
        self.expected_tokens = expected_tokens
        self.space = space  # if set, plans for the other KV space are refused
        self.accept_fn = accept_fn  # tests inject wrong rules here
        self.geometry = KVGeometry(1, 1, 1, 4, self.lm.vocab)
        self.slots: dict[str, dict[int, Record]] = {"target": {}, "draft": {}}
        self.step = 0
        self.rows_checked = 0

    def _fail(self, seg: Segment, msg: str) -> None:
        raise KVIntegrityError(f"step {self.step} seq {seg.seq_id} ({seg.kind} @ {seg.pos}): {msg}")

    def _slot(self, seg: Segment, t: int) -> int:
        bs = self.block_size
        if t // bs >= len(seg.table):
            self._fail(seg, f"table of {len(seg.table)} blocks does not cover position {t}")
        s = planmod.slot_of(seg.table, t, bs)
        if not 0 <= s < self.num_blocks * bs:
            self._fail(seg, f"slot {s} outside the pool")
        return s

    def execute(self, plan: StepPlan) -> StepResult:
        if self.space is not None and plan.space != self.space:
            raise ValueError(f"{self.space} runner got a {plan.space} plan")
        self.step += 1
        pool = self.slots[plan.space]
        bs = self.block_size
        for src, dst, n in plan.copies:
            for o in range(n):
                rec = pool.get(src * bs + o)
                if rec is None:
                    raise KVIntegrityError(f"step {self.step}: copy from empty slot of block {src}")
                pool[dst * bs + o] = rec
        seen: set[int] = set()
        for seg in plan.segments:
            if seg.seq_id in seen:
                self._fail(seg, "two segments for one sequence in a step")
            seen.add(seg.seq_id)
            if seg.table != tuple(seg.table[: -(-seg.end // bs)]) or len(seg.table) * bs < seg.end:
                self._fail(seg, "table does not cover the segment")
        # all writes first (a real runner scatters every row before attention reads)
        written: dict[int, int] = {}
        hashes_by_seg: dict[int, list[bytes]] = {}
        for seg in plan.segments:
            h = self._prefix_before(pool, seg)
            hashes = hashes_by_seg[seg.seq_id] = []
            for i, tok in enumerate(seg.tokens):
                t = seg.pos + i
                h = self.lm.advance(h, tok)
                hashes.append(h)
                s = self._slot(seg, t)
                if s in written:
                    self._fail(seg, f"slot {s} written twice in one step")
                written[s] = seg.seq_id
                pool[s] = Record(tok, t, h, seg.seq_id, self.step)
        tokens: dict[int, tuple[int, ...]] = {}
        dists: dict[int, np.ndarray] = {}
        for seg in plan.segments:
            self._check_reads(pool, seg)
            if seg.sample == "none":
                continue
            rows = hashes_by_seg[seg.seq_id][-1:] if seg.sample == "last" else hashes_by_seg[
                seg.seq_id]
            if seg.temperature > 0 and len(seg.u) != len(rows):
                self._fail(seg, f"{len(rows)} sampled rows but {len(seg.u)} uniforms")
            t_dist = seg.temperature if seg.temperature > 0 else 1.0
            dists[seg.seq_id] = np.stack([self.lm.probs(h, t_dist) for h in rows])
            tokens[seg.seq_id] = tuple(
                self.lm.sample(h, seg.temperature, seg.u[i] if seg.temperature > 0 else 0.0)
                for i, h in enumerate(rows)
            )
        return StepResult(tokens, dists, 0.0, self.cost.step_time(plan))

    def launch(self, plan: StepPlan, prev: StepResult | None = None) -> StepResult:
        """Lookahead seam: start a step and return its handle. The fake runs it at once, which
        is the order a real device runs queued steps in. A `follows` plan takes each row's
        input token from `prev`, the handle of the step before it."""
        if plan.follows:
            if prev is None:
                raise ValueError("a follows plan needs the previous step's handle")
            segs = []
            for s in plan.segments:
                if s.tokens != (planmod.PENDING,) or s.seq_id not in prev.tokens:
                    self._fail(s, "lookahead row without a pending token from the previous step")
                segs.append(replace(s, tokens=(prev.tokens[s.seq_id][-1],)))
            plan = replace(plan, segments=tuple(segs), follows=False)
        return self.execute(plan)

    def finish(self, handle: StepResult) -> StepResult:
        return handle

    def accept(self, verify: StepResult, drafts: list[StepResult],
               req: AcceptRequest) -> AcceptResult:
        """The acceptance rule on the logged distributions: `p` from the verify step (K+1 rows
        per sequence), `q` from the sampled row of each draft step. Greedy rows use the exact
        argmax rule. The residual uniform is the one of the position the next token takes."""
        out: dict[int, tuple[int, int]] = {}
        for row in req.rows:
            p = verify.dists[row.seq_id]
            if row.greedy:
                out[row.seq_id] = specmath.accept_greedy(p, row.drafts)
                continue
            q = np.stack([d.dists[row.seq_id][-1] for d in drafts])
            a = specmath.count_accepts(p, q, row.drafts, row.u_accept)
            out[row.seq_id] = self.accept_fn(
                p, q, np.array(row.drafts), np.array(row.u_accept), row.u_residual[a]
            )
        return AcceptResult(out)

    def _prefix_before(self, pool: dict[int, Record], seg: Segment) -> bytes:
        if seg.pos == 0:
            return self.lm.root()
        rec = pool.get(self._slot(seg, seg.pos - 1))
        if rec is None:
            self._fail(seg, f"position {seg.pos - 1} has no KV")
        return rec.phash

    def _check_reads(self, pool: dict[int, Record], seg: Segment) -> None:
        h = self.lm.root()
        expected = self.expected_tokens(seg.seq_id) if self.expected_tokens is not None else None
        for t in range(seg.end):
            rec = pool.get(self._slot(seg, t))
            if rec is None:
                self._fail(seg, f"position {t} reads an empty slot")
            if rec.pos != t:
                self._fail(seg, f"position {t} reads a record of position {rec.pos}")
            if expected is not None:
                if t < len(expected):
                    if rec.token != expected[t]:
                        self._fail(seg, f"position {t} disagrees with the request's token history")
                elif rec.writer != seg.seq_id:  # past the history: this iteration's drafts
                    self._fail(seg, f"tentative position {t} was written by seq {rec.writer}")
            h = self.lm.advance(h, rec.token)
            if rec.phash != h:
                self._fail(seg, f"position {t} reads a record of another prefix")
            if t >= seg.pos:
                if rec.token != seg.tokens[t - seg.pos] or rec.writer != seg.seq_id:
                    self._fail(seg, f"row at position {t} was overwritten")
            elif rec.step == self.step:
                self._fail(seg, f"position {t} reads KV written in this step by seq {rec.writer}")
            self.rows_checked += 1
