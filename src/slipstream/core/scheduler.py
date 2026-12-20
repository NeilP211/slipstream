"""Iteration-level scheduler: strict FCFS admission, chunked prefill, LIFO recompute preemption.

Each engine iteration calls `plan(now)`, hands the plan to a runner, then calls
`commit(plan, result, now)`.

`plan`:
1. Cancelled requests leave (their blocks are released; published ones stay cached).
2. Every running sequence that has finished its prefill gets one decode row. If the row needs a
   block the pool cannot supply, the most recently admitted running sequence is preempted by
   recompute (all its blocks released, request pushed to the front of `waiting` with its
   prompt plus generated tokens), until the allocation succeeds. If the requester is itself the
   most recently admitted, it preempts itself; if it is alone it finishes with reason `length`
   (this cannot happen for a request that passed the size check at submit).
3. Admission, in arrival order, stops at the first request that does not fit (no skip-ahead):
   it needs `ceil((tokens + 1 + K) / BS) - matched + watermark` blocks beyond what the
   sequences still in prefill will claim, where `matched` counts prefix-cache hits.
4. The prefill budget is handed out in admission order, at most `max_prefill_segments`
   segments per step. A chunk shrinks to what the pool can hold; a sequence that cannot get a
   single block waits, unless it is the earliest running sequence, which preempts later ones.
   The chunk that holds the last known token samples it: that is the next output token.

`commit` advances lengths, samples are turned into output tokens (replaced by the recorded
token under teacher forcing), newly full blocks are published, and finished requests release
their blocks. Blocks are only ever published at commit, after the runner has written them.

Liveness: the earliest admitted running sequence is never preempted unless it is alone, so it
always advances, and every request finishes.

Speculation (`spec_k = K >= 1`, section 4.8 of the design): every sequence has two KV spaces,
target and draft, that share one block table (mirrored pools), so `SeqState` carries `len_t`
and `len_d`. `plan_spec` replaces `plan`: each decoding sequence gets a `SpecRow` (its `K + 1`
verify positions are made writable up front) and prefill chunks run in both spaces in the same
iteration. `spec.SpecController` runs the draft steps, the verify step and the acceptance rule,
then `commit_spec` appends the `a + 1` new tokens. With pending token `x` at `L`, the target
keeps `len_t = L + a + 1` and the draft `len_d = min(len_t, L + K)`, so after a fully accepted
iteration the draft is one position behind and its next first step has two rows. Rows past
these lengths are tentative: they are never published, and later rows overwrite them. Only
`min(len_t, len_d)` positions count as committed, for publishing and for copy-on-write.
A preempted sequence that already has output resumes by prefilling every token but the pending
one and then speculates from the same position, so its tokens do not depend on preemption.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from slipstream.core import rng
from slipstream.core.blocks import BlockAllocator, SeqState
from slipstream.core.plan import (
    PENDING,
    Copy,
    Segment,
    SpecPlan,
    SpecResult,
    SpecRow,
    StepPlan,
    StepResult,
    blocks_for,
)
from slipstream.core.prefix import PrefixIndex

FINISH_REASONS = ("stop", "length", "forced", "cancelled", "error")


class RequestRejected(ValueError):
    """The request cannot run on this scheduler."""


@dataclass
class Request:
    req_id: int
    prompt: Sequence[int]
    max_new_tokens: int
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    eos_ids: frozenset[int] = frozenset()
    ignore_eos: bool = False
    forced: Sequence[int] | None = None  # teacher forcing: recorded output tokens

    def __post_init__(self):
        if len(self.prompt) < 1:
            raise ValueError("prompt must hold at least one token")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        self.prompt = tuple(self.prompt)
        self.eos_ids = frozenset(self.eos_ids)
        if self.forced is not None:
            self.forced = tuple(self.forced)

    @property
    def budget(self) -> int:
        """Tokens this request will produce at most."""
        if self.forced is not None:
            return min(self.max_new_tokens, len(self.forced))
        return self.max_new_tokens


@dataclass
class SchedulerConfig:
    num_blocks: int
    block_size: int = 16
    max_seqs: int = 32
    max_seq_len: int = 8192
    prefill_tokens_per_step: int = 256
    prefill_tokens_idle: int = 1024  # budget when the step has no decode rows
    max_prefill_segments: int = 4
    evict: str = "lru"
    cache_blocks: int | None = None
    spec_k: int = 0

    @property
    def watermark(self) -> int:
        return max(1, int(0.02 * self.num_blocks))


@dataclass(eq=False)  # identity: `seq in self.running` must not compare every field
class Seq:
    """Scheduler-side state of one request."""

    req: Request
    tokens: list[int]  # prompt plus generated tokens; the last one has no KV yet once decoding
    state: SeqState | None = None
    prefilling: bool = True
    generated: list[int] = field(default_factory=list)
    finish_reason: str | None = None
    # statistics
    cached_tokens: int = 0  # prompt tokens served from the cache at first admission
    computed_tokens: int = 0  # prompt tokens prefilled at first admission
    inherited_tokens: int = 0  # committed KV shared at fork, without an admission
    preemptions: int = 0
    recomputed_tokens: int = 0
    max_committed: int = 0  # longest committed KV prefix, retained across preemptions
    admitted_once: bool = False
    t_submit: float = 0.0
    t_admit: float | None = None
    t_first: float | None = None
    t_finish: float | None = None

    @property
    def seq_id(self) -> int:
        return self.req.req_id

    @property
    def seed(self) -> int:
        return self.req.seed if self.req.seed is not None else self.req.req_id


@dataclass(frozen=True, slots=True)
class Event:
    req_id: int
    token: int | None  # None for a finish without a new token (cancel)
    finish_reason: str | None


class Scheduler:
    def __init__(
        self,
        cfg: SchedulerConfig,
        salt: bytes = b"",
        fingerprint: bytes = b"",
        dtype: str = "",
    ):
        if cfg.spec_k < 0:
            raise ValueError("spec_k must be non-negative")
        self.cfg = cfg
        self.bs = cfg.block_size
        self.k = cfg.spec_k
        self.index = PrefixIndex(cfg.block_size, cfg.evict, fingerprint, dtype)
        self.alloc = BlockAllocator(cfg.num_blocks, self.index, cfg.cache_blocks)
        self.root = self.index.root(salt)
        self.waiting: deque[Seq] = deque()
        self.running: list[Seq] = []  # admission order
        self.seqs: dict[int, Seq] = {}  # every request ever submitted, by id
        self._cancel: set[int] = set()
        self._segs: dict[int, Segment] = {}
        self._spec: dict[int, SpecRow] = {}
        self._copies: list[tuple[int, Copy, int]] = []  # (seq_id, target copy, draft slots)
        self._finished_in_plan: list[Event] = []
        self.steps = 0
        self.preemptions = 0
        self.preempted_planned = 0  # preemptions that dropped rows planned in the same step

    # requests
    def submit(self, req: Request, now: float = 0.0) -> Seq:
        if req.req_id in self.seqs:
            raise ValueError(f"duplicate request id {req.req_id}")
        self.check(req)
        seq = Seq(req, list(req.prompt), t_submit=now)
        self.seqs[req.req_id] = seq
        self.waiting.append(seq)
        return seq

    def check(self, req: Request) -> None:
        """Raise RequestRejected if `req` can never run here. Reads only the config, so another
        thread may call it."""
        if req.budget == 0:
            raise RequestRejected("empty output_token_ids: zero-token decoding is unsupported")
        total = len(req.prompt) + req.budget
        if total > self.cfg.max_seq_len:
            raise RequestRejected(
                f"prompt plus output is {total} tokens, max_seq_len is {self.cfg.max_seq_len}"
            )
        need = blocks_for(total + self.cfg.spec_k, self.bs) + self.cfg.watermark
        if need > self.cfg.num_blocks:
            raise RequestRejected(
                f"request needs {need} blocks with the watermark; "
                f"the pool has {self.cfg.num_blocks}"
            )

    def cancel(self, req_id: int) -> None:
        """Takes effect at the next `plan`."""
        if req_id in self.seqs and self.seqs[req_id].finish_reason is None:
            self._cancel.add(req_id)

    def fork(self, req_id: int, new_req_id: int, seed: int | None = None) -> Seq:
        """A running, decoding request splits: the child shares every committed block and
        continues from the same tokens with its own seed and the parent's remaining budget.
        The first write into the shared tail block copies it (copy-on-write)."""
        parent = self.seqs[req_id]
        if parent not in self.running or parent.prefilling:
            raise ValueError("only a running request past its prefill can fork")
        if new_req_id in self.seqs:
            raise ValueError(f"duplicate request id {new_req_id}")
        p = parent.req
        req = Request(
            new_req_id, p.prompt, p.max_new_tokens, p.temperature, p.top_p, p.top_k,
            seed, p.eos_ids, p.ignore_eos, p.forced,
        )
        child = Seq(req, list(parent.tokens), prefilling=False, generated=list(parent.generated))
        child.admitted_once = True
        child.inherited_tokens = parent.state.committed()
        child.max_committed = child.inherited_tokens
        child.t_submit, child.t_admit, child.t_first = (
            parent.t_submit, parent.t_admit, parent.t_first,
        )
        child.state = self.alloc.fork(parent.state, new_req_id)
        self.seqs[new_req_id] = child
        self.running.append(child)
        return child

    def has_work(self) -> bool:
        return bool(self.waiting or self.running or self._cancel)

    def live_tables(self) -> list[list[int]]:
        return [s.state.table for s in self.running]

    # planning
    def plan(self, now: float = 0.0) -> StepPlan:
        if self.k:
            raise ValueError("with spec_k >= 1 use plan_spec and commit_spec")
        self._plan_rows(now)
        order = {s.seq_id: i for i, s in enumerate(self.running)}
        segs = sorted(self._segs.values(), key=lambda g: (g.kind != "decode", order[g.seq_id]))
        live = {s.seq_id for s in segs}
        copies = tuple(c for sid, c, _ in self._copies if sid in live)
        return StepPlan("target", tuple(segs), copies)

    def plan_spec(self, now: float = 0.0) -> SpecPlan:
        """One speculative iteration: a `SpecRow` per decoding sequence, prefill chunks for
        both KV spaces, and each space's block copies."""
        if not self.k:
            raise ValueError("plan_spec needs spec_k >= 1")
        self._plan_rows(now)
        order = {s.seq_id: i for i, s in enumerate(self.running)}
        prefill = tuple(sorted(self._segs.values(), key=lambda g: order[g.seq_id]))
        rows = tuple(sorted(self._spec.values(), key=lambda r: order[r.seq_id]))
        live = {s.seq_id for s in prefill} | {r.seq_id for r in rows}
        tcopies: list[Copy] = []
        dcopies: list[Copy] = []
        for sid, c, n_draft in self._copies:
            if sid in live:
                tcopies.append(c)
                if n_draft > 0:
                    dcopies.append((c[0], c[1], n_draft))
        mirror = tuple(replace(s, sample="none", u=()) for s in prefill)
        return SpecPlan(
            self.k,
            self.bs,
            rows,
            StepPlan("target", prefill, tuple(tcopies)),
            StepPlan("draft", mirror, tuple(dcopies)),
        )

    def plan_ahead(self, prev: StepPlan) -> StepPlan | None:
        """Plan the step after `prev` before `prev` is committed (lookahead decode), or None if
        that could change what the scheduler would do. Allowed only when `prev` is one decode
        row for every running sequence and nothing else can happen at the next plan: no
        waiting request (admission), no pending cancel, no teacher forcing, no sequence whose
        `prev` row is its last token, no block copy, and every next row's block available
        without preemption. Each row's input token is `PENDING`; the runner takes it from
        `prev`'s sampled token. A sequence that stops at an EOS sampled in `prev` still has its
        row in this plan: the row writes a slot of the sequence's own private tail, and commit
        drops it."""
        if self.k or self.waiting or self._cancel or prev.copies or prev.space != "target":
            return None
        if len(prev.segments) != len(self.running):
            return None
        need = 0
        rows: list[tuple[Seq, int]] = []
        for seg in prev.segments:
            seq = self.seqs[seg.seq_id]
            st = seq.state
            if (seg.kind != "decode" or len(seg.tokens) != 1 or seg.sample != "last"
                    or seq.prefilling or seq.req.forced is not None or st is None
                    or st.len_t != seg.pos or len(seq.generated) + 1 >= seq.req.budget):
                return None  # fmt: skip
            end = seg.pos + 2
            fresh = max(0, blocks_for(end, self.bs) - len(st.table))
            if self.alloc.blocks_needed(st, end) != fresh:
                return None  # a shared or published block would need a copy
            need += fresh
            rows.append((seq, end))
        if need > self.alloc.available():
            return None
        segs = []
        for seq, end in rows:
            st = seq.state
            copies = self.alloc.prepare_write(st, end)
            assert copies == [], copies
            r = seq.req
            u = (rng.uniform(seq.seed, end, rng.STREAM_TOKEN),)
            table = tuple(st.table[: blocks_for(end, self.bs)])
            segs.append(Segment(seq.seq_id, "decode", end - 1, (PENDING,), table, "last",
                                r.temperature, r.top_p, r.top_k, u))  # fmt: skip
        return StepPlan("target", tuple(segs), (), follows=True)

    def _plan_rows(self, now: float) -> None:
        self._segs = {}
        self._spec = {}
        self._copies = []
        self._process_cancels(now)
        for seq in list(self.running):
            if seq.prefilling or seq not in self.running:
                continue
            st = seq.state
            if self._make_room(seq, st.len_t + 1 + self.k, now) is None:
                continue
            if self.k:
                self._add_spec_row(seq)
            else:
                self._add_segment(seq, "decode", st.len_t, st.len_t + 1)
        decode_rows = bool(self._segs or self._spec)
        self._admit(now)
        self._plan_prefill(
            self.cfg.prefill_tokens_per_step if decode_rows else self.cfg.prefill_tokens_idle, now
        )

    def _add_spec_row(self, seq: Seq) -> None:
        st = seq.state
        L = st.len_t
        if not L - 1 <= st.len_d <= L:
            raise AssertionError(f"seq {seq.seq_id}: draft length {st.len_d}, target {L}")
        r = seq.req
        forced = None
        if r.forced is not None:
            g = len(seq.generated)
            forced = tuple(r.forced[g : min(g + self.k + 1, r.budget)])
        self._spec[seq.seq_id] = SpecRow(
            seq.seq_id, L, tuple(seq.tokens[st.len_d : L + 1]),
            tuple(st.table[: blocks_for(L + self.k + 1, self.bs)]),
            r.temperature, r.top_p, r.top_k, seq.seed, forced,
        )

    def _prefill_end(self, seq: Seq) -> int:
        """Positions a prefill must cover. Under speculation a sequence that already has output
        leaves its pending token to the next verify step instead of sampling a new token."""
        if self.k and seq.generated:
            return len(seq.tokens) - 1
        return len(seq.tokens)

    def _process_cancels(self, now: float) -> None:
        for rid in sorted(self._cancel):
            seq = self.seqs[rid]
            if seq in self.running:
                self.running.remove(seq)
                self.alloc.release(seq.state)
            elif seq in self.waiting:
                self.waiting.remove(seq)
            seq.finish_reason = "cancelled"
            seq.t_finish = now
            self._finished_in_plan.append(Event(rid, None, "cancelled"))
        self._cancel.clear()

    def _add_segment(self, seq: Seq, kind: str, start: int, end: int) -> None:
        st = seq.state
        sample = "last" if end == len(seq.tokens) else "none"
        u = (rng.uniform(seq.seed, end, rng.STREAM_TOKEN),) if sample == "last" else ()
        r = seq.req
        self._segs[seq.seq_id] = Segment(
            seq.seq_id, kind, start, tuple(seq.tokens[start:end]),
            tuple(st.table[: blocks_for(end, self.bs)]), sample,
            r.temperature, r.top_p, r.top_k, u,
        )

    def _make_room(self, seq: Seq, end: int, now: float) -> list[Copy] | None:
        """Make positions up to `end` writable for `seq`, preempting from the most recently
        admitted end. None if `seq` itself was preempted or finished instead."""
        st = seq.state
        while (copies := self.alloc.prepare_write(st, end)) is None:
            victim = self.running[-1]
            if victim is seq:
                if len(self.running) == 1:
                    self._finish(seq, "length", now)
                else:
                    self._preempt(seq)
                return None
            self._preempt(victim)
        for c in copies:
            # the draft pool's copy stops at len_d (one slot short when the draft is behind)
            n_draft = c[2]
            if st.len_d is not None:
                n_draft = min(self.bs, st.len_d - st.table.index(c[1]) * self.bs)
            self._copies.append((seq.seq_id, c, n_draft))
        return copies

    def _preempt(self, seq: Seq) -> None:
        """Recompute preemption: drop every block (published ones stay cached), forget any rows
        planned for it this step, and requeue it at the front with prompt plus output."""
        if seq.seq_id in self._segs or seq.seq_id in self._spec:
            self.preempted_planned += 1
        self.alloc.release(seq.state)
        self.running.remove(seq)
        self._segs.pop(seq.seq_id, None)
        self._spec.pop(seq.seq_id, None)
        seq.state = None
        seq.prefilling = True
        seq.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(seq)

    def _pending_prefill_blocks(self) -> int:
        n = 0
        for s in self.running:
            if s.prefilling:
                n += self.alloc.blocks_needed(s.state, len(s.tokens) + 1 + self.k)
        return n

    def _admit(self, now: float) -> None:
        pending = self._pending_prefill_blocks()
        while self.waiting and len(self.running) < self.cfg.max_seqs:
            seq = self.waiting[0]
            n = len(seq.tokens)
            hits = self.index.lookup(self.root, seq.tokens, (n - 1) // self.bs)
            revived = sum(1 for b in hits if self.alloc.blocks[b].ref == 0)
            need = blocks_for(n + 1 + self.k, self.bs) - len(hits)
            free = self.alloc.available() - revived - pending
            if free < need + self.cfg.watermark:
                break
            self.waiting.popleft()
            seq.state = self.alloc.match(seq.seq_id, self.root, seq.tokens)
            matched = seq.state.len_t
            if self.k:
                seq.state.len_d = matched  # published blocks hold KV in every space
            seq.max_committed = max(seq.max_committed, matched)
            if not seq.admitted_once:
                seq.admitted_once = True
                seq.cached_tokens = matched
                seq.computed_tokens = n - matched
                seq.t_admit = now
            # under speculation a resumed sequence can find everything but its pending token
            # cached; it then speculates from the next plan without a prefill
            seq.prefilling = matched < self._prefill_end(seq)
            self.running.append(seq)
            if seq.prefilling:
                pending += need

    def _plan_prefill(self, budget: int, now: float) -> None:
        nseg = 0
        for seq in list(self.running):
            if budget <= 0 or nseg >= self.cfg.max_prefill_segments:
                break
            if not seq.prefilling or seq not in self.running:
                continue
            st = seq.state
            start = st.len_t
            target = self._prefill_end(seq)
            end = self._fit(st, start + min(budget, target - start))
            if end <= start:
                if seq is not self.running[0]:
                    continue
                end = start + min(budget, target - start)
                if self._make_room(seq, end, now) is None:
                    continue
            elif self._make_room(seq, end, now) is None:
                continue
            self._add_segment(seq, "prefill", start, end)
            budget -= end - start
            nseg += 1

    def _fit(self, st: SeqState, end: int) -> int:
        """Largest end <= `end` (a block boundary when shortened) that the pool can hold now."""
        avail = self.alloc.available()
        while end > st.len_t and self.alloc.blocks_needed(st, end) > avail:
            end = ((end - 1) // self.bs) * self.bs
        return end

    # commit
    def commit(self, plan: StepPlan, result: StepResult, now: float = 0.0) -> list[Event]:
        if self.k:
            raise ValueError("with spec_k >= 1 use plan_spec and commit_spec")
        self.steps += 1
        events = list(self._finished_in_plan)
        self._finished_in_plan = []
        for seg in plan.segments:
            self._commit_segment(seg, result, events, now)
        return events

    def commit_spec(self, sp: SpecPlan, res: SpecResult, now: float = 0.0) -> list[Event]:
        """Commit one speculative iteration: prefill chunks advance both spaces, and each
        speculating sequence appends its accepted drafts plus the next token."""
        self.steps += 1
        events = list(self._finished_in_plan)
        self._finished_in_plan = []
        for seg in sp.target.segments:
            self._commit_segment(seg, res.verify, events, now)
        for row in sp.spec:
            self._commit_spec_row(row, res, events, now)
        return events

    def _commit_segment(self, seg: Segment, result: StepResult, events: list[Event],
                        now: float) -> None:
        seq = self.seqs[seg.seq_id]
        if seq.finish_reason is not None or seq not in self.running:
            return
        st = seq.state
        st.len_t = seg.end
        if st.len_d is not None:
            st.len_d = seg.end  # the draft ran the same chunk in this iteration
        # Only rows actually run inside the old prefix are recomputation.
        seq.recomputed_tokens += max(0, min(seg.end, seq.max_committed) - seg.pos)
        seq.max_committed = max(seq.max_committed, st.committed())
        reason = None
        if seg.sample == "last":
            seq.prefilling = False
            if seq.t_first is None:
                seq.t_first = now
            _, reason = self._append(seq, (result.tokens[seg.seq_id][-1],), events)
        elif self.k and seg.kind == "prefill" and seg.end >= self._prefill_end(seq):
            seq.prefilling = False
        self.alloc.publish_committed(st, seq.tokens, self._publish_bound(seq, seg.end))
        if reason is not None:
            self._finish(seq, reason, now, emit=False)

    def _commit_spec_row(self, row: SpecRow, res: SpecResult, events: list[Event],
                         now: float) -> None:
        seq = self.seqs[row.seq_id]
        if seq.finish_reason is not None or seq not in self.running:
            return
        st = seq.state
        if st.len_t != row.pos:
            raise AssertionError(f"seq {row.seq_id}: planned at {row.pos}, now at {st.len_t}")
        if row.forced is not None:
            toks = row.forced  # the drafts were the recorded tokens, so their KV is right
        else:
            a, nxt = res.accepted[row.seq_id]
            toks = tuple(res.drafts[row.seq_id][:a]) + (nxt,)
        m, reason = self._append(seq, toks, events)
        # positions L .. L+m-1 hold x and the m-1 accepted drafts; the rest is tentative
        st.len_t = row.pos + m
        st.len_d = min(row.pos + m, row.pos + self.k)
        seq.max_committed = max(seq.max_committed, st.committed())
        self.alloc.publish_committed(st, seq.tokens, self._publish_bound(seq, row.pos + self.k + 1))
        if reason is not None:
            self._finish(seq, reason, now, emit=False)

    def _publish_bound(self, seq: Seq, written: int) -> int:
        """Blocks wholly below this many positions may be published: every one of their rows is
        committed in every KV space. Rows from there up to `written` (what the step wrote) are
        tentative and must stay private."""
        bound = seq.state.committed()
        if bound > written:
            raise AssertionError(f"seq {seq.seq_id}: committed {bound} past written {written}")
        return bound

    def _append(self, seq: Seq, toks: Sequence[int], events: list[Event]) -> tuple[int, str | None]:
        """Append output tokens until one finishes the request (teacher forcing replaces each by
        the recorded token). Returns how many were appended and the finish reason, if any."""
        r = seq.req
        for i, tok in enumerate(toks):
            if r.forced is not None:
                tok = r.forced[len(seq.generated)]
            seq.tokens.append(tok)
            seq.generated.append(tok)
            reason = None
            if r.forced is not None:
                if len(seq.generated) >= r.budget:
                    reason = "forced"
            elif tok in r.eos_ids and not r.ignore_eos:
                reason = "stop"
            elif len(seq.generated) >= r.max_new_tokens:
                reason = "length"
            events.append(Event(seq.seq_id, tok, reason))
            if reason is not None:
                return i + 1, reason
        return len(toks), None

    def _finish(self, seq: Seq, reason: str, now: float, emit: bool = True) -> None:
        if seq in self.running:
            self.running.remove(seq)
            self.alloc.release(seq.state)
        seq.finish_reason = reason
        seq.t_finish = now
        self._segs.pop(seq.seq_id, None)
        self._spec.pop(seq.seq_id, None)
        if emit:
            self._finished_in_plan.append(Event(seq.seq_id, None, reason))
