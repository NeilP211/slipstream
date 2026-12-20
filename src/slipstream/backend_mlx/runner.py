"""MLXRunner: executes a `StepPlan` on the paged pool as one lazy graph and one eval.

Packing. The rows of all segments go into one flat batch, ordered by attention path:

- A  segments of one row (decode rows, and one-row prefill tails): one `TableGroup` with one
     query row per sequence, read by the block-table kernel.
- B  decode or verify segments of 2 or more rows: up to `kernel_max_q` rows per sequence go to
     the kernel with a per-sequence row count, longer ones to the batched gather.
- C  prefill segments of 2 or more rows: one `PrefillGroup` each.

With `attn_mode="gather"` paths A and B all use the batched gather (the ablation).

Sampled rows are numbered in plan order (segment by segment, row by row), whatever the packing
order is, so `StepResult.tokens[seq_id]` lines up with the segment's rows.

Speculation. A runner built with `keep_dists=True` returns the processed distributions of
its sampled rows (`RowDists`) whenever a row of the step has a temperature above 0. `accept`
applies the acceptance rule to one iteration: sampled sequences go through
`sampling.spec_accept` on the target rows of the verify step and the draft row of each draft
step; greedy sequences compare the argmax of the verify logits (the tokens the verify step
returned) with the drafts, so no distribution is computed for them at all.

Lookahead. `launch` builds a step and starts it with `mx.async_eval` (the outputs and the pool
arrays, as `execute` evaluates them) and returns a handle; `finish` reads the handle's tokens.
A `follows` plan (`Scheduler.plan_ahead`) takes its rows' input tokens from the previous
handle's unread token array, so the step can be built and queued before the previous step's
tokens reach the host.

Fused speculation. `spec_iteration` builds the rest of a speculative iteration (the remaining
draft steps on the draft runner, the verify step on this runner, the acceptance rule) as one
lazy graph and evaluates it once, together with both pools. Rows whose input token is a draft
token not yet sampled carry `PENDING` and are fed in graph through `pack(..., feed=...)`.

The kernels do no bounds checks and duplicate scatter slots have no defined order, so `execute`
validates every plan first: a table that does not cover its segment, a block outside the pool,
two segments of one sequence, or two rows landing on one slot raise `ValueError` before
anything is written.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx

from slipstream.backend_mlx import sampling
from slipstream.backend_mlx.attention import default_kernel_max_q
from slipstream.backend_mlx.kvpool import KVPool, default_pool_dtype
from slipstream.backend_mlx.model import Model, PrefillGroup, TableGroup
from slipstream.core import tuning
from slipstream.core.plan import (
    PENDING,
    AcceptRequest,
    AcceptResult,
    AcceptRow,
    KVGeometry,
    Segment,
    StepPlan,
    StepResult,
    blocks_for,
)

AttnMode = Literal["kernel", "gather"]
Feed = tuple[mx.array, dict[int, Sequence[int]]]


@dataclass(slots=True)
class Packed:
    """A plan turned into the arrays of one step."""

    tokens: mx.array  # [N] int32
    pos: mx.array  # [N] int32
    slots: mx.array  # [N] int32
    groups: list[TableGroup | PrefillGroup]
    logit_rows: mx.array | None  # [R] int32 flat rows, in plan order
    sampled: list[tuple[int, int]]  # (seq_id, position) of each sampled row, in plan order
    counts: list[tuple[int, int]]  # (seq_id, sampled rows) per sampling segment, in plan order
    temperature: list[float]
    top_k: list[int]
    top_p: list[float]
    u: list[float]


@dataclass(slots=True)
class Pending:
    """A launched step: its packing, its lazy outputs and its build time."""

    packed: Packed
    tok: mx.array | None
    probs: mx.array | None
    t_build_s: float


@dataclass(slots=True)
class RowDists:
    """Processed distributions of a step's sampled rows: `probs` is an evaluated float32
    [R, V] array in plan order and `rows[seq_id]` is `(first row, row count)` of a sequence.
    Rows of greedy segments hold the unfiltered softmax at T = 1 and are not used."""

    probs: mx.array
    rows: dict[int, tuple[int, int]]


class MLXRunner:
    def __init__(
        self,
        model: Model,
        num_blocks: int,
        block_size: int = 16,
        *,
        pool_dtype: mx.Dtype | None = None,
        attn_mode: AttnMode = "kernel",
        kernel_max_q: int | None = None,
        span: int = tuning.KERNEL_SPAN,
        tg_scores: int = tuning.KERNEL_TG_SCORES,
        tg_wsum: int = tuning.KERNEL_TG_WSUM,
        space: Literal["target", "draft"] = "target",
        keep_dists: bool = False,
    ):
        if attn_mode not in ("kernel", "gather"):
            raise ValueError(f"attn_mode must be kernel or gather, got {attn_mode!r}")
        c = model.cfg
        dtype = pool_dtype if pool_dtype is not None else default_pool_dtype(model.dtype)
        self.model = model
        self.pool = KVPool(c.n_layers, c.n_kv_heads, c.head_dim, num_blocks, block_size, dtype)
        self.block_size = block_size
        self.attn_mode = attn_mode
        if kernel_max_q is None:
            kernel_max_q = default_kernel_max_q(dtype)
        self.kernel_max_q = kernel_max_q
        if self.kernel_max_q < 1:
            raise ValueError("kernel_max_q must be at least 1")
        self.span = span
        self.tg_scores = tg_scores
        self.tg_wsum = tg_wsum
        self.space = space
        self.keep_dists = keep_dists
        self.geometry = KVGeometry(c.n_layers, c.n_kv_heads, c.head_dim, dtype.size, c.vocab_size)

    # packing

    def _check(self, plan: StepPlan) -> None:
        if plan.space != self.space:
            raise ValueError(f"plan for the {plan.space} space sent to the {self.space} runner")
        bs, nb = self.block_size, self.pool.num_blocks
        seen: set[int] = set()
        for s in plan.segments:
            n = len(s.tokens)
            if n == 0 or s.pos < 0:
                raise ValueError(f"seq {s.seq_id}: empty segment or negative position")
            if s.seq_id in seen:
                raise ValueError(f"seq {s.seq_id}: two segments in one step")
            seen.add(s.seq_id)
            need = blocks_for(s.end, bs)
            if len(s.table) < need:
                raise ValueError(f"seq {s.seq_id}: table of {len(s.table)} blocks, needs {need}")
            used = s.table[:need]
            if min(used) < 0 or max(used) >= nb:
                raise ValueError(f"seq {s.seq_id}: block outside the pool of {nb}")
            if s.sample not in ("none", "last", "all"):
                raise ValueError(f"seq {s.seq_id}: unknown sample mode {s.sample!r}")
            if s.sample != "none":
                if s.temperature < 0 or s.top_k < 0 or not 0.0 < s.top_p <= 1.0:
                    raise ValueError(f"seq {s.seq_id}: bad sampling parameters")
                rows = 1 if s.sample == "last" else n
                if s.temperature > 0 and len(s.u) != rows:
                    raise ValueError(f"seq {s.seq_id}: {rows} sampled rows but {len(s.u)} uniforms")

    def _table_group(self, segs: list[Segment], gather: bool) -> TableGroup:
        bs = self.block_size
        need = [blocks_for(s.end, bs) for s in segs]
        cmax = max(need)
        table = [list(s.table[:c]) + [0] * (cmax - c) for s, c in zip(segs, need, strict=True)]
        qlens = [len(s.tokens) for s in segs]
        qn = max(qlens)
        pad = unpad = None
        if min(qlens) != qn:
            pad_py, unpad_py, off = [], [], 0
            for b, n in enumerate(qlens):
                pad_py.append([off + min(i, n - 1) for i in range(qn)])
                unpad_py.extend(b * qn + i for i in range(n))
                off += n
            pad, unpad = mx.array(pad_py, dtype=mx.int32), mx.array(unpad_py, dtype=mx.int32)
        return TableGroup(
            rows=sum(qlens),
            qn=qn,
            table=mx.array(table, dtype=mx.int32),
            lens=mx.array([s.end for s in segs], dtype=mx.int32),
            qlens=mx.array(qlens, dtype=mx.int32),
            gather=gather,
            pad=pad,
            unpad=unpad,
        )

    def pack(
        self, plan: StepPlan, prev: Pending | None = None, feed: Feed | None = None
    ) -> Packed:
        """`feed = (src, where)`: rows whose token is `PENDING` take, in row order,
        `src[i]` for the indices `i` in `where[seq_id]` (src is a lazy int32 array)."""
        self._check(plan)
        bs = self.block_size
        use_kernel = self.attn_mode == "kernel"
        single: list[Segment] = []
        multi_kernel: list[Segment] = []
        multi_gather: list[Segment] = []
        prefill: list[Segment] = []
        for s in plan.segments:
            n = len(s.tokens)
            if n == 1:
                single.append(s)
            elif s.kind == "prefill":
                prefill.append(s)
            elif use_kernel and n <= self.kernel_max_q:
                multi_kernel.append(s)
            else:
                multi_gather.append(s)
        groups: list[TableGroup | PrefillGroup] = []
        order: list[Segment] = []
        for segs, gather in (
            (single, not use_kernel),
            (multi_kernel, False),
            (multi_gather, True),
        ):
            if segs:
                groups.append(self._table_group(segs, gather))
                order.extend(segs)
        for s in prefill:
            table = mx.array(s.table[: blocks_for(s.end, bs)], dtype=mx.int32)
            groups.append(PrefillGroup(rows=len(s.tokens), table=table, start=s.pos))
            order.append(s)

        tokens: list[int] = []
        pos: list[int] = []
        slots: list[int] = []
        first_row: dict[int, int] = {}
        for s in order:
            first_row[s.seq_id] = len(tokens)
            tokens.extend(s.tokens)
            pos.extend(range(s.pos, s.end))
            slots.extend(s.slots(bs))
        if len(set(slots)) != len(slots):
            raise ValueError("two rows of one step map to the same pool slot")

        rows: list[int] = []
        sampled: list[tuple[int, int]] = []
        counts: list[tuple[int, int]] = []
        temperature: list[float] = []
        top_k: list[int] = []
        top_p: list[float] = []
        u: list[float] = []
        for s in plan.segments:
            if s.sample == "none":
                continue
            n = len(s.tokens)
            local = [n - 1] if s.sample == "last" else list(range(n))
            base = first_row[s.seq_id]
            rows.extend(base + i for i in local)
            sampled.extend((s.seq_id, s.pos + i) for i in local)
            counts.append((s.seq_id, len(local)))
            temperature.extend([s.temperature] * len(local))
            top_k.extend([s.top_k] * len(local))
            top_p.extend([s.top_p] * len(local))
            u.extend(s.u if s.temperature > 0 else [0.0] * len(local))
        if plan.follows:
            # each row's token is the previous step's sampled token for the same sequence
            if prev is None or prev.tok is None:
                raise ValueError("a follows plan needs the handle of the step before it")
            prev_row = {}
            for i, (seq_id, n) in enumerate(prev.packed.counts):
                if n != 1:
                    raise ValueError("the step before a follows plan must sample one row per seq")
                prev_row[seq_id] = i
            missing = [s.seq_id for s in order if s.seq_id not in prev_row]
            if missing or any(len(s.tokens) != 1 for s in order):
                raise ValueError(f"follows plan rows without a previous token: {missing}")
            idx = mx.array([prev_row[s.seq_id] for s in order], dtype=mx.int32)
            tok_in = mx.take(prev.tok, idx).astype(mx.int32)
        elif feed is not None:
            src, where = feed
            n = len(tokens)
            sel: list[int] = []
            for s in order:
                it = iter(where.get(s.seq_id, ()))
                for t in s.tokens:
                    i = next(it, None) if t == PENDING else len(sel)
                    if i is None:
                        raise ValueError(f"seq {s.seq_id}: a PENDING row with nothing to feed it")
                    sel.append(n + i if t == PENDING else i)
            host = mx.array([0 if t == PENDING else t for t in tokens], dtype=mx.int32)
            tok_in = mx.take(mx.concatenate([host, src.astype(mx.int32)]), mx.array(sel, mx.int32))
        else:
            if PENDING in tokens:
                raise ValueError("PENDING input token without follows or feed")
            tok_in = mx.array(tokens, dtype=mx.int32)
        return Packed(
            tokens=tok_in,
            pos=mx.array(pos, dtype=mx.int32),
            slots=mx.array(slots, dtype=mx.int32),
            groups=groups,
            logit_rows=mx.array(rows, dtype=mx.int32) if rows else None,
            sampled=sampled,
            counts=counts,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            u=u,
        )

    def _forward(
        self, plan: StepPlan, prev: Pending | None = None, feed: Feed | None = None
    ) -> tuple[Packed, mx.array | None]:
        self.pool.copy_blocks(plan.copies)
        p = self.pack(plan, prev, feed)
        logits = self.model.step(
            p.tokens, p.pos, p.slots, self.pool, p.groups, p.logit_rows,
            span=self.span, tg_scores=self.tg_scores, tg_wsum=self.tg_wsum,
        )  # fmt: skip
        return p, logits

    def _sample(self, p: Packed, logits: mx.array | None):
        tok = probs = None
        if logits is not None:
            want = self.keep_dists and any(t > 0 for t in p.temperature)
            tok, probs = sampling.sample(
                logits, p.temperature, p.top_k, p.top_p, p.u, want_probs=want
            )
        return tok, probs

    def _result(self, p: Packed, flat: list[int], probs: mx.array | None, t_build: float,
                t_eval: float) -> StepResult:  # fmt: skip
        tokens: dict[int, tuple[int, ...]] = {}
        first: dict[int, tuple[int, int]] = {}
        i = 0
        for seq_id, n in p.counts:
            tokens[seq_id] = tuple(flat[i : i + n])
            first[seq_id] = (i, n)
            i += n
        dists = RowDists(probs, first) if probs is not None else None
        return StepResult(tokens, dists, t_build, t_eval)

    # running

    def execute(self, plan: StepPlan) -> StepResult:
        """Write the plan's rows into the pool and sample its sampled rows. One eval."""
        t0 = time.perf_counter()
        if not plan.segments:
            self.pool.copy_blocks(plan.copies)
            return StepResult({}, None, time.perf_counter() - t0, 0.0)
        p, logits = self._forward(plan)
        tok, probs = self._sample(p, logits)
        outputs = [a for a in (tok, probs) if a is not None]
        t1 = time.perf_counter()
        mx.eval(*outputs, *self.pool.arrays())
        flat = tok.tolist() if tok is not None else []
        del logits, outputs
        res = self._result(p, flat, probs, t1 - t0, 0.0)
        res.t_eval_s = time.perf_counter() - t1
        return res

    def launch(self, plan: StepPlan, prev: Pending | None = None) -> Pending:
        """Build the step and start it without waiting (`mx.async_eval` of the outputs and the
        pool arrays). `prev` is the handle of the step before, needed by a `follows` plan."""
        if not plan.segments:
            raise ValueError("launch needs a plan with rows")
        t0 = time.perf_counter()
        p, logits = self._forward(plan, prev)
        tok, probs = self._sample(p, logits)
        outputs = [a for a in (tok, probs) if a is not None]
        mx.async_eval(*outputs, *self.pool.arrays())
        return Pending(p, tok, probs, time.perf_counter() - t0)

    def finish(self, h: Pending) -> StepResult:
        """Wait for a launched step and read its tokens."""
        t1 = time.perf_counter()
        flat = h.tok.tolist() if h.tok is not None else []
        res = self._result(h.packed, flat, h.probs, h.t_build_s, 0.0)
        res.t_eval_s = time.perf_counter() - t1
        return res

    # speculation

    def spec_dists(
        self, verify: StepResult, drafts: list[StepResult], rows: Sequence[AcceptRow]
    ) -> tuple[mx.array, mx.array]:
        """`p` [B, K+1, V] from the verify step and `q` [B, K, V] from the draft steps for
        the sampled sequences `rows`. `q_j` is the last sampled row of draft step `j` for the
        sequence (its only sampled row; the step may hold other segments, so rows are found by
        sequence id)."""
        k = len(drafts)
        vd: RowDists = verify.dists
        idx = []
        for r in rows:
            start, n = vd.rows[r.seq_id]
            if n != k + 1 or len(r.drafts) != k:
                raise ValueError(f"seq {r.seq_id}: {n} verify rows for {len(r.drafts)} drafts")
            idx.extend(range(start, start + n))
        v = vd.probs.shape[-1]
        p = vd.probs[mx.array(idx, dtype=mx.int32)].reshape(len(rows), k + 1, v)
        q = []
        for step in drafts:
            dd: RowDists = step.dists
            last = [sum(dd.rows[r.seq_id]) - 1 for r in rows]
            q.append(dd.probs[mx.array(last, dtype=mx.int32)])
        return p, mx.stack(q, axis=1)

    def accept(
        self, verify: StepResult, drafts: list[StepResult], req: AcceptRequest
    ) -> AcceptResult:
        """Accepted draft count and next token per sequence of one speculative iteration.
        `verify` is this (target) runner's step over `[x, d_1 .. d_K]`, `drafts` the K draft
        steps of the draft runner."""
        out: dict[int, tuple[int, int]] = {}
        hot: list[AcceptRow] = []
        for row in req.rows:
            if not row.greedy:
                hot.append(row)
                continue
            top = verify.tokens[row.seq_id]  # argmax of the logits of each verify row
            if len(top) != len(row.drafts) + 1:
                raise ValueError(f"seq {row.seq_id}: {len(top)} verify rows")
            a = 0
            while a < len(row.drafts) and top[a] == row.drafts[a]:
                a += 1
            out[row.seq_id] = (a, top[a])
        if hot:
            p, q = self.spec_dists(verify, drafts, hot)
            a_arr, tok = sampling.spec_accept(
                p, q,
                mx.array([r.drafts for r in hot], dtype=mx.int32),
                mx.array([r.u_accept for r in hot], dtype=mx.float32),
                mx.array([r.u_residual for r in hot], dtype=mx.float32),
            )  # fmt: skip
            mx.eval(a_arr, tok)
            for row, a, t in zip(hot, a_arr.tolist(), tok.tolist(), strict=True):
                out[row.seq_id] = (a, t)
        return AcceptResult(out)

    @staticmethod
    def _last_rows(p: Packed) -> dict[int, int]:
        """Index of each sequence's last sampled row in the step's token array."""
        out, i = {}, 0
        for seq_id, n in p.counts:
            out[seq_id] = i + n - 1
            i += n
        return out

    def spec_iteration(
        self,
        draft: MLXRunner,
        plans: list[StepPlan],
        verify: StepPlan,
        rows: Sequence[AcceptRow],
        pre: Sequence[StepResult] = (),
    ) -> tuple[dict[int, tuple[int, ...]], StepResult, dict[int, tuple[int, int]],
               list[StepResult], float]:  # fmt: skip
        """The rest of a speculative iteration as one graph and one eval. `pre` are the draft
        steps already run (one eval each), `plans` the remaining draft steps (the first may
        carry host tokens, later ones one `PENDING` row per speculating sequence), `verify` the
        target step whose rows `[x, d_1 .. d_K]` carry `PENDING` for the drafts of `plans`,
        and `rows` the acceptance inputs of every speculating sequence (none forced).
        Returns `(drafts, verify result, accepted, draft step results, build plus eval s)`."""
        t0 = time.perf_counter()
        ids = [r.seq_id for r in rows]
        kp = len(pre)
        k = kp + len(plans)
        host = [pre[j].tokens[s][-1] for s in ids for j in range(kp)]  # drafts known already
        packs, toks, probs, last = [], [], [], []
        for j, plan in enumerate(plans):
            feed = (toks[-1], {s: (last[-1][s],) for s in ids}) if j else None
            p, logits = draft._forward(plan, feed=feed)
            tok, pr = draft._sample(p, logits)
            packs.append(p), toks.append(tok), probs.append(pr), last.append(self._last_rows(p))
        offs = [len(host)]
        for tok in toks[:-1]:
            offs.append(offs[-1] + tok.shape[0])
        fused = {s: [offs[j] + last[j][s] for j in range(len(plans))] for s in ids}
        didx = {s: [b * kp + j for j in range(kp)] + fused[s] for b, s in enumerate(ids)}
        parts = ([mx.array(host, dtype=mx.int32)] if host else []) + toks
        dall = mx.concatenate(parts) if len(parts) > 1 else parts[0]
        vp, vlogits = self._forward(verify, feed=(dall, fused))
        vtok, vprobs = self._sample(vp, vlogits)
        first, i = {}, 0
        for seq_id, n in vp.counts:
            first[seq_id] = i
            i += n
        outs: list[tuple[list[AcceptRow], mx.array, mx.array]] = []
        greedy = [r for r in rows if r.greedy]
        hot = [r for r in rows if not r.greedy]
        if greedy:
            d = mx.take(dall, mx.array([didx[r.seq_id] for r in greedy], mx.int32))
            top = mx.take(vtok, mx.array(
                [[first[r.seq_id] + i for i in range(k + 1)] for r in greedy], mx.int32))
            ok = (top[:, :k] == d).astype(mx.int32)
            a = mx.sum(mx.cumprod(ok, axis=1), axis=1).astype(mx.int32)
            outs.append((greedy, a, mx.take_along_axis(top, a[:, None], axis=1)[:, 0]))
        if hot:
            v = vprobs.shape[-1]
            pidx = [first[r.seq_id] + i for r in hot for i in range(k + 1)]
            p_ = vprobs[mx.array(pidx, mx.int32)].reshape(len(hot), k + 1, v)
            q = []
            for j in range(k):
                if j < kp:
                    dd: RowDists = pre[j].dists
                    src, idx = dd.probs, [sum(dd.rows[r.seq_id]) - 1 for r in hot]
                else:
                    src, idx = probs[j - kp], [last[j - kp][r.seq_id] for r in hot]
                q.append(src[mx.array(idx, mx.int32)])
            a, tok = sampling.spec_accept(
                p_, mx.stack(q, axis=1),
                mx.take(dall, mx.array([didx[r.seq_id] for r in hot], mx.int32)),
                mx.array([r.u_accept for r in hot], dtype=mx.float32),
                mx.array([r.u_residual for r in hot], dtype=mx.float32),
            )  # fmt: skip
            outs.append((hot, a, tok))
        t1 = time.perf_counter()
        flat_out = [x for _, a, t in outs for x in (a, t)]
        mx.eval(*toks, vtok, *flat_out, *draft.pool.arrays(), *self.pool.arrays())
        dflat = [t.tolist() for t in toks]
        steps = list(pre) + [
            draft._result(p, f, None, 0.0, 0.0) for p, f in zip(packs, dflat, strict=True)
        ]
        drafts = {
            s: tuple(host[b * kp : (b + 1) * kp])
            + tuple(dflat[j][last[j][s]] for j in range(len(plans)))
            for b, s in enumerate(ids)
        }
        vres = self._result(vp, vtok.tolist(), None, 0.0, 0.0)
        accepted = {}
        for group, a, t in outs:
            for r, ai, ti in zip(group, a.tolist(), t.tolist(), strict=True):
                accepted[r.seq_id] = (ai, ti)
        t2 = time.perf_counter()
        vres.t_build_s, vres.t_eval_s = t1 - t0, t2 - t1
        return drafts, vres, accepted, steps, t2 - t0

    def logits(self, plan: StepPlan) -> tuple[list[tuple[int, int]], mx.array | None]:
        """Run the step exactly as `execute` does (the pool is written), but return the
        evaluated float32 logits of the sampled rows and the (seq_id, position) of each row
        instead of sampling. For tests and oracles."""
        p, logits = self._forward(plan)
        outputs = [logits] if logits is not None else []
        mx.eval(*outputs, *self.pool.arrays())
        return p.sampled, logits
