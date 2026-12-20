"""SpecController: the draft phase, the verify step and the acceptance rule of one iteration.

The scheduler's `plan_spec` decides which sequences speculate and which chunks prefill; this
module turns that `SpecPlan` into runner steps (section 4.8 of the design). For a sequence with
pending token `x` at position `L`:

1. Draft phase, `K` steps on the draft runner, batched over every speculating sequence. Step 1
   feeds `x` (preceded by the token at `L - 1` when the draft is one behind after a fully
   accepted iteration, a two-row segment) and samples `d_1`; step `j` feeds `d_{j-1}` and
   samples `d_j`. Draft token `d_j` occupies position `L + j` and uses the uniform
   `(seed, L + j, stream 1)`. The prefill chunks of the iteration run in step 1 as well, so the
   two KV spaces stay in lockstep.
2. Verify, one target step: rows `[x, d_1 .. d_K]` at positions `L .. L + K` (all sampled,
   giving `p_1 .. p_{K+1}`), plus the target's prefill chunks.
3. Accept, on the target runner: `d_i` is accepted iff `u_i * q_i(d_i) < p_i(d_i)` with
   `u_i = (seed, L + i, stream 2)`; the token after `a` accepts is drawn from
   `norm(max(p_{a+1} - q_{a+1}, 0))` with `(seed, L + a + 1, stream 3)`. Greedy rows use the
   argmax rule.

Under teacher forcing the drafts are the recorded tokens, so every verify row holds the KV of
a token that will be committed; the scheduler commits the recorded tokens.

Fused graphs (`graph="full"` or `"tail"`, target runner with `spec_iteration`): the controller
builds the remaining draft plans and the verify plan up front, with `PENDING` input tokens
wherever a row feeds a draft token that is not sampled yet, and the runner builds that part of
the iteration, acceptance included, as one lazy graph with one eval. `"full"` fuses all K draft
steps, which writes the draft pool K times inside one eval; `"tail"` runs the first K - 1 draft
steps one by one first, so each pool is written once per eval. Iterations with teacher-forced
rows, or without speculating rows, take the step-by-step path.

No MLX import: the controller only builds plans and calls the `Runner` protocol, so the same
code drives the fake runners in simulation and the MLX runners.
"""

from __future__ import annotations

from slipstream.core import rng
from slipstream.core.plan import (
    PENDING,
    AcceptRequest,
    AcceptRow,
    Runner,
    Segment,
    SpecPlan,
    SpecResult,
    SpecRow,
    SpecRunner,
    StepPlan,
    StepResult,
    blocks_for,
)


def _forced_draft(row: SpecRow, j: int) -> int:
    # past the end of the recorded output the rows are never committed; repeat the last token
    return row.forced[j] if j < len(row.forced) else row.forced[-1]


GRAPH_MODES = ("steps", "tail", "full")


class SpecController:
    """`graph` chooses how an iteration is evaluated: `"steps"` (K draft evals, one verify
    eval, one accept eval), `"full"` (the whole iteration as one graph and one eval) or
    `"tail"` (the first K - 1 draft steps one by one, then the last draft step, the verify
    step and the acceptance rule as one graph and one eval)."""

    def __init__(self, target: SpecRunner, draft: Runner, graph: str = "steps"):
        if graph not in GRAPH_MODES:
            raise ValueError(f"graph must be one of {GRAPH_MODES}, got {graph!r}")
        self.target = target
        self.draft = draft
        self.graph = graph
        self.iterations = 0
        self.rows = 0  # speculating sequence iterations
        self.catch_up = 0  # first draft steps with two rows
        self.proposed = 0  # drafts scored by the acceptance rule (forced rows excluded)
        self.accepted = 0
        self.one_graph_iterations = 0  # iterations that ended in one fused graph

    @staticmethod
    def _draft_segment(r: SpecRow, j: int, toks: tuple[int, ...], bs: int) -> Segment:
        pos = r.pos - len(r.lead) + 1 if j == 0 else r.pos + j
        if r.forced is not None:
            sample, u = "none", ()
        else:
            sample, u = "last", (rng.uniform(r.seed, r.pos + j + 1, rng.STREAM_DRAFT),)
        end = pos + len(toks)
        return Segment(
            r.seq_id, "decode", pos, toks, r.table[: blocks_for(end, bs)], sample,
            r.temperature, r.top_p, r.top_k, u,
        )  # fmt: skip

    def _draft_plan(self, sp: SpecPlan, j: int, toks: dict[int, tuple[int, ...]]) -> StepPlan:
        segs = tuple(self._draft_segment(r, j, toks[r.seq_id], sp.block_size) for r in sp.spec)
        if j == 0:
            return StepPlan("draft", tuple(sp.draft.segments) + segs, sp.draft.copies)
        return StepPlan("draft", segs)

    @staticmethod
    def _verify_plan(sp: SpecPlan, drafted: dict[int, tuple[int, ...]]):
        k, bs = sp.k, sp.block_size
        verify: list[Segment] = []
        rows: list[AcceptRow] = []
        for r in sp.spec:
            d = drafted[r.seq_id]
            if r.forced is not None:
                sample, u = "none", ()
            else:
                sample = "all"
                # row i is sampled from p_{i+1} only if it is the row after i accepts
                u = tuple(rng.uniform(r.seed, r.pos + i + 1, rng.STREAM_RESIDUAL)
                          for i in range(k + 1))
                rows.append(AcceptRow(
                    r.seq_id, d,
                    tuple(rng.uniform(r.seed, r.pos + i + 1, rng.STREAM_ACCEPT) for i in range(k)),
                    u, r.greedy,
                ))
            verify.append(Segment(
                r.seq_id, "verify", r.pos, (r.lead[-1],) + d,
                r.table[: blocks_for(r.pos + k + 1, bs)], sample,
                r.temperature, r.top_p, r.top_k, u if r.temperature > 0 else (),
            ))
        plan = StepPlan("target", tuple(verify) + sp.target.segments, sp.target.copies)
        return plan, rows

    def execute(self, sp: SpecPlan) -> SpecResult:
        if (self.graph != "steps" and sp.spec and all(r.forced is None for r in sp.spec)
                and hasattr(self.target, "spec_iteration")):  # fmt: skip
            res = self._execute_fused(sp, sp.k - 1 if self.graph == "tail" else 0)
        else:
            res = self._execute_steps(sp)
        self.iterations += 1
        self.rows += len(sp.spec)
        self.catch_up += sum(len(r.lead) == 2 for r in sp.spec)
        self.proposed += sp.k * sum(r.forced is None for r in sp.spec)
        self.accepted += sum(min(a, sp.k) for a, _ in res.accepted.values())
        return res

    def _draft_steps(self, sp: SpecPlan, n: int, drafted: dict[int, list[int]],
                     steps: list[StepResult]) -> float:  # fmt: skip
        """Run draft steps 0 .. n-1, one eval each; append their drafts and results."""
        t = 0.0
        for j in range(n):
            toks = {r.seq_id: r.lead if j == 0 else (drafted[r.seq_id][-1],) for r in sp.spec}
            plan = self._draft_plan(sp, j, toks)
            res = self.draft.execute(plan) if plan.segments else StepResult({})
            t += res.t_build_s + res.t_eval_s
            steps.append(res)
            for r in sp.spec:
                if r.forced is not None:
                    drafted[r.seq_id].append(_forced_draft(r, j))
                else:
                    drafted[r.seq_id].append(res.tokens[r.seq_id][-1])
        return t

    def _execute_fused(self, sp: SpecPlan, n_pre: int) -> SpecResult:
        """Draft steps 0 .. n_pre-1 one by one, the rest of the iteration as one graph."""
        k = sp.k
        drafted: dict[int, list[int]] = {r.seq_id: [] for r in sp.spec}
        pre: list[StepResult] = []
        t = self._draft_steps(sp, n_pre, drafted, pre)
        plans = []
        for j in range(n_pre, k):
            if j == 0:
                toks = {r.seq_id: r.lead for r in sp.spec}
            elif j == n_pre:
                toks = {s: (d[-1],) for s, d in drafted.items()}
            else:
                toks = {r.seq_id: (PENDING,) for r in sp.spec}
            plans.append(self._draft_plan(sp, j, toks))
        pend = {s: tuple(d) + (PENDING,) * (k - n_pre) for s, d in drafted.items()}
        plan, rows = self._verify_plan(sp, pend)
        out = self.target.spec_iteration(self.draft, plans, plan, rows, pre)
        drafts, vres, accepted, steps, t_fused = out
        self.one_graph_iterations += 1
        return SpecResult(vres, drafts, accepted, steps, t + t_fused)

    def _execute_steps(self, sp: SpecPlan) -> SpecResult:
        drafted: dict[int, list[int]] = {r.seq_id: [] for r in sp.spec}
        steps: list[StepResult] = []
        t = self._draft_steps(sp, sp.k, drafted, steps)
        plan, rows = self._verify_plan(sp, {s: tuple(d) for s, d in drafted.items()})
        vres = self.target.execute(plan) if plan.segments else StepResult({})
        t += vres.t_build_s + vres.t_eval_s
        accepted = {}
        if rows:
            accepted = self.target.accept(vres, steps, AcceptRequest(tuple(rows))).accepted
        return SpecResult(vres, {s: tuple(d) for s, d in drafted.items()}, accepted, steps, t)
