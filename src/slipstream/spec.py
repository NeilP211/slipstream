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

No MLX import: the controller only builds plans and calls the `Runner` protocol, so the same
code drives the fake runners in simulation and the MLX runners.
"""

from __future__ import annotations

from slipstream.core import rng
from slipstream.core.plan import (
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


class SpecController:
    def __init__(self, target: SpecRunner, draft: Runner):
        self.target = target
        self.draft = draft
        self.iterations = 0
        self.rows = 0  # speculating sequence iterations
        self.catch_up = 0  # first draft steps with two rows
        self.proposed = 0  # drafts scored by the acceptance rule (forced rows excluded)
        self.accepted = 0

    def execute(self, sp: SpecPlan) -> SpecResult:
        k, bs = sp.k, sp.block_size
        drafted: dict[int, list[int]] = {r.seq_id: [] for r in sp.spec}
        steps: list[StepResult] = []
        t = 0.0
        for j in range(k):
            segs = list(sp.draft.segments) if j == 0 else []
            for r in sp.spec:
                if j == 0:
                    toks = r.lead
                    pos = r.pos - len(r.lead) + 1
                else:
                    toks = (drafted[r.seq_id][-1],)
                    pos = r.pos + j
                if r.forced is not None:
                    sample, u = "none", ()
                else:
                    sample, u = "last", (rng.uniform(r.seed, r.pos + j + 1, rng.STREAM_DRAFT),)
                end = pos + len(toks)
                segs.append(Segment(
                    r.seq_id, "decode", pos, toks, r.table[: blocks_for(end, bs)], sample,
                    r.temperature, r.top_p, r.top_k, u,
                ))
            plan = StepPlan("draft", tuple(segs), sp.draft.copies if j == 0 else ())
            res = self.draft.execute(plan) if segs else StepResult({})
            t += res.t_build_s + res.t_eval_s
            steps.append(res)
            for r in sp.spec:
                if r.forced is not None:
                    drafted[r.seq_id].append(_forced_draft(r, j))
                else:
                    drafted[r.seq_id].append(res.tokens[r.seq_id][-1])

        verify: list[Segment] = []
        rows: list[AcceptRow] = []
        for r in sp.spec:
            d = tuple(drafted[r.seq_id])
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
        vres = self.target.execute(plan) if plan.segments else StepResult({})
        t += vres.t_build_s + vres.t_eval_s
        accepted = {}
        if rows:
            accepted = self.target.accept(vres, steps, AcceptRequest(tuple(rows))).accepted

        self.iterations += 1
        self.rows += len(sp.spec)
        self.catch_up += sum(len(r.lead) == 2 for r in sp.spec)
        self.proposed += k * len(rows)
        self.accepted += sum(min(a, k) for a, _ in accepted.values())
        return SpecResult(vres, {s: tuple(d) for s, d in drafted.items()}, accepted, steps, t)
