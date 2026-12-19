"""Helpers for the engine oracles O3 and O4: a runner wrapper that keeps the logits of every
sampled row, the contiguous references they are judged against, and the shared gate.

Comparison rule (section "Correctness" of the design, same as O2): both sides are teacher
forced with the same tokens, so one divergence cannot cascade; at every compared position the
max abs logit difference must be <= 1e-3 (float32), and the argmax must agree wherever the
reference top-2 margin is at least tau = 2e-3. Near-ties are counted, never hidden.
"""

import random
from collections import defaultdict
from dataclasses import dataclass, field, replace

import mlx.core as mx
import numpy as np
from mhelpers import need_model
from runner_helpers import contiguous_logits, fp32_draft, fp32_model, top2_margin

from slipstream import fetch
from slipstream.backend_mlx.loader import LoadedModel, build_engine
from slipstream.backend_mlx.runner import MLXRunner
from slipstream.core.plan import StepPlan, StepResult
from slipstream.core.scheduler import Request
from slipstream.engine import Engine
from slipstream.tokenizer import Tokenizer

GATE, TAU = 1e-3, 2e-3


class LogitsTap:
    """Wraps an `MLXRunner` for greedy, teacher-forced oracles. Each plan runs through
    `MLXRunner.logits` (the same graph `execute` builds); the float32 logits of every sampled
    row are kept by (seq_id, position) and their argmax is returned as the step's tokens. Also
    counts block copies, prefill chunks per sequence, the widest plan and mixed plans."""

    def __init__(self, runner: MLXRunner):
        self.runner = runner
        self.geometry = runner.geometry
        self.rows: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
        self.copies = 0
        self.prefill_chunks: dict[int, int] = defaultdict(int)
        self.max_segments = 0
        self.mixed_steps = 0  # plans holding both decode rows and prefill chunks

    def execute(self, plan: StepPlan) -> StepResult:
        self.copies += len(plan.copies)
        self.max_segments = max(self.max_segments, len(plan.segments))
        kinds = {s.kind for s in plan.segments}
        self.mixed_steps += {"decode", "prefill"} <= kinds
        for s in plan.segments:
            assert s.temperature == 0, "LogitsTap is greedy only"
            if s.kind == "prefill":
                self.prefill_chunks[s.seq_id] += 1
        sampled, logits = self.runner.logits(plan)
        tokens: dict[int, tuple[int, ...]] = {}
        if logits is not None:
            arr = np.array(logits)
            for (sid, pos), row in zip(sampled, arr, strict=True):
                self.rows[(sid, pos)].append(row)
                tokens[sid] = tokens.get(sid, ()) + (int(row.argmax()),)
        return StepResult(tokens, None, 0.0, 0.0)

    def logits_of(self, seq_id: int, positions: range) -> np.ndarray:
        out = []
        for p in positions:
            got = self.rows.get((seq_id, p), [])
            assert len(got) == 1, f"seq {seq_id} position {p} sampled {len(got)} times"
            out.append(got[0])
        return np.stack(out)


class SpecTap(LogitsTap):
    """`LogitsTap` for one runner of a speculative engine under teacher forcing. Forced verify
    rows and forced draft rows carry no sample (the scheduler commits the recorded tokens), so
    the tap runs them with a greedy sample on every row to get their logits, and returns only
    the tokens the plan asked for."""

    def execute(self, plan: StepPlan) -> StepResult:
        asked = {s.seq_id for s in plan.segments if s.sample != "none"}
        segs = tuple(
            replace(s, sample="all") if s.sample == "none" and s.kind != "prefill" else s
            for s in plan.segments
        )
        res = super().execute(StepPlan(plan.space, segs, plan.copies))
        return StepResult({sid: t for sid, t in res.tokens.items() if sid in asked})

    def accept(self, verify, drafts, req):
        return self.runner.accept(verify, drafts, req)

    def positions(self, seq_id: int, positions: range) -> list[int]:
        """The positions of `positions` this runner computed logits for."""
        return [p for p in positions if (seq_id, p) in self.rows]


_loaded: dict[str, LoadedModel] = {}


def fp32_loaded(name: str) -> tuple[LoadedModel, list[list[int]]]:
    """The float32 model of `runner_helpers.fp32_model` as a `LoadedModel`, with the 8 oracle
    prompts."""
    model, prompts = fp32_model(name)
    if name not in _loaded or _loaded[name].model is not model:
        _loaded.clear()
        path = need_model(name)
        fp, ids = fetch.model_identity(name)
        _loaded[name] = LoadedModel(
            name, path, model, Tokenizer.from_dir(path), mx.float32, fp, ids
        )
    return _loaded[name], prompts


def spec_pair(target: str = "smol360", draft: str = "smol135"):
    """The speculation test pair in float32: (target, draft, the 8 oracle prompts). Both
    models share one tokenizer, so the prompts are valid for both."""
    lm, prompts = fp32_loaded(target)
    path = need_model(draft)
    fp, ids = fetch.model_identity(draft)
    dm = LoadedModel(draft, path, fp32_draft(draft), lm.tokenizer, mx.float32, fp, ids)
    return lm, dm, prompts


def tapped_engine(lm: LoadedModel, kv_blocks: int, shuffle: int | None = 0, **kw) -> Engine:
    """`build_engine` with the runner wrapped in a `LogitsTap`. With `shuffle` set, the free
    list is shuffled with that seed, so block tables come out fragmented. With a `draft`, both
    runners of the speculative engine are wrapped in a `SpecTap`: `engine.runner` is the
    target's tap and `engine.spec.draft` the draft's."""
    engine = build_engine(lm, kv_blocks, **kw)
    if engine.spec is not None:
        engine.spec.target = engine.runner = SpecTap(engine.spec.target)
        engine.spec.draft = SpecTap(engine.spec.draft)
    else:
        engine.runner = LogitsTap(engine.runner)
    if shuffle is not None:
        random.Random(shuffle).shuffle(engine.scheduler.alloc._free)
    return engine


def greedy_reference(model, prompt: list[int], n: int) -> tuple[list[int], list[float]]:
    """Greedy continuation of `prompt` alone through ContiguousKV, with the top-2 margin of
    the logits each token came from."""
    kv = model.new_cache()
    logits = model.forward(mx.array(prompt, dtype=mx.int32), kv)
    toks, margins = [], []
    for _ in range(n):
        tok = mx.argmax(logits[-1]).astype(mx.int32)
        margin = top2_margin(logits[-1])
        mx.eval(tok, margin, *kv.arrays())
        toks.append(int(tok.item()))
        margins.append(float(margin.item()))
        logits = model.forward(tok[None], kv)
    return toks, margins


def forced_reference(model, prompt: list[int], forced: list[int]) -> np.ndarray:
    """Contiguous logits at the positions a teacher-forced run samples: the last prompt
    position and every forced token but the last. float32 [len(forced), V]."""
    seq = list(prompt) + list(forced[:-1])
    rows = list(range(len(prompt) - 1, len(seq)))
    return np.array(contiguous_logits(model, seq, rows))


def sampled_positions(prompt_len: int, n_out: int) -> range:
    return range(prompt_len - 1, prompt_len + n_out - 1)


@dataclass
class Gate:
    """Accumulates the comparison of one side against a reference."""

    name: str
    positions: int = 0
    near: int = 0
    disagree: int = 0
    bad: int = 0
    max_diff: float = 0.0
    worst: list = field(default_factory=list)

    def add(self, ours: np.ndarray, ref: np.ndarray, where: str = "") -> None:
        assert ours.shape == ref.shape, (ours.shape, ref.shape)
        assert np.isfinite(ours).all(), f"{self.name} {where}: non-finite logits"
        d = np.abs(ours - ref).max(axis=-1)
        top2 = np.sort(ref, axis=-1)[:, -2:]
        margin = top2[:, 1] - top2[:, 0]
        ra, oa = ref.argmax(-1), ours.argmax(-1)
        self.positions += len(d)
        self.near += int((margin < TAU).sum())
        self.disagree += int((ra != oa).sum())
        self.bad += int(((ra != oa) & (margin >= TAU)).sum())
        if d.max() > self.max_diff:
            self.max_diff = float(d.max())
            self.worst = [where, int(d.argmax())]

    def line(self) -> str:
        return (
            f"{self.name}: {self.positions} positions, max abs logit diff {self.max_diff:.3g} "
            f"(gate {GATE:g}), near-ties {self.near}, argmax disagreements {self.disagree} "
            f"(outside near-ties {self.bad})"
        )

    def check(self) -> None:
        assert self.positions > 0, f"{self.name}: nothing compared"
        assert self.max_diff <= GATE, f"{self.line()}; worst at {self.worst}"
        assert self.bad == 0, self.line()


def forced_request(req_id: int, prompt: list[int], forced: list[int]) -> Request:
    return Request(req_id, prompt, len(forced), temperature=0.0, forced=forced)


def drive(engine: Engine, reqs: list[Request], stagger: int) -> None:
    """Submit request j before step `stagger * j` and step until idle."""
    k = step = 0
    while k < len(reqs) or engine.has_work():
        while k < len(reqs) and step >= stagger * k:
            engine.submit(reqs[k])
            k += 1
        engine.step()
        step += 1
