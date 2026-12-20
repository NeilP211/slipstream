"""Step plans and the runner seam.

The scheduler turns its state into a `StepPlan`: a tuple of segments, each a run of `n` rows of
one sequence at positions `pos .. pos+n-1`, plus the block copies (copy-on-write) to run before
any row is written. A `Runner` executes the plan against one KV space and returns the sampled
tokens. Two runners implement the protocol: `FakeRunner` (core/fake.py, simulation) and the MLX
runner (backend_mlx/runner.py). Under speculation the scheduler returns a `SpecPlan` instead,
and `spec.SpecController` turns it into draft steps and one verify step.

Slot addressing: block `b` owns slots `[b*BS, (b+1)*BS)`, and position `t` of a sequence lives in
slot `table[t // BS] * BS + t % BS`. Every runner computes slots through `slot_of` so the rule
exists in one place.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

SegmentKind = Literal["decode", "verify", "prefill"]
SampleMode = Literal["none", "last", "all"]
Copy = tuple[int, int, int]  # (source block, destination block, leading slots to copy)


def slot_of(table: Sequence[int], t: int, block_size: int) -> int:
    """Pool slot of position `t` for a sequence with block table `table`."""
    return table[t // block_size] * block_size + t % block_size


def blocks_for(n_positions: int, block_size: int) -> int:
    """Blocks needed to hold positions `[0, n_positions)`."""
    return -(-n_positions // block_size)


@dataclass(frozen=True, slots=True)
class Segment:
    seq_id: int
    kind: SegmentKind
    pos: int  # position of the first row
    tokens: tuple[int, ...]  # one input token per row
    table: tuple[int, ...]  # blocks covering [0, pos + len(tokens))
    sample: SampleMode
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    u: tuple[float, ...] = ()  # one uniform per sampled row

    @property
    def end(self) -> int:
        return self.pos + len(self.tokens)

    def slots(self, block_size: int) -> list[int]:
        """Pool slots of this segment's rows, in row order."""
        return [slot_of(self.table, t, block_size) for t in range(self.pos, self.end)]


PENDING = -1  # input token of a lookahead row: the token the previous step samples for its seq


@dataclass(frozen=True, slots=True)
class StepPlan:
    space: Literal["target", "draft"]
    segments: tuple[Segment, ...]
    copies: tuple[Copy, ...] = ()
    # Lookahead: every segment is one decode row whose input token is `PENDING`, to be taken
    # from the previous step's sampled token for the same sequence (`Runner.launch`).
    follows: bool = False

    @property
    def rows(self) -> int:
        return sum(len(s.tokens) for s in self.segments)


@dataclass(slots=True)
class StepResult:
    tokens: dict[int, tuple[int, ...]]  # seq_id -> sampled token per sampled row
    dists: object | None = None  # processed distributions, kept only when speculation needs them
    t_build_s: float = 0.0
    t_eval_s: float = 0.0


@dataclass(frozen=True, slots=True)
class KVGeometry:
    layers: int
    n_kv_heads: int
    head_dim: int
    dtype_bytes: int
    vocab_size: int

    def bytes_per_token(self) -> int:
        return self.layers * 2 * self.n_kv_heads * self.head_dim * self.dtype_bytes


class Runner(Protocol):
    geometry: KVGeometry

    def execute(self, plan: StepPlan) -> StepResult: ...


# speculation (spec.py drives these; section 4.8 of the design)


@dataclass(frozen=True, slots=True)
class SpecRow:
    """One speculating sequence in an iteration: `L` cached target positions, pending token
    `x = lead[-1]` at position `L`. The draft is either level with the target (`lead == (x,)`)
    or one position behind after a fully accepted iteration (`lead == (token at L-1, x)`)."""

    seq_id: int
    pos: int  # L, position of the pending token
    lead: tuple[int, ...]  # draft input rows before the first draft sample
    table: tuple[int, ...]  # blocks covering [0, L + K + 1)
    temperature: float
    top_p: float
    top_k: int
    seed: int
    forced: tuple[int, ...] | None = None  # recorded tokens for positions L+1 .. (at most K+1)

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0


@dataclass(frozen=True, slots=True)
class SpecPlan:
    """What the scheduler decided for one speculative iteration. `target` and `draft` hold the
    prefill segments (the same chunks in both KV spaces, in lockstep) and each space's block
    copies; the controller adds the draft steps and the verify segments."""

    k: int
    block_size: int
    spec: tuple[SpecRow, ...]
    target: StepPlan
    draft: StepPlan

    @property
    def empty(self) -> bool:
        return not self.spec and not self.target.segments


@dataclass(frozen=True, slots=True)
class AcceptRow:
    seq_id: int
    drafts: tuple[int, ...]  # d_1 .. d_K
    u_accept: tuple[float, ...]  # K uniforms, stream 2, positions L+1 .. L+K
    u_residual: tuple[float, ...]  # K+1 uniforms, stream 3, positions L+1 .. L+K+1
    greedy: bool


@dataclass(frozen=True, slots=True)
class AcceptRequest:
    rows: tuple[AcceptRow, ...]


@dataclass(slots=True)
class AcceptResult:
    accepted: dict[int, tuple[int, int]]  # seq_id -> (accepted drafts a, next token)


@dataclass(slots=True)
class SpecResult:
    """What one speculative iteration produced, for `Scheduler.commit_spec`."""

    verify: StepResult  # the target step: prefill samples and the verify distributions
    drafts: dict[int, tuple[int, ...]]  # seq_id -> d_1 .. d_K as fed to the verify step
    accepted: dict[int, tuple[int, int]]  # seq_id -> (a, next token); not for forced rows
    draft_steps: list[StepResult]
    t_s: float = 0.0  # build plus eval time of every step of the iteration

    @classmethod
    def empty(cls) -> SpecResult:
        return cls(StepResult({}), {}, {}, [])


class SpecRunner(Runner, Protocol):
    def accept(
        self, verify: StepResult, drafts: list[StepResult], req: AcceptRequest
    ) -> AcceptResult: ...
