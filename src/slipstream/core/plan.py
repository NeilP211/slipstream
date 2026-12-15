"""Step plans and the runner seam.

The scheduler turns its state into a `StepPlan`: a tuple of segments, each a run of `n` rows of
one sequence at positions `pos .. pos+n-1`, plus the block copies (copy-on-write) to run before
any row is written. A `Runner` executes the plan against one KV space and returns the sampled
tokens. Two runners implement the protocol: `FakeRunner` (core/fake.py, simulation) and the MLX
runner (backend_mlx/runner.py).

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


@dataclass(frozen=True, slots=True)
class StepPlan:
    space: Literal["target", "draft"]
    segments: tuple[Segment, ...]
    copies: tuple[Copy, ...] = ()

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
