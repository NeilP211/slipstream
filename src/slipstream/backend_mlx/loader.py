"""Load a model by name and build an `Engine` that drives `MLXRunner` on it.

`load_model` reads the weights, the tokenizer and the model's identity from `models.toml`
(`fetch.model_identity`): the prefix-cache fingerprint and the tokenizer ids a replay trace
may name.

`build_engine` joins a `Scheduler` and an `MLXRunner` over one pool of `kv_blocks` blocks.
Everything MLX happens on the calling thread, which must also be the thread that steps the
engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from slipstream import fetch
from slipstream.backend_mlx import weights
from slipstream.backend_mlx.kvpool import default_pool_dtype
from slipstream.backend_mlx.model import Model
from slipstream.backend_mlx.runner import AttnMode, MLXRunner
from slipstream.core.scheduler import Scheduler, SchedulerConfig
from slipstream.engine import ClockKind, Engine
from slipstream.tokenizer import Tokenizer

DEFAULT_CACHE_MB = 512


@dataclass
class LoadedModel:
    name: str
    path: Path
    model: Model
    tokenizer: Tokenizer
    dtype: mx.Dtype
    fingerprint: bytes
    tokenizer_ids: frozenset[str]  # trace tokenizer ids this model accepts

    @property
    def eos_ids(self) -> frozenset[int]:
        return frozenset(self.tokenizer.eos_ids)


def load_model(name: str, dtype: str = "auto") -> LoadedModel:
    path = weights.model_dir(name)
    cfg = weights.load_config(path)
    dt = weights.resolve_dtype(dtype, cfg)
    model = Model(cfg, weights.load_weights(path, cfg, dt))
    fp, ids = fetch.model_identity(name)
    return LoadedModel(name, path, model, Tokenizer.from_dir(path), dt, fp, ids)


def build_engine(
    lm: LoadedModel,
    kv_blocks: int,
    *,
    block_size: int = 16,
    max_seqs: int = 32,
    max_seq_len: int | None = None,
    prefill_tokens: int = 256,
    prefill_tokens_idle: int = 1024,
    max_prefill_segments: int = 4,
    evict: str = "lru",
    cache_blocks: int | None = None,
    salt: str = "",
    pool_dtype: mx.Dtype | None = None,
    attn_mode: AttnMode = "kernel",
    kernel_max_q: int | None = None,
    clock: ClockKind = "wall",
    cache_mb: int = DEFAULT_CACHE_MB,
) -> Engine:
    """An engine over a fresh pool. `max_seq_len` defaults to the pool's token capacity."""
    mx.set_cache_limit(cache_mb * 2**20)
    pdt = pool_dtype if pool_dtype is not None else default_pool_dtype(lm.dtype)
    cfg = SchedulerConfig(
        num_blocks=kv_blocks,
        block_size=block_size,
        max_seqs=max_seqs,
        max_seq_len=max_seq_len if max_seq_len is not None else kv_blocks * block_size,
        prefill_tokens_per_step=prefill_tokens,
        prefill_tokens_idle=prefill_tokens_idle,
        max_prefill_segments=max_prefill_segments,
        evict=evict,
        cache_blocks=cache_blocks,
    )
    sched = Scheduler(
        cfg, salt=salt.encode(), fingerprint=lm.fingerprint,
        dtype=f"{lm.dtype}/{pdt}".replace("mlx.core.", ""),
    )  # fmt: skip
    runner = MLXRunner(
        lm.model, kv_blocks, block_size, pool_dtype=pdt, attn_mode=attn_mode,
        kernel_max_q=kernel_max_q,
    )  # fmt: skip
    return Engine(sched, runner, clock=clock)
