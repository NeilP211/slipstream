"""Load a model by name and build an `Engine` that drives `MLXRunner` on it.

`load_model` reads the weights, the tokenizer and the model's identity from `models.toml`
(`fetch.model_identity`): the prefix-cache fingerprint and the tokenizer ids a replay trace
may name.

`build_engine` joins a `Scheduler` and an `MLXRunner` over one pool of `kv_blocks` blocks.
Everything MLX happens on the calling thread, which must also be the thread that steps the
engine.

With a draft model, `build_engine` adds a second runner with its own pool of the same geometry
(mirrored pools: one allocator and one block table per sequence serve both), and the scheduler
runs speculative iterations of `spec_k` draft tokens. The prefix-cache fingerprint then covers
both models, because a cached block holds KV of both.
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
from slipstream.core import tuning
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
    span: int = tuning.KERNEL_SPAN,
    tg_scores: int = tuning.KERNEL_TG_SCORES,
    tg_wsum: int = tuning.KERNEL_TG_WSUM,
    lookahead: bool = tuning.LOOKAHEAD,
    clock: ClockKind = "wall",
    cache_mb: int = DEFAULT_CACHE_MB,
    draft: LoadedModel | None = None,
    spec_k: int = 4,
    spec_graph: str = tuning.SPEC_GRAPH,
) -> Engine:
    """An engine over a fresh pool. `max_seq_len` defaults to the pool's token capacity.
    `draft` turns speculative decoding on for every request, with `spec_k` draft tokens per
    iteration (`spec_graph`: how much of an iteration is one graph); the two models must share
    a tokenizer. `span`, `tg_scores` and `tg_wsum` tune
    the block-table kernel; `lookahead` pipelines pure decode steps (no draft only)."""
    mx.set_cache_limit(cache_mb * 2**20)
    pdt = pool_dtype if pool_dtype is not None else default_pool_dtype(lm.dtype)
    fingerprint, dtype = lm.fingerprint, f"{lm.dtype}/{pdt}"
    if draft is not None:
        if spec_k < 1:
            raise ValueError("spec_k must be at least 1 with a draft model")
        if draft.model.cfg.vocab_size != lm.model.cfg.vocab_size:
            raise ValueError(
                f"draft {draft.name} has vocabulary {draft.model.cfg.vocab_size}, "
                f"{lm.name} has {lm.model.cfg.vocab_size}"
            )
        if lm.tokenizer_ids and draft.tokenizer_ids and not lm.tokenizer_ids & draft.tokenizer_ids:
            raise ValueError(f"draft {draft.name} and {lm.name} use different tokenizers")
        ddt = default_pool_dtype(draft.dtype)
        fingerprint += b"|draft:" + draft.fingerprint
        dtype += f"|{draft.dtype}/{ddt}"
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
        spec_k=spec_k if draft is not None else 0,
    )
    sched = Scheduler(
        cfg, salt=salt.encode(), fingerprint=fingerprint, dtype=dtype.replace("mlx.core.", "")
    )
    tune = {"span": span, "tg_scores": tg_scores, "tg_wsum": tg_wsum}
    runner = MLXRunner(
        lm.model, kv_blocks, block_size, pool_dtype=pdt, attn_mode=attn_mode,
        kernel_max_q=kernel_max_q, keep_dists=draft is not None, **tune,
    )  # fmt: skip
    if draft is None:
        return Engine(sched, runner, clock=clock, lookahead=lookahead)
    draft_runner = MLXRunner(
        draft.model, kv_blocks, block_size, pool_dtype=ddt, attn_mode=attn_mode,
        kernel_max_q=kernel_max_q, space="draft", keep_dists=True, **tune,
    )  # fmt: skip
    return Engine(sched, runner, clock=clock, draft=draft_runner, spec_graph=spec_graph)
