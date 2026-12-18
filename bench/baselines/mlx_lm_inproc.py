"""mlx-lm in process: `BatchGenerator` (mlx-lm 0.32.2) driven over one closed-loop batch.

`run_shape` inserts every prompt at once and calls `next_generated()` until the batch is done,
with mlx-lm's default batching settings (prefill batch 8, completion batch 32, prefill step
2048 tokens) unless told otherwise. It records, against `time.perf_counter()`:

  t0            just before `insert`
  first[uid]    when the first token of each request comes back
  stamps        every `next_generated()` return in which all requests of the batch produced a
                token (the gaps between consecutive stamps are decode steps)
  held bytes    the summed `nbytes` of every KV cache array in the prompt batch and the
                generation batch, read at each `next_generated()` return; the peak is kept

`BatchGenerator` gets no stop tokens, so EOS does not end a request and every request runs to
`max_tokens`; the output counts are returned so the caller can check that. Sampling is mlx-lm's
default greedy sampler. The prompt and generation batches are private attributes of
`BatchGenerator`; they were read from the 0.32.2 source and the version is pinned.
"""

from __future__ import annotations

import time
from collections import Counter

import mlx.core as mx

from slipstream import fetch


def load(name: str):
    """mlx-lm's own model object for a model in the slipstream cache (weights as stored)."""
    from mlx_lm import load as mlx_load

    model, _tok = mlx_load(str(fetch.cache_root() / "models" / name))
    mx.eval(model.parameters())
    return model


def weight_dtype(model) -> str:
    return str(model.model.embed_tokens.weight.dtype).replace("mlx.core.", "")


def _held_bytes(gen) -> int:
    total = 0
    for batch in (gen._prompt_batch, gen._generation_batch):
        for c in batch.prompt_cache or ():
            total += int(getattr(c, "nbytes", 0) or 0)
    return total


def run_shape(
    model,
    prompts: list[list[int]],
    new_tokens: int,
    *,
    prefill_batch_size: int = 8,
    completion_batch_size: int = 32,
    prefill_step_size: int = 2048,
) -> dict:
    from mlx_lm.generate import BatchGenerator

    gen = BatchGenerator(
        model,
        max_tokens=new_tokens,
        completion_batch_size=completion_batch_size,
        prefill_batch_size=prefill_batch_size,
        prefill_step_size=prefill_step_size,
    )
    config = {
        "prefill_batch_size": gen.prefill_batch_size,
        "completion_batch_size": gen.completion_batch_size,
        "prefill_step_size": gen.prefill_step_size,
        "stop_tokens": None,
    }
    n = len(prompts)
    mx.reset_peak_memory()
    first: dict[int, float] = {}
    counts: Counter = Counter()
    stamps: list[float] = []
    held_peak = 0
    t0 = time.perf_counter()
    uids = gen.insert(prompts)
    while True:
        resp = gen.next_generated()
        now = time.perf_counter()
        held_peak = max(held_peak, _held_bytes(gen))
        if not resp:
            break
        for r in resp:
            first.setdefault(r.uid, now)
            counts[r.uid] += 1
        if len(resp) == n:
            stamps.append(now)
    wall = time.perf_counter() - t0
    gen.close()
    order = list(uids) if uids is not None else sorted(first)
    return {
        "t0": t0,
        "first": {i: first[u] for i, u in enumerate(order) if u in first},
        "stamps": stamps,
        "output_tokens": [counts[u] for u in order],
        "held_kv_bytes_peak": held_peak,
        "mlx_peak_bytes": int(mx.get_peak_memory()),
        "wall_s": wall,
        "config": config,
    }
