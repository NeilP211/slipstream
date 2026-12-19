"""Helpers for the runner tests: block tables from a shuffled free list, a poisoned pool, cached
float32 models with their contiguous reference logits, and a small random-weight model."""

import json
import random

import mlx.core as mx
import numpy as np
from mhelpers import need_model, oracle_file
from paged_helpers import poison

from slipstream.backend_mlx import weights
from slipstream.backend_mlx.model import Model
from slipstream.backend_mlx.runner import MLXRunner
from slipstream.backend_mlx.weights import ModelConfig
from slipstream.core.plan import Segment


class Pager:
    """Hands out blocks from a shuffled free list as sequences grow, so tables are fragmented
    and interleaved, and builds the next segment of a sequence."""

    def __init__(self, num_blocks: int, block_size: int, seed: int = 0):
        self.block_size = block_size
        self.free = list(range(num_blocks))
        random.Random(seed).shuffle(self.free)
        self.tables: dict[int, list[int]] = {}
        self.lens: dict[int, int] = {}

    def segment(self, seq_id: int, tokens, kind: str, sample: str, **kw) -> Segment:
        tokens = tuple(int(t) for t in tokens)
        pos = self.lens.get(seq_id, 0)
        end = pos + len(tokens)
        table = self.tables.setdefault(seq_id, [])
        while len(table) * self.block_size < end:
            table.append(self.free.pop())
        self.lens[seq_id] = end
        return Segment(seq_id, kind, pos, tokens, tuple(table), sample, **kw)


def poisoned_runner(model: Model, num_blocks: int, block_size: int, **kw) -> MLXRunner:
    """A runner whose pool holds NaN in every slot: a read of any slot that no plan wrote
    turns the logits NaN."""
    runner = MLXRunner(model, num_blocks, block_size, **kw)
    poison(runner.pool)
    return runner


_loaded: dict[str, tuple] = {}


_draft: dict[str, Model] = {}


def fp32_draft(name: str) -> Model:
    """float32 draft model, kept beside the model of `fp32_model` until that one changes."""
    if name not in _draft:
        _draft.clear()
        path = need_model(name)
        cfg = weights.load_config(path)
        _draft[name] = Model(cfg, weights.load_weights(path, cfg, mx.float32))
    return _draft[name]


def fp32_model(name: str) -> tuple[Model, list[list[int]]]:
    """float32 model and the 8 oracle prompts (token lists). One model is kept at a time."""
    if name not in _loaded:
        _loaded.clear()
        _draft.clear()
        mx.clear_cache()
        path = need_model(name)
        z = np.load(oracle_file(name, "float32"))
        n = len(json.loads(str(z["meta"]))["prompt_lengths"])
        prompts = [z[f"tokens_{i}"].tolist() for i in range(n)]
        cfg = weights.load_config(path)
        model = Model(cfg, weights.load_weights(path, cfg, mx.float32))
        _loaded[name] = (model, prompts)
    return _loaded[name]


def contiguous_logits(model: Model, tokens: list[int], rows: list[int] | None = None) -> mx.array:
    """Reference: the sequence alone through ContiguousKV in one pass. float32 [R, V] for
    `rows` (default: every position)."""
    idx = mx.arange(len(tokens)) if rows is None else mx.array(rows, dtype=mx.int32)
    out = model.forward(mx.array(tokens, dtype=mx.int32), model.new_cache(), idx)
    mx.eval(out)
    return out


def top2_margin(x: mx.array) -> mx.array:
    top = mx.topk(x, 2, axis=-1)
    return mx.max(top, axis=-1) - mx.min(top, axis=-1)


def tiny_model(
    seed: int = 0,
    *,
    n_layers: int = 2,
    hidden: int = 256,
    n_heads: int = 16,
    n_kv_heads: int = 8,
    head_dim: int = 128,
    vocab: int = 1000,
    dtype: mx.Dtype = mx.float16,
) -> Model:
    """A random-weight model with a chosen KV geometry (no download). Its output means
    nothing; it exists to drive the runner with real shapes."""
    cfg = ModelConfig(
        model_type="llama", hidden_size=hidden, n_layers=n_layers, n_heads=n_heads,
        n_kv_heads=n_kv_heads, head_dim=head_dim, intermediate_size=2 * hidden,
        vocab_size=vocab, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True,
        qk_norm=False, attn_bias=False, torch_dtype="float16",
    )  # fmt: skip
    mx.random.seed(seed)

    def rand(*shape):
        return (mx.random.normal(shape) * shape[-1] ** -0.5).astype(dtype)

    w = {"model.embed_tokens.weight": rand(vocab, hidden), "model.norm.weight": mx.ones(hidden)}
    inter = cfg.intermediate_size
    for i in range(n_layers):
        p = f"model.layers.{i}."
        w[p + "input_layernorm.weight"] = mx.ones(hidden)
        w[p + "post_attention_layernorm.weight"] = mx.ones(hidden)
        w[p + "self_attn.q_proj.weight"] = rand(n_heads * head_dim, hidden)
        w[p + "self_attn.k_proj.weight"] = rand(n_kv_heads * head_dim, hidden)
        w[p + "self_attn.v_proj.weight"] = rand(n_kv_heads * head_dim, hidden)
        w[p + "self_attn.o_proj.weight"] = rand(hidden, n_heads * head_dim)
        w[p + "mlp.gate_proj.weight"] = rand(inter, hidden)
        w[p + "mlp.up_proj.weight"] = rand(inter, hidden)
        w[p + "mlp.down_proj.weight"] = rand(hidden, inter)
    w = {k: v.astype(dtype) for k, v in w.items()}
    mx.eval(w)
    return Model(cfg, w)
