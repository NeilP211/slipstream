"""Model config parsing and safetensors weight loading for Llama-family checkpoints.

Weights live in a plain dict keyed by the checkpoint's own tensor names. A tied output
head stored next to the embedding (the Qwen3 files do this) is checked for equality and
then dropped, so the embedding is the only copy in memory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import mlx.core as mx

from slipstream import fetch

SUPPORTED_TYPES = ("llama", "qwen2", "qwen3")
DTYPES = {"float32": mx.float32, "bfloat16": mx.bfloat16, "float16": mx.float16}


@dataclass(frozen=True)
class ModelConfig:
    model_type: str
    hidden_size: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    head_dim: int
    intermediate_size: int
    vocab_size: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool
    qk_norm: bool
    attn_bias: bool
    torch_dtype: str

    @property
    def kv_bytes_per_token_bf16(self) -> int:
        return self.n_layers * 2 * self.n_kv_heads * self.head_dim * 2


def parse_config(cfg: dict) -> ModelConfig:
    mt = cfg.get("model_type")
    if mt not in SUPPORTED_TYPES:
        raise ValueError(f"unsupported model_type {mt!r}")
    rope_params = cfg.get("rope_parameters") or {}
    theta = cfg.get("rope_theta", rope_params.get("rope_theta"))
    if theta is None:
        raise ValueError("rope_theta missing (top level and rope_parameters)")
    scaling = cfg.get("rope_scaling")
    if scaling is None and rope_params.get("rope_type") not in (None, "default"):
        scaling = rope_params
    if scaling is not None and (scaling.get("rope_type") or scaling.get("type")) != "default":
        raise ValueError(f"rope scaling not supported: {scaling!r}")
    if cfg.get("rope_interleaved") or cfg.get("rope_traditional"):
        raise ValueError("interleaved rope not supported")
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg.get("num_key_value_heads") or n_heads)
    hidden = int(cfg["hidden_size"])
    if n_heads % n_kv:
        raise ValueError(f"num_attention_heads {n_heads} not a multiple of kv heads {n_kv}")
    return ModelConfig(
        model_type=mt,
        hidden_size=hidden,
        n_layers=int(cfg["num_hidden_layers"]),
        n_heads=n_heads,
        n_kv_heads=n_kv,
        head_dim=int(cfg.get("head_dim") or hidden // n_heads),
        intermediate_size=int(cfg["intermediate_size"]),
        vocab_size=int(cfg["vocab_size"]),
        rms_norm_eps=float(cfg["rms_norm_eps"]),
        rope_theta=float(theta),
        tie_word_embeddings=bool(cfg.get("tie_word_embeddings", False)),
        qk_norm=mt == "qwen3",
        attn_bias=mt == "qwen2" or bool(cfg.get("attention_bias", False)),
        torch_dtype=str(cfg.get("torch_dtype") or cfg.get("dtype") or "bfloat16"),
    )


def model_dir(name: str) -> Path:
    """Cache directory of a model named in models.toml (or a path that already exists)."""
    p = Path(name).expanduser()
    if p.is_dir():
        return p
    return fetch.cache_root() / "models" / name


def load_config(path: str | Path) -> ModelConfig:
    return parse_config(json.loads((Path(path) / "config.json").read_text()))


def resolve_dtype(name: str, cfg: ModelConfig) -> mx.Dtype:
    key = cfg.torch_dtype if name == "auto" else name
    if key not in DTYPES:
        raise ValueError(f"unknown dtype {name!r}; use auto, float32, bfloat16 or float16")
    return DTYPES[key]


def apply_tie(weights: dict[str, mx.array], cfg: ModelConfig) -> dict[str, mx.array]:
    """Drop a stored tied head after checking it equals the embedding exactly."""
    if not cfg.tie_word_embeddings:
        if "lm_head.weight" not in weights:
            raise ValueError("untied model without lm_head.weight")
        return weights
    head = weights.pop("lm_head.weight", None)
    if head is not None and not bool(mx.array_equal(head, weights["model.embed_tokens.weight"])):
        raise ValueError("tie_word_embeddings is set but lm_head.weight differs from the embedding")
    return weights


def load_raw(path: str | Path) -> dict[str, mx.array]:
    files = sorted(Path(path).glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no *.safetensors in {path}")
    out: dict[str, mx.array] = {}
    for f in files:
        part = mx.load(str(f))
        dup = out.keys() & part.keys()
        if dup:
            raise ValueError(f"tensor {sorted(dup)[0]} appears in two shards")
        out.update(part)
    return {k: v for k, v in out.items() if "rotary_emb.inv_freq" not in k}


def load_weights(path: str | Path, cfg: ModelConfig, dtype: mx.Dtype) -> dict[str, mx.array]:
    w = apply_tie(load_raw(path), cfg)
    w = {k: (v if v.dtype == dtype else v.astype(dtype)) for k, v in w.items()}
    mx.eval(w)
    return w
