"""Forward pass on a flat token batch `[N, hidden]` for Llama-family models.

This milestone runs batch 1 over `ContiguousKV`. Rows are positions of one sequence; RoPE
takes a per-row position array so the same code serves packed multi-sequence batches later.
Logits are computed only for the rows asked for.
"""

from __future__ import annotations

from functools import partial

import mlx.core as mx

from slipstream.backend_mlx.attention import ContiguousKV, contiguous_attention
from slipstream.backend_mlx.weights import ModelConfig


@partial(mx.compile, shapeless=True)
def _silu(x: mx.array) -> mx.array:
    return x * mx.sigmoid(x)


@partial(mx.compile, shapeless=True)
def _swiglu(gate: mx.array, up: mx.array) -> mx.array:
    return _silu(gate) * up


def _linear(x: mx.array, w: mx.array, b: mx.array | None = None) -> mx.array:
    if b is None:
        return x @ w.T
    return mx.addmm(b, x, w.T)


class Model:
    def __init__(self, cfg: ModelConfig, weights: dict[str, mx.array]):
        self.cfg = cfg
        self.w = weights
        self.scale = cfg.head_dim**-0.5
        self.dtype = weights["model.embed_tokens.weight"].dtype
        self.layers = []
        for i in range(cfg.n_layers):
            p = f"model.layers.{i}."
            layer = {k.removeprefix(p): v for k, v in weights.items() if k.startswith(p)}
            self.layers.append(layer)
        self.embed = weights["model.embed_tokens.weight"]
        self.head = weights.get("lm_head.weight", self.embed)
        self.norm = weights["model.norm.weight"]

    def new_cache(self) -> ContiguousKV:
        return ContiguousKV(self.cfg.n_layers)

    def _rope(self, x: mx.array, pos: mx.array) -> mx.array:
        # x [N, heads, D] -> [N, heads, 1, D] with one position per row.
        d = self.cfg.head_dim
        y = mx.fast.rope(
            x[:, :, None, :], d, traditional=False, base=self.cfg.rope_theta, scale=1.0, offset=pos
        )
        return y[:, :, 0, :]

    def forward(
        self, tokens: mx.array, kv: ContiguousKV, logit_rows: mx.array | None = None
    ) -> mx.array:
        """tokens: [N] int32, the next N positions of the sequence in `kv`.
        Returns float32 logits [R, V] for `logit_rows` (default: the last row only)."""
        x = self.extend(tokens, kv)
        if logit_rows is None:
            x = x[-1:]
        else:
            x = mx.take(x, logit_rows, axis=0)
        x = mx.fast.rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        return _linear(x, self.head).astype(mx.float32)

    def extend(self, tokens: mx.array, kv: ContiguousKV) -> mx.array:
        """Run the layers over the next N positions, appending their K and V to `kv`.
        Returns the final hidden states [N, hidden] before the last norm."""
        c = self.cfg
        n = tokens.shape[0]
        pos = mx.arange(kv.length, kv.length + n, dtype=mx.int32)
        eps = c.rms_norm_eps
        x = self.embed[tokens]
        for i, L in enumerate(self.layers):
            h = mx.fast.rms_norm(x, L["input_layernorm.weight"], eps)
            q = _linear(h, L["self_attn.q_proj.weight"], L.get("self_attn.q_proj.bias"))
            k = _linear(h, L["self_attn.k_proj.weight"], L.get("self_attn.k_proj.bias"))
            v = _linear(h, L["self_attn.v_proj.weight"], L.get("self_attn.v_proj.bias"))
            q = q.reshape(n, c.n_heads, c.head_dim)
            k = k.reshape(n, c.n_kv_heads, c.head_dim)
            v = v.reshape(n, c.n_kv_heads, c.head_dim)
            if c.qk_norm:
                q = mx.fast.rms_norm(q, L["self_attn.q_norm.weight"], eps)
                k = mx.fast.rms_norm(k, L["self_attn.k_norm.weight"], eps)
            q = self._rope(q, pos)
            k = self._rope(k, pos)
            K, V = kv.append(i, k, v)
            o = contiguous_attention(q, K, V, self.scale)
            x = x + _linear(o, L["self_attn.o_proj.weight"])
            h = mx.fast.rms_norm(x, L["post_attention_layernorm.weight"], eps)
            g = _linear(h, L["mlp.gate_proj.weight"])
            u = _linear(h, L["mlp.up_proj.weight"])
            x = x + _linear(_swiglu(g, u), L["mlp.down_proj.weight"])
        kv.advance(n)
        return x


def greedy_generate(
    model: Model, prompt: list[int], max_tokens: int, eos_ids: tuple[int, ...] = ()
) -> list[int]:
    """Greedy decoding. The prompt minus its last token is prefilled in one pass, and the last
    prompt token is fed as the first one-row step (the same split mlx-lm's generate_step uses;
    in bf16 a one-pass prefill can round the last row differently and flip a 1-ulp near-tie).
    Stops before an EOS id (not included) or after `max_tokens` tokens."""
    if not prompt:
        raise ValueError("empty prompt")
    kv = model.new_cache()
    out: list[int] = []
    if len(prompt) > 1:
        mx.eval(model.extend(mx.array(prompt[:-1], dtype=mx.int32), kv), *kv.arrays())
    logits = model.forward(mx.array(prompt[-1:], dtype=mx.int32), kv)
    while len(out) < max_tokens:
        tok = mx.argmax(logits[-1]).astype(mx.int32)
        mx.eval(tok, *kv.arrays())
        t = int(tok.item())
        if t in eos_ids:
            break
        out.append(t)
        if len(out) == max_tokens:
            break
        logits = model.forward(tok[None], kv)
    return out
