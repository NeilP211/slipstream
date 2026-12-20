"""Forward pass on a flat token batch `[N, hidden]` for Llama-family models.

Every row is one token of some sequence, with its own position. All linear layers run once on
the flat array, so nothing is padded. Two entry points share the same projections and MLP:

- `Model.forward` / `Model.extend`: one sequence over `ContiguousKV` (the reference).
- `Model.step`: rows of many sequences over the paged pool. The rows' K and V are scattered into
  the pool first, then each row group reads its context back through one of three attention
  paths (`TableGroup` by the block-table kernel or the batched gather, `PrefillGroup` by a
  per-segment gather with a causal mask). The caller packs the rows group by group and ends the
  step with one eval of the outputs and the pool arrays.

Logits are computed only for the rows asked for.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import mlx.core as mx

from slipstream.backend_mlx.attention import (
    ContiguousKV,
    contiguous_attention,
    gather_attention,
    paged_attention,
    prefill_attention,
)
from slipstream.backend_mlx.kvpool import KVPool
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


@dataclass(frozen=True, slots=True)
class TableGroup:
    """Consecutive flat rows that are the last `qlens[b]` positions of B sequences, packed
    sequence by sequence, and attend through their block tables (kernel or batched gather)."""

    rows: int  # sum of qlens
    qn: int  # largest qlens
    table: mx.array  # [B, cmax] int32
    lens: mx.array  # [B] int32, context length counting the query rows
    qlens: mx.array  # [B] int32
    gather: bool  # batched gather instead of the kernel
    # Ragged groups only (some qlens below qn): `pad` [B, qn] maps a padded cell to a row of the
    # group (cells past qlens repeat the sequence's last row), `unpad` [rows] maps back.
    pad: mx.array | None = None
    unpad: mx.array | None = None


@dataclass(frozen=True, slots=True)
class PrefillGroup:
    """Consecutive flat rows that are positions start .. start + rows - 1 of one sequence."""

    rows: int
    table: mx.array  # [nblocks] int32, covering [0, start + rows)
    start: int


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
        return self.logits(x)

    def _qkv(self, L: dict, x: mx.array, pos: mx.array) -> tuple[mx.array, mx.array, mx.array]:
        """Pre-norm, projections, per-head norm (Qwen3) and RoPE for N rows.
        Returns q [N, HQ, D] and k, v [N, n_kv, D]."""
        c = self.cfg
        n = x.shape[0]
        eps = c.rms_norm_eps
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
        return self._rope(q, pos), self._rope(k, pos), v

    def _residual(self, L: dict, x: mx.array, o: mx.array) -> mx.array:
        """Add the attention output o [N, HQ * D] and the MLP to the stream."""
        x = x + _linear(o, L["self_attn.o_proj.weight"])
        h = mx.fast.rms_norm(x, L["post_attention_layernorm.weight"], self.cfg.rms_norm_eps)
        g = _linear(h, L["mlp.gate_proj.weight"])
        u = _linear(h, L["mlp.up_proj.weight"])
        return x + _linear(_swiglu(g, u), L["mlp.down_proj.weight"])

    def logits(self, x: mx.array) -> mx.array:
        """Final norm and output head for hidden rows x [R, hidden]. Returns float32 [R, V]."""
        x = mx.fast.rms_norm(x, self.norm, self.cfg.rms_norm_eps)
        return _linear(x, self.head).astype(mx.float32)

    def extend(self, tokens: mx.array, kv: ContiguousKV) -> mx.array:
        """Run the layers over the next N positions, appending their K and V to `kv`.
        Returns the final hidden states [N, hidden] before the last norm."""
        n = tokens.shape[0]
        pos = mx.arange(kv.length, kv.length + n, dtype=mx.int32)
        x = self.embed[tokens]
        for i, L in enumerate(self.layers):
            q, k, v = self._qkv(L, x, pos)
            K, V = kv.append(i, k, v)
            x = self._residual(L, x, contiguous_attention(q, K, V, self.scale))
        kv.advance(n)
        return x

    def step(
        self,
        tokens: mx.array,
        pos: mx.array,
        slots: mx.array,
        pool: KVPool,
        groups: list[TableGroup | PrefillGroup],
        logit_rows: mx.array | None = None,
        *,
        span: int = 4,
        tg_scores: int = 64,
        tg_wsum: int = 128,
    ) -> mx.array | None:
        """One step on the paged pool, built lazily.

        tokens, pos, slots: [N] int32, one entry per row: input token (may be a lazy array,
        for example the previous step's sampled tokens under lookahead), position in its
        sequence, and the pool slot that position owns. Slots must be unique.
        groups: the attention path of every row; the groups' row counts add up to N and the
        rows are packed in group order.
        logit_rows: flat rows to compute logits for (None: no logits).
        span, tg_scores, tg_wsum: block-table kernel tuning (`paged_attention`).

        Every layer scatters all N rows into the pool before any row reads, so a row sees the
        rows of its own segment through the pool. Returns float32 logits [R, V] or None. The
        caller must evaluate the result together with `pool.arrays()`, once, and keep nothing
        else derived from the pool."""
        c = self.cfg
        n = tokens.shape[0]
        if sum(g.rows for g in groups) != n:
            raise ValueError("attention groups do not cover the rows")
        bs = pool.block_size
        x = self.embed[tokens]
        for i, L in enumerate(self.layers):
            q, k, v = self._qkv(L, x, pos)
            pool.write(i, slots, k, v)
            kp, vp = pool.k(i), pool.v(i)
            outs = []
            r = 0
            for g in groups:
                qg = q[r : r + g.rows]
                r += g.rows
                if isinstance(g, PrefillGroup):
                    o = prefill_attention(qg, kp, vp, g.table, g.start, block_size=bs,
                                          scale=self.scale)  # fmt: skip
                else:
                    b = g.table.shape[0]
                    qb = qg[g.pad] if g.pad is not None else qg.reshape(b, g.qn, *qg.shape[1:])
                    if g.gather:
                        o = gather_attention(qb, kp, vp, g.table, g.lens, g.qlens,
                                             block_size=bs, scale=self.scale)  # fmt: skip
                    else:
                        o = paged_attention(qb, kp, vp, g.table, g.lens, g.qlens,
                                            block_size=bs, scale=self.scale, span=span,
                                            tg_scores=tg_scores, tg_wsum=tg_wsum)  # fmt: skip
                    o = o.reshape(b * g.qn, c.n_heads, c.head_dim)
                    if g.unpad is not None:
                        o = o[g.unpad]
                outs.append(o.reshape(g.rows, c.n_heads * c.head_dim))
            x = self._residual(L, x, outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=0))
        if logit_rows is None:
            return None
        return self.logits(mx.take(x, logit_rows, axis=0))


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
