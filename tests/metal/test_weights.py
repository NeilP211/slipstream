import json

import mlx.core as mx
import pytest
from mhelpers import DEV_MODELS, need_model

from slipstream.backend_mlx import weights

pytestmark = pytest.mark.metal

# Expected geometry, read from the pinned config.json files.
EXPECTED = {
    "smol135": dict(model_type="llama", n_layers=30, n_heads=9, n_kv_heads=3, head_dim=64,
                    hidden_size=576, vocab_size=49152, qk_norm=False, rope_theta=100000.0),
    "smol360": dict(model_type="llama", n_layers=32, n_heads=15, n_kv_heads=5, head_dim=64,
                    hidden_size=960, vocab_size=49152, qk_norm=False, rope_theta=100000.0),
    "qwen3-0.6b": dict(model_type="qwen3", n_layers=28, n_heads=16, n_kv_heads=8, head_dim=128,
                       hidden_size=1024, vocab_size=151936, qk_norm=True, rope_theta=1e6),
}
KV_BYTES = {"smol135": 23040, "smol360": 40960, "qwen3-0.6b": 114688}


@pytest.mark.parametrize("name", DEV_MODELS)
def test_dev_configs_parse(name):
    cfg = weights.load_config(need_model(name))
    for k, v in EXPECTED[name].items():
        assert getattr(cfg, k) == v, k
    assert cfg.tie_word_embeddings
    assert not cfg.attn_bias
    assert cfg.kv_bytes_per_token_bf16 == KV_BYTES[name]
    assert weights.resolve_dtype("auto", cfg) == mx.bfloat16


def test_rope_theta_under_rope_parameters():
    base = json.loads((need_model("qwen3-0.6b") / "config.json").read_text())
    theta = base.pop("rope_theta")
    base.pop("rope_scaling")
    base["rope_parameters"] = {"rope_theta": theta, "rope_type": "default"}
    assert weights.parse_config(base).rope_theta == theta


def test_bad_configs_rejected():
    base = json.loads((need_model("smol135") / "config.json").read_text())
    with pytest.raises(ValueError, match="unsupported"):
        weights.parse_config({**base, "model_type": "gpt2"})
    with pytest.raises(ValueError, match="scaling"):
        weights.parse_config({**base, "rope_scaling": {"rope_type": "linear", "factor": 2.0}})
    with pytest.raises(ValueError, match="rope_theta"):
        weights.parse_config({k: v for k, v in base.items() if k != "rope_theta"})


def test_qwen3_tied_head_equal_before_drop():
    d = need_model("qwen3-0.6b")
    raw = weights.load_raw(d)
    assert "lm_head.weight" in raw
    assert bool(mx.array_equal(raw["lm_head.weight"], raw["model.embed_tokens.weight"]))
    cfg = weights.load_config(d)
    w = weights.load_weights(d, cfg, mx.bfloat16)
    assert "lm_head.weight" not in w
    assert len(w) == len(raw) - 1
    assert all(v.dtype == mx.bfloat16 for v in w.values())


def test_unequal_tied_head_is_an_error():
    cfg = weights.load_config(need_model("smol135"))
    emb = mx.zeros((4, 3))
    with pytest.raises(ValueError, match="differs"):
        weights.apply_tie({"model.embed_tokens.weight": emb, "lm_head.weight": emb + 1}, cfg)


def test_smol_has_no_stored_head_and_casts():
    d = need_model("smol135")
    cfg = weights.load_config(d)
    w = weights.load_weights(d, cfg, mx.float32)
    assert "lm_head.weight" not in w
    assert w["model.embed_tokens.weight"].shape == (49152, 576)
    assert all(v.dtype == mx.float32 for v in w.values())
    n_per_layer = sum(1 for k in w if k.startswith("model.layers.0."))
    assert n_per_layer == 9
    assert len(w) == 2 + 30 * 9
