"""O1: slipstream logits equal mlx-lm logits under teacher forcing.

The mlx-lm reference comes from tools/make_oracle.py, run in a subprocess (so mlx-lm's copy
of the weights is gone before slipstream loads its own) and cached on disk. Every position of
8 wikitext-2 prompts is compared. A position passes if the argmax agrees or the reference's
top-2 margin is below `tau` (a near-tie); near-ties are counted and reported. The free-running
greedy continuation (16 tokens) must match up to the reference's first near-tie.

Gates: float32, max abs logit diff d <= 2e-3 and tau = 1e-2. bfloat16, d <= 2n where n is
mlx-lm's own noise floor (batch 1 against left-padded batch 4), and tau = 2d.
"""

import json
import subprocess
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mhelpers import need_model

from slipstream.backend_mlx import weights
from slipstream.backend_mlx.model import Model, greedy_generate

pytestmark = [pytest.mark.metal, pytest.mark.weights]

ROOT = Path(__file__).resolve().parents[2]
FP32_GATE, FP32_TAU = 2e-3, 1e-2


def oracle_file(name: str, dtype: str) -> Path:
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "make_oracle.py"), "--model", name, "--dtype", dtype],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    last = r.stdout.strip().splitlines()[-1]
    assert last.startswith("oracle: "), r.stdout
    return Path(last.removeprefix("oracle: "))


def ref_logits(z, i: int, logits_dtype: str) -> mx.array:
    a = z[f"logits_{i}"]
    if logits_dtype == "bfloat16":
        return mx.array(a).view(mx.bfloat16).astype(mx.float32)
    return mx.array(a)


def top2_margin(x: mx.array) -> mx.array:
    top = mx.topk(x, 2, axis=-1)
    return mx.max(top, axis=-1) - mx.min(top, axis=-1)


CASES = [
    ("smol135", "float32"),
    ("smol360", "float32"),
    ("qwen3-0.6b", "bfloat16"),
    pytest.param("qwen3-0.6b", "float32", marks=pytest.mark.slow),
]


@pytest.mark.parametrize("name,dtype", CASES)
def test_o1_logits_match_mlx_lm(name, dtype, report):
    path = need_model(name)
    oracle = oracle_file(name, dtype)
    z = np.load(oracle)
    meta = json.loads(str(z["meta"]))
    assert meta["model_sha"] and meta["dtype"] == dtype

    cfg = weights.load_config(path)
    model = Model(cfg, weights.load_weights(path, cfg, weights.resolve_dtype(dtype, cfg)))

    n_prompts = len(meta["prompt_lengths"])
    d_max = 0.0
    per_prompt = []  # (ref argmax, our argmax, ref margin) per position
    for i in range(n_prompts):
        toks = mx.array(z[f"tokens_{i}"])
        t = toks.shape[0]
        ours = model.forward(toks, model.new_cache(), mx.arange(t))
        ref = ref_logits(z, i, meta["logits_dtype"])
        assert ours.shape == ref.shape == (t, cfg.vocab_size)
        d = float(mx.max(mx.abs(ours - ref)))
        assert np.isfinite(d)
        d_max = max(d_max, d)
        ra, oa, rm = mx.argmax(ref, axis=-1), mx.argmax(ours, axis=-1), top2_margin(ref)
        mx.eval(ra, oa, rm)
        per_prompt.append((np.array(ra), np.array(oa), np.array(rm)))
        del ours, ref

    noise = float(meta["noise_floor"])
    if dtype == "float32":
        gate, tau = FP32_GATE, FP32_TAU
    else:
        gate, tau = 2 * noise, 2 * d_max

    positions = sum(len(ra) for ra, _, _ in per_prompt)
    near = sum(int((rm < tau).sum()) for _, _, rm in per_prompt)
    disagree = sum(int((ra != oa).sum()) for ra, oa, _ in per_prompt)
    bad = sum(int(((ra != oa) & (rm >= tau)).sum()) for ra, oa, rm in per_prompt)

    # Free-running greedy continuation, compared up to the reference's first near-tie.
    full_match = 0
    for i in range(n_prompts):
        ref_gen = z[f"gen_{i}"].tolist()
        ref_margin = z[f"gen_margin_{i}"]
        ties = np.flatnonzero(ref_margin < tau)
        cut = int(ties[0]) if len(ties) else len(ref_gen)
        ours = greedy_generate(model, z[f"tokens_{i}"].tolist(), len(ref_gen))
        assert ours[:cut] == ref_gen[:cut], f"prompt {i}: free run diverges before near-tie {cut}"
        full_match += ours == ref_gen

    report(
        f"O1 {name} {dtype}: d={d_max:.3g} (gate {gate:.3g}), mlx-lm noise floor n={noise:.3g}, "
        f"tau={tau:.3g}, near-ties {near}/{positions}, argmax disagreements {disagree} "
        f"(outside near-ties {bad}), free run full match {full_match}/{n_prompts}"
    )
    assert d_max <= gate, f"max abs logit diff {d_max} above gate {gate}"
    assert bad == 0, f"{bad} argmax disagreements outside near-ties"
