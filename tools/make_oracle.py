"""mlx-lm reference outputs (the logits oracle, O1).

Default mode: build or reuse the cached reference for one model and dtype, then print
`oracle: <path>` as the last line. The cache file is an uncompressed npz under
`~/.cache/slipstream/oracle/`, keyed by the model's safetensors sha256, the dtype and the
mlx-lm version. It holds, for 8 wikitext-2 test prompts of 64 to 512 tokens:
  tokens_i      int32 [T]          prompt token ids (mlx-lm tokenizer, no special tokens)
  logits_i      [T, V]             mlx-lm batch-1 logits at every position (float32, or the
                                   raw bfloat16 bits as uint16 when the dtype is bfloat16)
  gen_i         int32 [G]          mlx-lm greedy continuation (generate_step) of the prompt
  gen_margin_i  float32 [G]        top-2 logit margin at each of those greedy steps
  noise_i       float32 scalar     max abs logit diff of mlx-lm batch 1 against mlx-lm
                                   left-padded batch 4 (prompts 0-3 and 4-7 batched)
  meta          json string
The noise floor `n` is the max of noise_i.

`--generate` mode: greedy generation through mlx_lm.generate.generate_step, printing the ids.

Runs only on Apple silicon with the dev dependencies (mlx-lm, pyarrow) installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

from slipstream import fetch

PROMPT_LENGTHS = (64, 96, 128, 160, 192, 256, 384, 512)
PROMPT_STRIDE = 4096  # token offset between prompt windows in the tokenized test split
GEN_TOKENS = 16
FORMAT = "v2"
DTYPE_NAMES = ("float32", "bfloat16", "float16")


def artifact(name: str) -> fetch.Artifact:
    for a in fetch.load_manifest(fetch.default_manifest()):
        if a.name == name:
            return a
    raise SystemExit(f"unknown artifact {name!r}")


def model_sha(name: str) -> str:
    art = artifact(name)
    shas = sorted(f.sha256 for f in art.files if f.path.endswith(".safetensors"))
    return hashlib.sha256("".join(shas).encode()).hexdigest()


def oracle_path(name: str, dtype: str) -> Path:
    ver = metadata.version("mlx-lm")
    key = f"{name}-{dtype}-{model_sha(name)[:12]}-mlxlm{ver}-{FORMAT}.npz"
    return fetch.cache_root() / "oracle" / key


def wikitext_text() -> str:
    import pyarrow.parquet as pq

    art = artifact("wikitext2-test")
    path = fetch.artifact_dir(art, fetch.cache_root()) / art.files[0].path
    rows = pq.read_table(path).column("text").to_pylist()
    return "".join(rows)


def prompt_windows(ids: list[int]) -> list[list[int]]:
    need = PROMPT_STRIDE * (len(PROMPT_LENGTHS) - 1) + max(PROMPT_LENGTHS)
    if len(ids) < need:
        raise SystemExit(f"wikitext too short: {len(ids)} tokens, need {need}")
    return [ids[i * PROMPT_STRIDE : i * PROMPT_STRIDE + n] for i, n in enumerate(PROMPT_LENGTHS)]


def load_mlx_lm(name: str, dtype: str):
    import mlx.core as mx
    from mlx_lm import load

    path = fetch.cache_root() / "models" / name
    model, tok = load(str(path))
    if dtype != "auto":
        model.set_dtype(getattr(mx, dtype))
    mx.eval(model.parameters())
    return model, tok


def top2_margin(logits) -> float:
    import mlx.core as mx

    top = mx.topk(logits.astype(mx.float32), 2)
    return float(mx.max(top) - mx.min(top))


def build(name: str, dtype: str, out: Path) -> None:
    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.models.cache import BatchKVCache

    t0 = time.perf_counter()
    model, tok = load_mlx_lm(name, dtype)
    prompts = prompt_windows(tok.encode(wikitext_text(), add_special_tokens=False))
    store: dict[str, np.ndarray] = {}
    refs = []
    for i, p in enumerate(prompts):
        logits = model(mx.array(p, dtype=mx.int32)[None])[0]
        mx.eval(logits)
        refs.append(logits)
        store[f"tokens_{i}"] = np.array(p, dtype=np.int32)
        if logits.dtype == mx.bfloat16:
            store[f"logits_{i}"] = np.array(logits.view(mx.uint16))
        else:
            store[f"logits_{i}"] = np.array(logits.astype(mx.float32))
        # Greedy free run through mlx-lm's generate_step; a logits processor records the
        # top-2 margin of the raw logits at each step.
        margins: list[float] = []

        def record(_tokens, logits, margins=margins):
            margins.append(top2_margin(logits[0]))
            return logits

        steps = generate_step(
            mx.array(p, dtype=mx.int32), model, max_tokens=GEN_TOKENS, logits_processors=[record]
        )
        gen = [int(t) for t, _ in steps]
        # generate_step computes one step ahead, so the processor may run once more.
        assert len(gen) == GEN_TOKENS and len(margins) >= GEN_TOKENS
        del margins[GEN_TOKENS:]
        store[f"gen_{i}"] = np.array(gen, dtype=np.int32)
        store[f"gen_margin_{i}"] = np.array(margins, dtype=np.float32)
    for g in range(0, len(prompts), 4):
        group = prompts[g : g + 4]
        tmax = max(len(p) for p in group)
        pads = [tmax - len(p) for p in group]
        rows = [[0] * pad + p for pad, p in zip(pads, group, strict=True)]
        batch = mx.array(rows, dtype=mx.int32)
        caches = [BatchKVCache(pads) for _ in range(len(model.layers))]
        logits = model(batch, cache=caches)
        for j, pad in enumerate(pads):
            i = g + j
            diff = mx.max(mx.abs(logits[j, pad:].astype(mx.float32) - refs[i].astype(mx.float32)))
            store[f"noise_{i}"] = np.array(float(diff.item()), dtype=np.float32)
        del logits, caches
    noise = max(float(store[f"noise_{i}"]) for i in range(len(prompts)))
    if not np.isfinite(noise):
        raise SystemExit(f"noise floor is not finite: {noise}")
    meta = {
        "model": name,
        "dtype": dtype,
        "model_sha": model_sha(name),
        "revision": artifact(name).revision,
        "mlx_lm": metadata.version("mlx-lm"),
        "mlx": metadata.version("mlx"),
        "prompt_lengths": list(PROMPT_LENGTHS),
        "prompt_stride": PROMPT_STRIDE,
        "gen_tokens": GEN_TOKENS,
        "logits_dtype": "bfloat16" if refs[0].dtype == mx.bfloat16 else "float32",
        "noise_floor": noise,
        "format": FORMAT,
    }
    store["meta"] = np.array(json.dumps(meta))
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp.npz")
    np.savez(tmp, **store)
    tmp.replace(out)
    print(f"built {out.name}: noise floor {noise:.4g} in {time.perf_counter() - t0:.1f} s")


def generate(name: str, dtype: str, prompt: str, max_tokens: int) -> list[int]:
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    model, tok = load_mlx_lm(name, dtype)
    ids = tok.encode(prompt)
    out: list[int] = []
    eos = set(tok.eos_token_ids)
    for t, _ in generate_step(mx.array(ids, dtype=mx.int32), model, max_tokens=max_tokens):
        t = int(t)
        if t in eos:
            break
        out.append(t)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--dtype", default="auto", choices=("auto", *DTYPE_NAMES))
    ap.add_argument("--generate", action="store_true", help="greedy-generate from --prompt")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--rebuild", action="store_true", help="rebuild even if cached")
    args = ap.parse_args(argv)
    if args.generate:
        if args.prompt is None:
            ap.error("--generate needs --prompt")
        ids = generate(args.model, args.dtype, args.prompt, args.max_tokens)
        print("ids: " + " ".join(map(str, ids)))
        return 0
    if args.dtype == "auto":
        ap.error("the oracle needs an explicit --dtype")
    path = oracle_path(args.model, args.dtype)
    if args.rebuild or not path.exists():
        build(args.model, args.dtype, path)
    print(f"oracle: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
