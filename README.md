# slipstream

A small LLM inference engine written on MLX: its own forward pass over standard safetensors
checkpoints, a paged KV cache, continuous batching, prefix caching and speculative decoding.
Work in progress. What exists today: model fetch, a batch-1 reference forward pass (SmolLM2,
Qwen3) checked against mlx-lm, and greedy generation. The paged cache, scheduler and the rest are
not built yet, and no performance numbers are reported.

## Setup

Requires Apple silicon for the engine itself. The pure-Python core and its tests also run on Linux.

```
uv sync
uv run slipstream fetch --set dev     # smol135, smol360, qwen3-0.6b, wikitext-2 test split (about 2.5 GB)
make test lint dashcheck
```

`models.toml` pins every model and data file to a full Hugging Face revision with its size and
sha256 (regenerate with `uv run python tools/pin_models.py`). `slipstream fetch` downloads into
`~/.cache/slipstream/` (override with `SLIPSTREAM_CACHE`), resumes partial files, and refuses any
file whose size or sha256 does not match. A second run only rehashes what is on disk.

| Name | Hugging Face repo | Set | License |
|---|---|---|---|
| smol135 | HuggingFaceTB/SmolLM2-135M-Instruct | dev | apache-2.0 |
| smol360 | HuggingFaceTB/SmolLM2-360M-Instruct | dev | apache-2.0 |
| qwen3-0.6b | Qwen/Qwen3-0.6B | dev | apache-2.0 |
| wikitext2-test | Salesforce/wikitext (wikitext-2-raw-v1 test split) | dev | cc-by-sa-3.0, gfdl |
| qwen3-1.7b | Qwen/Qwen3-1.7B | bench | apache-2.0 |
| smol1.7b | HuggingFaceTB/SmolLM2-1.7B-Instruct | bench | apache-2.0 |

## Reference forward pass

```
uv run slipstream generate --model smol135 --prompt "The capital of France is" --max-tokens 8 --print-ids
```

`backend_mlx/model.py` runs the transformer on a flat `[N, hidden]` token batch with per-row RoPE
positions; this version serves one sequence over a contiguous K and V cache (`attention.py`) and
is the reference the paged paths will be tested against. Weights are the original safetensors,
loaded with `mx.load` into a plain dict; a stored tied head is checked equal to the embedding and
dropped. Only `--temperature 0` is implemented so far.

Logits oracle (O1): `tools/make_oracle.py` runs mlx-lm in a subprocess on 8 wikitext-2 test prompts
(64 to 512 tokens) and caches its logits at every position, its greedy continuations, and its own
noise floor (batch 1 against left-padded batch 4) under `~/.cache/slipstream/oracle/`.
`tests/metal/test_logits_oracle.py` compares slipstream to that reference under teacher forcing and
prints the measured deviation, noise floor and near-tie count. Gates: float32 max abs logit diff
at most 2e-3; bfloat16 at most twice mlx-lm's noise floor. Metal tests run locally with `make test`
(CI runs only `tests/core` on Linux).
