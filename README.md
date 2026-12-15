# slipstream

A small LLM inference engine written on MLX: its own forward pass over standard safetensors
checkpoints, a paged KV cache, continuous batching, prefix caching and speculative decoding.
Work in progress; nothing below the setup steps exists yet, and no performance numbers are reported.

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
