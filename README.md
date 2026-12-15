# slipstream

A small LLM inference engine written on MLX: its own forward pass over standard safetensors
checkpoints, a paged KV cache, continuous batching, prefix caching and speculative decoding.
Work in progress. What exists today: model fetch, a batch-1 reference forward pass (SmolLM2,
Qwen3) checked against mlx-lm, greedy generation, the block allocator, prefix index and scheduler
(simulated only), and the paged KV pool with its block-table attention kernel. The pool and kernel
are not wired into the forward pass yet. The only performance numbers so far are provisional
micro-benchmarks, labelled as such below.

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

## Paged KV pool and attention kernel

`backend_mlx/kvpool.py` holds one K and one V array per layer, `[n_kv, blocks * block_size,
head_dim]`, allocated once and written in place by slot index. `paged_attention` in
`backend_mlx/attention.py` reads K and V through a per-sequence block table with two JIT Metal
kernels (`mx.fast.metal_kernel`: scores, then a weighted sum of V) and a softmax between them. It
serves one to a few query rows per sequence (decode, and later speculative verify), does all
arithmetic in float32, and never touches padding.

Checks (`make test`, local only since hosted runners have no Metal):

- `tests/metal/test_kernel_vs_sdpa.py`: the kernel against fused SDPA on the same data, with ragged
  lengths, fragmented tables, 1 to 5 query rows, GQA and non-GQA shapes, float32, float16 and
  bfloat16, and NaN in every slot the kernel must not read. float32 inputs agree within 1e-5;
  half-precision inputs within 1e-4 before the output cast and within 2 units in the last place
  after it. A second reference written as float64 loops shares no code with MLX attention.
- `tests/metal/test_pool_inplace.py`: 40 decode steps on a 64 MB and a 1 GB pool. A pool that gets
  copied instead of updated in place would show up as step time or peak memory growing with pool
  size; a control test forces such a copy and checks that the measurement sees it.
- `tests/metal/test_pool_dtype.py`: what a float16 pool does to bfloat16 K and V captured from
  qwen3-0.6b.

Pool dtype. Metal has no native bfloat16, and the kernel is slower on a bfloat16 pool than on a
float16 one. `bench/micro/kernel_dtype.py` times an 8-layer decode step (attention plus the K and V
write, no linear layers, Qwen3-0.6B attention shape, 200 interleaved steps) for bfloat16 weights:

| Shape | dense SDPA, bf16 | kernel, bf16 pool | kernel, fp16 pool |
|---|---|---|---|
| B8 T1024 | 4.02 ms | 7.72 ms (1.92x) | 5.84 ms (1.45x) |
| B32 T512 | 9.09 ms | 17.16 ms (1.89x) | 12.43 ms (1.37x) |
| B8, 1x4096 + 7x256 | 9.71 ms | 8.24 ms (0.85x) | 6.55 ms (0.67x) |

Median step time; ratios are against dense. PROVISIONAL: measured on 2026-12-15 on an M2 that was
running other jobs (load average near 8); see `results/provisional/kernel_dtype.json` for
quartiles. Dense here is a left-padded contiguous cache, so the paged kernel loses on uniform
batches and wins on the ragged one, where dense attends over padding.

The float16 pool is faster, but it is not exact: of 102.8 million K and V values captured from
qwen3-0.6b over 8 wikitext prompts, 1,032 are smaller than 2**-17 in magnitude and change by up to
3e-8 when stored as float16 (none is out of range). The rule set before measuring was that the
float16 pool becomes the default only if it changes no value, so the default pool dtype is the
weight dtype, and `KVPool(..., dtype=mx.float16)` stays available as an option.

```
uv run python bench/micro/kernel_dtype.py --out results/provisional/kernel_dtype.json
```

## Gather paths and attention micro-benchmark

Two more read paths in `backend_mlx/attention.py`, both `mx.take` of the needed pool slots followed by
fused SDPA:

- `gather_attention`: batched, for several query rows per sequence. It gathers every sequence's
  context into a padded `[B, n_kv, T, D]` copy and applies a bool mask. Same contract as
  `paged_attention`, so it is also the `attn_mode=gather` ablation for decode.
- `prefill_attention`: one prefill chunk at a time. It gathers the context plus the chunk and
  uses `mask="causal"`, which MLX aligns lower right when there are fewer queries than keys.

`tests/metal/test_gather_paths.py` checks both through fragmented tables against SDPA on a dense
copy of the same data, and the causal prefill against an explicit lower-right mask (float32, max
abs diff at most 1e-6).

`bench/micro/paged_attn.py` times one decode step of a Qwen3-0.6B-shaped stack (q, k, v and output
projections, K/V write, attention; 8 layers, 4 for the largest padded shape) in five variants
interleaved round by round: no attention, dense SDPA over a left-padded contiguous cache, gather,
kernel, and a hybrid that keeps each sequence's partial last block in a contiguous tail buffer.
The attention-only cost is a variant's step time minus the no-attention step in the same round.
Median of 200 rounds after 20 warm-ups, attention-only cost relative to dense:

| Shape | fp16 gather | fp16 kernel | fp16 hybrid | bf16 gather | bf16 kernel | bf16 hybrid |
|---|---|---|---|---|---|---|
| B1 T1024 | 2.86 | 1.89 | 1.95 | 3.16 | 2.73 | 2.67 |
| B1 T4096 | 2.92 | 1.56 | 1.59 | 3.02 | 2.94 | 2.85 |
| B8 T1024 | 2.17 | 1.22 | 1.18 | 2.09 | 1.53 | 1.53 |
| B8 T2048 | 2.60 | 1.48 | 1.42 | 2.39 | 1.84 | 1.80 |
| B32 T512 | 2.84 | 1.46 | 1.39 | 2.67 | 2.01 | 1.96 |
| B8, 1x4096 + 7x256 | 2.28 | 0.65 | 0.58 | 2.35 | 0.84 | 0.78 |
| B32, 2x2048 + 30x128 | 4.42 | 0.98 | 0.96 | 3.71 | 1.11 | 1.08 |

The pool has the same dtype as the weights in each column. PROVISIONAL: measured on 2026-12-15 on
an M2 running other jobs (load average 8 at the start and far higher by the end); quartiles and
absolute times are in `results/provisional/paged_attn.json`. The hybrid's step never flushes a
full tail block into the pool, so its numbers are a lower bound on its cost.

The same script sweeps query rows per sequence (QN 1, 2, 5, 9) on B8 T1024 and B8 1x4096 + 7x256.
The kernel's cost grows with QN while the gather is paid once per call. Kernel over gather,
summed over both shapes:

| Pool dtype | QN 1 | QN 2 | QN 5 | QN 9 |
|---|---|---|---|---|
| float16 | 0.35 | 0.50 | 0.83 | 1.17 |
| bfloat16 | 0.51 | 0.85 | 1.25 | 1.55 |

`kernel_max_q`, the largest row count still sent to the kernel, is therefore 5 for a float16 pool
and 2 for a bfloat16 pool (`default_kernel_max_q` in attention.py).

```
uv run python bench/micro/paged_attn.py --out results/provisional/paged_attn.json
```
