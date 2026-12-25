# Results

All numbers here come from the two quiet passes in `results/quiet` (2026-12-22 to 2026-12-24) on one
machine: Apple M2, 16 GB of memory, macOS 26.5.1, [MLX](https://github.com/ml-explore/mlx) 0.32.5,
[mlx-lm](https://github.com/ml-explore/mlx-lm) 0.32.2. They say nothing about
larger models or larger hardware. The protocol, the conditions during the passes and the commands are
in [REPRODUCE.md](REPRODUCE.md); [table T3](figures/T3_environment.md) has versions, model revisions
and checksums. `uv run python bench/figures/check_readme_numbers.py` checks that every number in this
file and in the README is a value in `results/quiet`.

Unless a section says otherwise, the model is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), both MLX engines use its published bfloat16
weights, llama-server ([llama.cpp](https://github.com/ggml-org/llama.cpp)) uses an f16 conversion of the same file, and decoding is greedy.

## The three claims

Three claims were fixed before anything was measured. C1 and C2 have a target, and neither target was met.
C3 is a cost with no target, only a line above which it had to be reported as high.

| Claim | Target or line | Measured | Verdict |
|---|---|---|---|
| C1, request rate at p99 time to first token (TTFT) of 2 s, against the tuned mlx-lm server | at least 1.2x | no valid mlx-lm server run, and no engine's 2 s rate survived confirmation | not established |
| C2, KV memory against mlx-lm | at least 2x less | 2113 MiB against 3689 MiB, ratio 1.75 | fails |
| C3, attention time of the block-table kernel against dense attention, bfloat16 | line at 1.5x on uniform batches of 8 or more | 1.53x to 2.19x on uniform batches of 8 or more; 0.91x and 1.04x on the two mixed batches | above the line |

`uv run python bench/figures/headline.py --results results/quiet` prints these verdicts with the rule
applied to each number.

### C1: request rate (B3, B3i)

Open-loop load over HTTP with [BurstGPT](https://github.com/HPMLL/BurstGPT)-shaped prompt and output lengths. A bracket `[a, b)` means that the
rate search passed at a and failed at b, in requests per second. Every search starts at 0.25 req/s, so "none"
means the engine missed the limit at the lowest rate tried.

| Configuration | p99 TTFT 1 s | 2 s | 4 s | p99 TTFT when the 2 s pass rate was run again |
|---|---|---|---|---|
| slipstream, tuned (1024-token chunks) | [none, 0.250) | [0.386, 0.420) | [0.500, 0.545) | 2.40 s |
| slipstream, default | [none, 0.250) | [0.273, 0.297) | [0.500, 0.545) | 2.37 s |
| slipstream, gather attention, tuned | [none, 0.250) | [0.273, 0.297) | [0.273, 0.297) | 2.15 s |
| llama-server, tuned | [none, 0.250) | [0.354, 0.386) | [0.595, invalid) | 2.67 s |
| llama-server, default | [none, 0.250) | [0.354, 0.386) | [0.386, 0.420) | 2.37 s |
| mlx_lm.server, default and tuned | invalid | invalid | invalid | invalid |

- **No 2 s bracket is confirmed.** The last column is the p99 over the 1500 requests of the confirmation
  runs. Each one is above 2 s, so the 2 s brackets are search results only. The 1 s and 4 s brackets had no
  confirmation runs at all.
- **mlx_lm.server has no valid run.** A rate counts only if at least 99% of its requests return their full
  output. The server's generation thread died with a Metal out-of-memory error in every one of its runs, all
  at 0.25 req/s, and between 2% and 40% of the requests of a run finished. All 7 tuning
  configurations failed too, so "tuned" means only the first one of the grid. A diagnostic run after the pass
  points to the server's prompt cache (see [REPRODUCE.md](REPRODUCE.md#why-the-mlx_lmserver-runs-died)).
- **In process**, mlx-lm's batch generator finished every request on the same schedule. There slipstream's
  search rate over mlx-lm's is at least 1.54 at 2 s, with no upper end because mlx-lm missed 2 s at the
  lowest rate (p99 2.09 s), and 1.41 to 1.68 at 4 s. These are search brackets, against the same untuned
  mlx-lm configuration. They do not establish C1.
- **llama-server, tuned** also has 3 invalid rates, 0.648 req/s and up, so its 4 s bracket has no upper end.

![Time to first token and time per output token against request rate](figures/F3_load.png)

[Table T4](figures/T4_decomposition.md) puts the four MLX configurations side by side. With mlx-lm invalid, the
only comparison it supports is kernel against gather inside slipstream.

### C2: KV memory (B3i, F6)

The same 0.25 req/s schedule in process, prefix cache off:

| Measure | slipstream | mlx-lm |
|---|---|---|
| needed: live tokens times KV bytes per token, peak | 1182.5 MiB | 1123.8 MiB |
| held: live blocks, or the size of the batch cache arrays, peak | 1186.5 MiB | 1792.0 MiB |
| footprint: peak process memory minus memory after model load | 2113.2 MiB | 3689.2 MiB |

The claim was fixed on the footprint row. slipstream's pool counts in full there: 746 blocks, which is 1.1
times the peak need of a first run, with no preemption. The slipstream run also grew swap use by 448 MB.
mlx-lm runs here with a prompt
concurrency of 1, a decode concurrency of 8 and a step of 2048, the first configuration of its tuning grid,
because the tuning runs of its server gave no valid winner. The gap widens with mixed lengths: at batch 32 with one 2048-token prompt and the rest at 128 (B1),
slipstream holds 1101 MiB and mlx-lm 8064 MiB.

![KV memory](figures/F6_memory.png)

### C3: cost of paged attention (B7, B7m, F2)

Attention-only time relative to dense scaled dot-product attention over a contiguous, padded cache. `B8 T1024` is
8 sequences with 1024 tokens of context.

| Shape | bf16 kernel | bf16 gather | fp16 kernel | fp16 gather |
|---|---|---|---|---|
| B1 T1024 | 1.87 | 2.75 | 2.50 | 3.91 |
| B1 T4096 | 2.20 | 3.19 | 1.60 | 2.89 |
| B8 T1024 | 1.53 | 1.99 | 1.30 | 2.10 |
| B8 T2048 | 2.05 | 2.31 | 1.48 | 2.48 |
| B32 T512 | 2.19 | 2.54 | 1.52 | 2.82 |
| B8, 1x4096 + 7x256 | 0.91 | 2.17 | 0.67 | 2.31 |
| B32, 2x2048 + 30x128 | 1.04 | 3.33 | 0.93 | 4.23 |

Decode step inside the real model, ms, median of 3 runs, bf16:

| Shape | mlx-lm | slipstream kernel | slipstream gather |
|---|---|---|---|
| B1 T1024 | 16.23 | 22.28 | 24.42 |
| B1 T4096 | 20.38 | 31.19 | 37.93 |
| B8 T1024 | 48.57 | 67.11 | 80.86 |
| B8 T2048 | 59.22 | 91.94 | 116.65 |
| B8, 1x4096 + 7x256 | 62.86 | 62.85 | 133.31 |
| B32, 2x2048 + 30x128 | 80.11 | 87.36 | 214.34 |
| B32 T512 | 69.56 | not measured | not measured |

- The kernel is faster than gather on every shape and slower than dense on every uniform one. Since it also
  has the higher search rate at 2 s, it stays the default.
- B32 T512 has no slipstream number: no step of that run had all 32 sequences decoding at once.
- **Every B7 and B7m run, all repetitions included, was made with the laptop lid closed.** Two indirect
  checks show no effect of the lid, and they do not cover every shape; see
  [REPRODUCE.md](REPRODUCE.md#conditions-during-the-quiet-passes).
- The mlx-lm runs of B7m crossed the memory limit and grew swap, so its step times may be too high.

![Attention cost per layer](figures/F2_paged_attn.png)

## Throughput against batch size (B1, F1)

Output tokens per second, closed loop, 128 new tokens per request, median of 3 runs. Both MLX engines run with
their default settings.

Uniform prompts of 256 tokens:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| slipstream, kernel | 48.1 | 50.7 | 90.1 | 149.6 | 221.7 | 291.8 |
| slipstream, gather | 45.7 | 48.8 | 87.0 | 137.4 | 196.6 | 243.0 |
| mlx-lm, in process | 62.8 | 60.8 | 109.4 | 189.9 | 290.6 | 377.8 |
| llama-server | 62.8 | 109.1 | 187.6 | 281.8 | 362.9 | 417.5 |

One prompt of 2048 tokens, the rest at 128:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| slipstream, kernel | 29.9 | 41.5 | 74.7 | 128.8 | 214.2 | 318.3 |
| slipstream, gather | 26.3 | 33.1 | 57.3 | 87.0 | 121.8 | 149.2 |
| mlx-lm, in process | 35.9 | 36.8 | 51.5 | 66.1 | 119.6 | 191.2 |
| llama-server | 39.0 | 72.4 | 133.9 | 228.0 | 340.8 | 448.6 |

slipstream is slower than mlx-lm at every uniform batch size and faster at every mixed batch size from 2 up.
llama-server has the highest throughput at every batch size from 2 up in both. The mixed mlx-lm runs went
over the memory limit and grew swap, so mlx-lm may do better there on a machine with more memory.

![Throughput against batch size](figures/F1_throughput.png)

## Time to first token in process (B2, T5)

Seconds, median of 3, by length of the new prompt:

| Engine | State | 64 tokens | 256 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|---|---|
| slipstream, 256-token chunks (default) | idle | 0.044 | 0.128 | 0.496 | 1.111 |
| mlx-lm | idle | 0.083 | 0.175 | 0.578 | 1.369 |
| slipstream, 64-token chunks | 8 decoding | 0.076 | 0.307 | 1.318 | 2.993 |
| slipstream, 256-token chunks (default) | 8 decoding | 0.075 | 0.163 | 0.693 | 1.573 |
| slipstream, 1024-token chunks | 8 decoding | 0.078 | 0.162 | 0.533 | 1.181 |
| mlx-lm | 8 decoding | 0.186 | 0.307 | 0.747 | 1.640 |

Under load, small chunks cost the new request time: with 64-token chunks slipstream is slower than mlx-lm
from 1024 tokens up. B2 does not record what a larger chunk does to the gaps between the tokens of the 8
running sequences.

For 8 prompts submitted together, all first tokens are out after 1.036 s against 4.281 s for mlx-lm (one prompt
of 1024 tokens and seven of 128), and 1.646 s against 10.598 s (one of 2048). That mlx-lm runs its default
settings, which read up to 8 prompts together, padded to the longest. A prompt concurrency of 1 avoids the
padding and was not measured on these shapes, so this is not a comparison with a tuned mlx-lm.

## Prefix cache (B4, F4)

First 200 calls of each [Mooncake](https://github.com/kvcache-ai/Mooncake) trace, lengths divided by 16, one run per arm:

| Trace | Cache | Hit ratio | Prompt tokens computed | TTFT p50 | TTFT p99 |
|---|---|---|---|---|---|
| conversation | on | 3.5% | 167897 | 42.9 s | 71.6 s |
| conversation | off | 0% | 173977 | 45.2 s | 77.5 s |
| toolagent | on | 26.0% | 94070 | 22.4 s | 53.6 s |
| toolagent | off | 0% | 127062 | 35.6 s | 78.1 s |

The calls arrive faster than this machine serves them, so these times are mostly queueing. With one call in
flight the p50 is 0.28 s on conversation and 0.07 s on toolagent (lru, whole pool). On toolagent, 128 cached
blocks give a hit ratio of 21.8% with lru and 17.2% with fifo; 1024 blocks with lru reach 27.2%, the
same as the whole pool. On conversation the cache size does not matter with lru (3.7% at every size).

![Prefix cache](figures/F4_prefix.png)

## Speculative decoding (B5, F5)

Output tokens per second over the same engine without a draft, median of 3, best of K = 2, 4 and 7:

| Pair | Temperature | 1 sequence | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| SmolLM2-135M drafting for SmolLM2-1.7B | 0 | 0.85 | 1.58 | 1.38 | 1.20 | 0.97 |
| the same | 0.8 | 0.91 | 1.64 | 1.30 | 1.05 | 0.90 |
| Qwen3-0.6B drafting for Qwen3-1.7B | 0 | 1.01 | 1.49 | 1.20 | 0.86 | 0.84 |
| the same | 0.8 | 0.81 | 1.09 | 0.96 | 0.85 | 0.72 |

- Picking the best K per cell flatters speculation. F5 and the point files show every K.
- With its best K, speculation helps the SmolLM2 pair from 2 to 8 sequences and the Qwen3 pair at 2
  (at temperature 0 also at 4). At 16 sequences every configuration loses.
- Part of the peak at 2 is a slow baseline. Without a draft, 2 sequences produce no more tokens per second in
  total than 1 (19.8 against 21.7 for SmolLM2-1.7B, 17.3 against 19.7 for Qwen3-1.7B, greedy).
- Acceptance rates are equal in all 3 repetitions because prompts and seeds are fixed. They differ between
  batch sizes because each batch size has its own prompts.

![Speculative decoding](figures/F5_spec.png)

## Ablations (B6, T2)

[Table T2](figures/T2_ablation.md) lists every run. The default engine is the first arm of every switch, so on
Qwen3-0.6B the table holds 12 runs of one configuration: 91.4 to 130.0 output tokens per second and a p99
TTFT of 1.57 to 5.49 s. With 2 runs per arm, only a change larger than that range can be read as an effect.

- Gather instead of the kernel costs throughput: 82.5 and 80.8 against 124.3 and 112.5 tok/s.
- One prompt at a time, a bare loop over a contiguous cache reaches 45.0 tok/s and the engine 38.8.
  The difference includes the scheduler's work per step, not only paging.
- Speculation at K = 4 lowers a batch of 8 on Qwen3-1.7B from 59.0 to 38.8 tok/s.
- Pool dtype, chunked prefill, prefix cache, block size and weight dtype: no arm has both runs outside the
  range, so this pass shows no effect either way.

Limits of this table:

- The open loop runs at 0.386 req/s, a search result that was never confirmed; 11 of the 12 default runs
  miss 2 s there. Near saturation p99 swings widely, so the p99 column says little.
- That rate overloads Qwen3-1.7B (p99 110 s without a draft), so the p99 of the speculation row measures a
  growing queue, not latency.
- The Mac was probably in use during the last two switches: the display was on for 52.2 of the 77.7
  minutes of `block_size` and 23.1 of the 38.9 minutes of `weights`. The slowest runs of the default
  engine are in these two.
- In all 7 switches with an open loop, the default arm's first closed batch was faster than its last. The
  cause was not looked into.

## Correctness

[Table T1](figures/T1_oracles.md) lists the checks O1 to O11 with their tolerances and measured values. All
pass. In short: the reference forward pass gives the same logits as mlx-lm; the paged, batched and
prefix-cached paths match the reference within 1e-3 in float32; greedy speculation gives the same tokens as plain
greedy decoding in float32; sampled speculation matches the exact target distribution.

These are float32 statements where paged reads are involved. In bfloat16 two runs that batch
differently can part at a near-tie, because logits of this size are spaced 0.125 apart.

The suite run after the first pass (2026-12-24) had 702 tests passed, 1 failed and 5 skipped. The failure is
the timing check of the load client (O12), listed below. The skipped tests are the slow ones, which need
`--runslow`. One of them is the exact distribution test on two real models; its last run is
described in [DESIGN.md](DESIGN.md#speculative-decoding-on-mlx).

## What failed, was skipped, or limits these numbers

Failed or not established:

- C1 is not established and C2 misses its target (above).
- **Memory limit.** The runner's limit is 10 GB (9.31 GiB) per process, a budget chosen before the pass for a
  16 GB machine. A point above it is flagged; nothing is stopped, dropped or rerun. 24 points crossed it, at
  10.59 to 12.18 GiB: every mlx_lm.server and llama-server point of the tuning and load runs, and mlx-lm in
  process on B1 mixed and B7m. No slipstream point did (largest 9.17 GiB). Swap use grew during 25 of the
  94 points.
- **Load client timing (O12).** The check fails in some suite runs and passes in others on this machine. In
  the run above, requests reached the mock server later than the 5 ms gate allows, by less than another
  5 ms. That is small against a 2 s limit, but time to first token over HTTP carries the error.
- **Load gate.** The gate was first set at a 1-minute load average of 1.0, which the idle machine never
  reached. It was raised to 2.2 before any quiet point was measured. 93 of the 94 points started above 1.0.

Not run:

- A replay of real BurstGPT arrival times. Arrivals are Poisson; only the lengths come from the trace.
- mlx_lm.server in the time-to-first-token benchmark (B2 runs mlx-lm in process), and llama-server's own
  speculative mode.
- [vllm-metal](https://github.com/vllm-project/vllm-metal). It appears in the README as related work only.
- Automatic choice of the draft length K. It was planned and not built.
- Any repeat of B7 and B7m with the lid open.

## Files

| Item | Content |
|---|---|
| [F1](figures/F1_throughput.png), [F2](figures/F2_paged_attn.png), [F3](figures/F3_load.png) | throughput; attention cost; latency against request rate |
| [F4](figures/F4_prefix.png), [F5](figures/F5_spec.png), [F6](figures/F6_memory.png) | prefix cache; speculation; memory |
| [T1](figures/T1_oracles.md), [T2](figures/T2_ablation.md), [T3](figures/T3_environment.md) | correctness checks; ablations; environment and checksums |
| [T4](figures/T4_decomposition.md), [T5](figures/T5_ttft.md) | MLX configurations on the load test; time to first token |
| `results/quiet/full/` | one JSON per point, with the environment at its start and end |
