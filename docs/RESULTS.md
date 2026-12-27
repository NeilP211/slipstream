# Results

These are the results of the registered study, the one whose claims, targets and protocol were fixed before
anything was measured: two quiet passes in `results/quiet` (2026-12-22 to 2026-12-24) on one machine: Apple
M2, 16 GB of memory, macOS 26.5.1, [MLX](https://github.com/ml-explore/mlx) 0.32.5,
[mlx-lm](https://github.com/ml-explore/mlx-lm) 0.32.2. They say nothing about larger models or larger
hardware. A follow-up pass of 2026-12-26 and 2026-12-27 repeated two parts under changed conditions, on the
same machine and versions. Its numbers come from `results/followup`, are called follow-up wherever they
appear, and change no verdict of the registered study.

The protocol, the conditions during the passes and the commands are in [REPRODUCE.md](REPRODUCE.md); [table
T3](figures/T3_environment.md) has versions, model revisions and checksums. `uv run python
bench/figures/check_readme_numbers.py` recomputes every number in this file, in the README and in the results
of [FOLLOWUP.md](FOLLOWUP.md) from its source in the two result folders, and fails on a number that has none.

Unless a section says otherwise, the model is [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), both MLX
engines use its published bfloat16 weights, llama-server
([llama.cpp](https://github.com/ggml-org/llama.cpp)) uses an f16 conversion of the same file, and decoding
is greedy.

## The three claims

Three claims were fixed before anything was measured. C1 and C2 have a target, and neither target was met.
C3 is a cost with no target, only a line above which it had to be reported as high.

| Claim | Target or line | Measured | Verdict |
|---|---|---|---|
| C1, request rate at p99 time to first token (TTFT) of 2 s, against the tuned mlx-lm server | at least 1.2x | no valid mlx-lm server run, and no engine's 2 s rate survived confirmation | not established |
| C2, KV memory against mlx-lm | at least 2x less | 2113 MiB against 3689 MiB, ratio 1.75 | fails |
| C3, time of the attention path with the block-table kernel against a dense cache, bfloat16 | line at 1.5x on uniform batches of 8 or more | 1.53x to 2.19x on uniform batches of 8 or more; 0.91x and 1.04x on the two mixed batches | above the line |

`uv run python bench/figures/headline.py --results results/quiet` prints these verdicts with the rule
applied to each number.

### Follow-up to C1 and C3

Not part of the registered study. The follow-up was designed on 2026-12-26 with all results below known, and
its design was committed before any of its numbers existed. [FOLLOWUP.md](FOLLOWUP.md) has the design, every
number and the conditions; `uv run python bench/followup_report.py` prints them.

| Claim | Changed in the follow-up | Registered | Follow-up |
|---|---|---|---|
| C1 | mlx_lm.server runs with `--prompt-cache-size 0`; new draws of requests; every rate is judged by the confirmation rule, without a search before it | not established | established: slipstream passes at 0.386 req/s, mlx_lm.server fails at 0.250, ratio at least 1.54 (target 1.2) |
| C3 | lid open, 3 runs per dtype instead of one | 1.53x to 2.19x on uniform batches of 8 or more | 1.53x to 1.82x; the registered verdict stays |

- **slipstream's pass is narrow.** At 0.386 req/s its p99 TTFT is 1.998 s (95% interval 1.75 to 2.13 s), with
  15 of 1500 requests over 2 s, the most that still passes. On the registered draws the same rate failed with
  2.40 s. mlx_lm.server's fail at 0.250 req/s is clear: 2.68 s (2.31 to 3.18 s).
- **The baseline does not run its default.** With its default prompt cache the server failed in every
  registered run, and the follow-up did not try that configuration again.
- slipstream's tokens came more slowly, 59 ms each at 0.386 req/s against 42 ms for mlx_lm.server at 0.250.
- C2 was not repeated.

The rest of this document is the registered study; where it mentions the follow-up, it says so.

### C1: request rate (B3, B3i)

Open-loop load over HTTP with [BurstGPT](https://github.com/HPMLL/BurstGPT)-shaped prompt and output
lengths. A bracket `[a, b)` means that the rate search passed at a and failed at b, in requests per second.
Every search starts at 0.25 req/s, so "none" means the engine missed the limit at the lowest rate tried. A
bracket is what one search found. It would count as a sustained rate only if both of its ends gave the same
verdict again in 3 confirmation runs of 500 requests each, and none did.

| Configuration | p99 TTFT 1 s | 2 s | 4 s | p99 TTFT when the 2 s pass rate was run again |
|---|---|---|---|---|
| slipstream, tuned (1024-token chunks) | [none, 0.250) | [0.386, 0.420) | [0.500, 0.545) | 2.40 s |
| slipstream, default | [none, 0.250) | [0.273, 0.297) | [0.500, 0.545) | 2.37 s |
| slipstream, gather attention, tuned with the kernel | [none, 0.250) | [0.273, 0.297) | [0.273, 0.297) | 2.15 s |
| llama-server, tuned | [none, 0.250) | [0.354, 0.386) | [0.595, invalid) | 2.67 s |
| llama-server, default | [none, 0.250) | [0.354, 0.386) | [0.386, 0.420) | 2.37 s |
| mlx_lm.server, default and tuned | invalid | invalid | invalid | invalid |

- **No 2 s bracket is confirmed.** The last column is the p99 over the 1500 requests of the confirmation
  runs. Each one is above 2 s, so the 2 s brackets are search results only. The 1 s and 4 s brackets had no
  confirmation runs at all. `results/quiet/full/b3/verdict.json` therefore holds no rate ratio between
  slipstream and any other engine.
- **mlx_lm.server has no valid run.** A rate counts only if at least 99% of its requests return their full
  output. The server's generation thread died with a Metal out-of-memory error in every one of its runs, all
  at 0.25 req/s, and between 2% and 40% of the requests of a run finished. All 7 tuning configurations
  failed too, so there was no tuning winner, and the row called tuned ran the first one of the grid. In a
  diagnostic after the pass the server did not fail with its prompt cache off (see
  [REPRODUCE.md](REPRODUCE.md#the-mlx_lmserver-runs-with-and-without-the-prompt-cache)).
- **Tuning ran at different rates.** Each engine was tuned at the last rate its default configuration
  passed: 0.5 req/s for llama-server. slipstream's default missed 2 s at the lowest rate (p99 2.03 s at 0.25
  req/s) and mlx_lm.server crashed there, so both were tuned at that rate, which neither had passed. The
  gather row was not tuned on its own; it takes the configuration that won with the kernel.
- **In process**, mlx-lm's batch generator finished every request on the same schedule. There slipstream's
  search rate over mlx-lm's is at least 1.54 at 2 s, with no upper end because mlx-lm missed 2 s at the
  lowest rate (p99 2.09 s), and 1.41 to 1.68 at 4 s. These are search brackets, against the same untuned
  mlx-lm configuration. They do not establish C1.
- **llama-server, tuned** also has 3 invalid rates, 0.648 req/s and up, so its 4 s bracket has no upper end.
- **Requests were sent late, usually by little.** Over the 28000 requests of the 78 valid HTTP runs the delay
  between the scheduled time and the send was 2.12 ms at the median and 3.88 ms at p99; 127 requests were
  more than 5 ms late, the latest 903 ms. Time to first token counts from the send, so it leaves this delay
  out. Counted from the scheduled time, no verdict at any rate changes, and the p99 of slipstream's
  confirmation runs is 2.40 s as before.
- **Prompt lengths match.** On the 2000 requests that more than one engine answered, all report the same
  prompt length.

![Time to first token and time per output token against request rate](figures/F3_load.png)

[Table T4](figures/T4_decomposition.md) puts the four MLX configurations side by side. With mlx-lm invalid,
the only comparison it supports is kernel against gather inside slipstream.

The rate files of the first pass store a throughput that divides the timed tokens by a clock started before
the 20 warm-up requests. `results/quiet/derived.json` has it with the clock started at the first timed
request: 72.0 instead of 67.7 output tokens per second for slipstream, tuned, at 0.386 req/s. No table here
uses either number, and latencies are not affected.

### C2: KV memory (B3i, F6)

The same 0.25 req/s schedule in process, prefix cache off. The peaks cover the whole run, 20 warm-up requests
and 300 timed ones:

| Measure | slipstream | mlx-lm |
|---|---|---|
| needed: live tokens times KV bytes per token, peak | 1182.5 MiB | 1123.8 MiB |
| held: live blocks, or the size of the batch cache arrays, peak | 1186.5 MiB | 1792.0 MiB |
| footprint: peak process memory minus memory after model load | 2113.2 MiB | 3689.2 MiB |

The claim was fixed on the footprint row. slipstream's pool counts in full there: 746 blocks, which is 1.1
times the peak need of a first run, with no preemption. The slipstream run also grew swap use by 448 MB.
mlx-lm runs here with a prompt concurrency of 1, a decode concurrency of 8 and a step of 2048, the first
configuration of its tuning grid, because the tuning runs of its server gave no valid winner. The gap widens
with mixed lengths: at batch 32 with one 2048-token prompt and the rest at 128 (B1), slipstream holds 1101
MiB and mlx-lm 8064 MiB.

![KV memory](figures/F6_memory.png)

### C3: cost of paged attention (B7, B7m, F2)

Time of the attention path relative to the same path over a contiguous, padded cache with MLX's own
attention. The attention path is what a step takes beyond the same step without attention: the K and V
projections, the write into the cache, and the read. So these ratios are not those of the kernel alone; the
projections, the same in every column, pull them toward 1. `B8 T1024` is 8 sequences with 1024 tokens of
context.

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

| Shape | mlx-lm (over budget) | slipstream kernel | slipstream gather |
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
- B32 T512 has no slipstream number. With 64 output tokens the first sequences finish while the last prompts
  are still being read, so only four steps produced a token for all 32. That leaves three gaps between
  steps, and the benchmark drops the first four gaps of every run as warm-up. A longer output would make
  this shape measurable.
- **Every B7 and B7m run of the registered study, all repetitions included, was made with the laptop lid
  closed.** Two indirect comparisons gave similar timings with the lid open, but they differ in more than the
  lid and cannot rule out an effect; see [REPRODUCE.md](REPRODUCE.md#conditions-during-the-quiet-passes). The
  follow-up ran both again with the lid open. At batch 1 the decode step changed by at most 2%, and on
  batches of 8 or more the kernel's took 0.85 to 0.90 of the time above
  ([tables](FOLLOWUP.md#c3-the-verdict-does-not-move)).
- The mlx-lm runs of B7m went over the memory budget (10.78 to 10.83 GiB against 9.31) and grew swap, so its
  step times may be too high.

![Attention cost per layer](figures/F2_paged_attn.png)

## Throughput against batch size (B1, F1)

Output tokens per second, closed loop, 128 new tokens per request, median of 3 runs. slipstream runs with the
prefix cache off and a pool sized for each batch, otherwise with its default settings; mlx-lm runs with its
defaults.

**The llama-server rows are not like for like.** The MLX engines read the same prompts and ran inside the
benchmark process. llama-server ran as an HTTP server and got other windows of the same text: the prompt
lengths match, but none of its 126 prompts is one of theirs. Its rows are measured values and a rough
reference. The benchmark now gives every engine the same prompts and stores a hash of them; llama-server has
not been measured again since.

Uniform prompts of 256 tokens:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| slipstream, kernel | 48.1 | 50.7 | 90.1 | 149.6 | 221.7 | 291.8 |
| slipstream, gather | 45.7 | 48.8 | 87.0 | 137.4 | 196.6 | 243.0 |
| mlx-lm, in process | 62.8 | 60.8 | 109.4 | 189.9 | 290.6 | 377.8 |
| llama-server (HTTP, other prompts) | 62.8 | 109.1 | 187.6 | 281.8 | 362.9 | 417.5 |

One prompt of 2048 tokens, the rest at 128:

| Batch | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| slipstream, kernel | 29.9 | 41.5 | 74.7 | 128.8 | 214.2 | 318.3 |
| slipstream, gather | 26.3 | 33.1 | 57.3 | 87.0 | 121.8 | 149.2 |
| mlx-lm, in process (over budget) | 35.9 | 36.8 | 51.5 | 66.1 | 119.6 | 191.2 |
| llama-server (HTTP, other prompts) | 39.0 | 72.4 | 133.9 | 228.0 | 340.8 | 448.6 |

slipstream is slower than mlx-lm at every uniform batch size and faster at every mixed batch size from 2 up.
llama-server shows the highest throughput at every batch size from 2 up in both, on its own prompts. All 3
mixed mlx-lm runs went over the memory budget (10.59 to 10.78 GiB against 9.31) and grew swap, so mlx-lm may
do better there on a machine with more memory.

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

For 8 prompts submitted together, all first tokens are out after 1.036 s against 4.281 s for mlx-lm (one
prompt of 1024 tokens and seven of 128), and 1.646 s against 10.598 s (one of 2048). That mlx-lm runs its
default settings, which read up to 8 prompts together, padded to the longest. A prompt concurrency of 1
avoids the padding and was not measured on these shapes, so this is not a comparison with a tuned mlx-lm.

## Prefix cache (B4, F4)

First 200 calls of each [Mooncake](https://github.com/kvcache-ai/Mooncake) trace, lengths divided by 16, one
run per arm:

| Trace | Cache | Hit ratio | Prompt tokens computed | TTFT p50 | TTFT p99 |
|---|---|---|---|---|---|
| conversation | on | 3.5% | 167897 | 42.9 s | 71.6 s |
| conversation | off | 0% | 173977 | 45.2 s | 77.5 s |
| toolagent | on | 26.0% | 94070 | 22.4 s | 53.6 s |
| toolagent | off | 0% | 127062 | 35.6 s | 78.1 s |

The calls arrive faster than this machine serves them, so these times are mostly queueing. With one call in
flight the p50 is 0.28 s on conversation and 0.07 s on toolagent (lru, whole pool). On toolagent, 128 cached
blocks give a hit ratio of 21.8% with lru and 17.2% with fifo; 1024 blocks with lru reach 27.2%, the same as
the whole pool. On conversation the cache size does not matter with lru (3.7% at every size).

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
- With its best K, speculation helps the SmolLM2 pair from 2 to 8 sequences and the Qwen3 pair at 2 (at
  temperature 0 also at 4). With 1 sequence the best is 1.01. At 16 sequences every configuration loses.
- Part of the peak at 2 is a slow baseline. Without a draft, 2 sequences produce no more tokens per second
  in total than 1 (19.8 against 21.7 for SmolLM2-1.7B, 17.3 against 19.7 for Qwen3-1.7B, greedy).
- Acceptance rates are equal in all 3 repetitions because prompts and seeds are fixed. They differ between
  batch sizes because each batch size has its own prompts.

![Speculative decoding](figures/F5_spec.png)

## Ablations (B6, T2)

[Table T2](figures/T2_ablation.md) lists every run. The first arm of every switch is the same reference
configuration: the tuned one, which reads prompts in 1024-token chunks where the engine's default is 256. So
on Qwen3-0.6B the table holds 12 runs of one configuration: 91.4 to 130.0 output tokens per second and a p99
TTFT of 1.57 to 5.49 s. With 2 runs per arm, only a change larger than that range can be read as an effect.

- Gather instead of the kernel costs throughput: 82.5 and 80.8 against 124.3 and 112.5 tok/s.
- One prompt at a time, a bare loop over a contiguous cache reaches 45.0 tok/s and the engine 38.8. The
  difference includes the scheduler's work per step, not only paging.
- Speculation at K = 4 lowers a batch of 8 on Qwen3-1.7B from 59.0 to 38.8 tok/s.
- Pool dtype, chunked prefill, prefix cache, block size and weight dtype: no arm has both runs outside the
  range, so this pass shows no effect either way.

Limits of this table:

- The open loop runs at 0.386 req/s, a search result that was never confirmed; 11 of the 12 reference runs
  miss 2 s there. Near saturation p99 swings widely, so the p99 column says little.
- That rate overloads Qwen3-1.7B (p99 110 s without a draft), so the p99 of the speculation row measures a
  growing queue, not latency.
- The Mac was probably in use during the last two switches: the display was on for 52.2 of the 77.7 minutes
  of `block_size` and 23.1 of the 38.9 minutes of `weights`. The slowest runs of the reference arm are in
  these two.
- In all 7 switches with an open loop, the reference arm's first closed batch was faster than its last. The
  cause was not looked into.

## Correctness

[Table T1](figures/T1_oracles.md) lists the checks O1 to O11 with their tolerances and measured values. All
pass. In short: the reference forward pass gives the same logits as mlx-lm; the paged, batched and
prefix-cached paths match the reference within 1e-3 in float32; greedy speculation gives the same tokens as
plain greedy decoding in float32; sampled speculation matches the exact target distribution.

These are float32 statements where paged reads are involved. In bfloat16 two runs that batch differently can
part at a near-tie, because logits of this size are spaced 0.125 apart.

The suite run after the first pass (2026-12-24) had 702 tests passed, 1 failed and 5 skipped. The failure is
the timing check of the load client (O12), listed below. The skipped tests are the slow ones, which need
`--runslow`. One of them is the exact distribution test on two real models; its last run is described in
[DESIGN.md](DESIGN.md#speculative-decoding-on-mlx).

## What failed, was skipped, or limits these numbers

Failed or not established:

- C1 is not established and C2 misses its target (above). The follow-up established C1 against a baseline with
  one changed setting; that is a second result, not a correction of the first.
- **Memory limit.** The runner's limit is 10 GB (9.31 GiB) per process, a budget chosen before the pass for
  a 16 GB machine. A point above it is flagged; nothing is stopped, dropped or rerun. 24 points crossed it,
  at 10.59 to 12.18 GiB: every mlx_lm.server and llama-server point of the tuning and load runs, and mlx-lm
  in process on B1 mixed and B7m. No slipstream point did (largest 9.17 GiB). Swap use grew during 25 of the
  94 points. The over-budget mlx-lm numbers of B1 and B7m stay in the tables above, marked. The verdicts of
  C2 and C3 rest on no such point; for C1, every mlx_lm.server point is one.
- **Stored fields that are wrong.** The tuning file of llama-server gives its weights as bfloat16; they are
  f16. The one of mlx_lm.server names a winner although none of its runs was valid. The raw files stay as
  they were written, and `results/quiet/derived.json` lists the corrections.
- **Load client timing (O12).** The check fails in some suite runs and passes in others on this machine. In
  the run above, requests reached the mock server later than the 5 ms gate allows, by less than another 5
  ms. That test bounds the client on a mock server, not the measured runs: there the latest request was sent
  903 ms after its time (see C1).
- **Load gate.** The gate was first set at a 1-minute load average of 1.0, which the idle machine never
  reached. It was raised to 2.2 before any quiet point was measured. 93 of the 94 points started above 1.0.

Not run:

- A replay of real BurstGPT arrival times. Arrivals are Poisson; only the lengths come from the trace.
- mlx_lm.server in the time-to-first-token benchmark (B2 runs mlx-lm in process), and llama-server's own
  speculative mode.
- [vllm-metal](https://github.com/vllm-project/vllm-metal). It appears in the README as related work only.
- llama-server on the prompts of the other engines in B1.
- Automatic choice of the draft length K. It was planned and not built.
- C2 against a tuned mlx-lm. The follow-up found a valid tuning for its server with the prompt cache off, but
  did not repeat the memory runs.

## Files

| Item | Content |
|---|---|
| [F1](figures/F1_throughput.png), [F2](figures/F2_paged_attn.png), [F3](figures/F3_load.png) | throughput; attention cost; latency against request rate |
| [F4](figures/F4_prefix.png), [F5](figures/F5_spec.png), [F6](figures/F6_memory.png) | prefix cache; speculation; memory |
| [T1](figures/T1_oracles.md), [T2](figures/T2_ablation.md), [T3](figures/T3_environment.md) | correctness checks; ablations; environment and checksums |
| [T4](figures/T4_decomposition.md), [T5](figures/T5_ttft.md) | MLX configurations on the load test; time to first token |
| `results/quiet/full/` | one JSON per point, with the environment at its start and end; the two `verdict.json` are computed from the others |
| `results/quiet/derived.json` | throughput without the warm-ups, send delays, latency from the scheduled time, corrections (`bench/recompute.py`) |
| `results/followup/` | the points of the follow-up, its `summary.json` (`bench/followup_report.py`) and its power log |
