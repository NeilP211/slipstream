# slipstream

A small LLM inference engine written on MLX: its own forward pass over standard safetensors
checkpoints, a paged KV cache, continuous batching, prefix caching and speculative decoding.
Work in progress. What exists today: model fetch, a batch-1 reference forward pass (SmolLM2,
Qwen3) checked against mlx-lm, the block allocator, prefix index and scheduler, the paged KV pool
with its block-table attention kernel, the runner that executes one scheduler step on the pool
(flat-batch forward pass plus in-graph sampling), and the engine loop that joins them: continuous
batching with chunked prefill, recompute preemption and prefix reuse on real models, used by
`slipstream generate` and `slipstream replay --runner mlx`. Speculative decoding with a draft
model runs on MLX over mirrored KV pools, greedy and sampled, inside a batch; it is checked
against plain decoding and against the exact target distribution. `slipstream serve` puts the
engine behind an OpenAI-compatible HTTP API with streaming, and an open-loop load client
replays BurstGPT-shaped request streams against it. The only performance numbers
so far are provisional: micro-benchmarks and one early in-process comparison with mlx-lm,
labelled as such below. No speed-up from speculation is claimed yet: it has not been measured.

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
positions; its reference entry point serves one sequence over a contiguous K and V cache
(`attention.py`), and the paged paths are tested against it. Weights are the original
safetensors, loaded with `mx.load` into a plain dict; a stored tied head is checked equal to the
embedding and dropped. `generate` now runs through the engine (next section); `--reference`
selects this batch-1 path (greedy only).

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

## Flat-batch forward pass and runner

`backend_mlx/runner.py` turns one step plan (a list of segments: rows of one sequence at
consecutive positions, with that sequence's block table) into one lazy graph and one `mx.eval`.
All rows of all sequences are packed into a single `[N, hidden]` array, so every linear layer runs
once per step and nothing is padded. In each layer the rows' K and V are scattered into the pool
first, then each row reads its context back through one of three paths:

| Rows | Path |
|---|---|
| one row per sequence (decode) | block-table kernel, one query row |
| 2 to `kernel_max_q` rows per sequence (verify) | the same kernel with a per-sequence row count |
| more rows than that per sequence | batched gather plus fused SDPA with a mask |
| prefill segments | per-segment gather plus fused SDPA with a causal mask |

`attn_mode="gather"` sends the first two rows of the table to the batched gather as well (the
ablation). Logits are computed only for sampled rows. Sampling runs in the same graph
(`backend_mlx/sampling.py`): softmax at the row's temperature, top-k then top-p, and the token is
read off the cumulative distribution at a uniform that depends only on the request's seed and the
token's position, so a request's tokens do not depend on what else is in the batch. A plan is
validated before anything is written (the kernels do no bounds checks).

Checks, all in float32 on a pool whose slots start as NaN and whose blocks come from a shuffled
free list:

- `tests/metal/test_paged_vs_contiguous.py`: the 8 wikitext prompts (1,792 positions), fed as
  uneven prefill chunks, one-row decode steps and 2 to 6 row verify segments with staggered
  starts, against the same sequences run alone through the contiguous reference. smol135 and
  smol360, kernel and gather modes, block sizes 4, 16 and 64. Largest logit difference:
  1.24e-4 (smol135) and 2.99e-4 (smol360), gate 1e-3; one position is a near-tie (reference top-2
  margin under 2e-3) and no argmax differs; the 16-token greedy continuation matches on 8 of 8
  prompts in every configuration.
- `tests/metal/test_flat_batch.py`: one plan mixing 3 decode rows, a 3-row verify segment and 2
  prefill segments; every sampled row is within 5.9e-5 of the same row run alone (gate 1e-3).
- `tests/metal/test_sampling.py`: 100,000 draws over a 50-token distribution pass a chi-square
  test against the exact distribution (p = 0.50 at T 1.0, p = 0.32 at T 0.7) and fail it against
  a temperature 10% lower (the control); 1,515 rows with mixed temperature, top-k and top-p
  settings pick the same token as a float64 reference; four requests on smol135 give the same 24
  tokens alone and inside a batch.
- `tests/metal/test_pool_inplace.py`: with the runner in the loop the pool is still written in
  place. Peak minus active memory over 40 decode steps on a 1 GB pool stays under 4 MB (gate 64),
  and holding a stale reader of one pool array on purpose raises it to 257 MB.

Not measured yet: speed of a full step against mlx-lm, and correctness gates in bf16 for the
paged path (the checks above are float32).

## Engine: continuous batching and prefix reuse on real models

`engine.py` runs the step loop: drain submitted and cancelled requests, ask the scheduler for a
step plan, execute it, commit the sampled tokens. The same loop drives the toy runner of the
simulator and `MLXRunner`; `backend_mlx/loader.py` builds the real one (`load_model`,
`build_engine`). The prefix cache is keyed by a fingerprint of the checkpoint (repo, revision and
safetensors sha256 from `models.toml`) and the weight and pool dtypes, so two models never share
cached blocks.

```
uv run slipstream generate --model smol135 --prompt "The capital of France is" --max-tokens 8 --print-ids
uv run slipstream replay --trace examples/trace_small.jsonl --runner mlx --model smol135 \
    --kv-blocks 256 --timing closed --concurrency 1 --out .scratch/rm.jsonl
```

`generate` accepts `--temperature`, `--top-p`, `--top-k` and `--seed`. `replay --runner mlx`
checks the trace's `tokenizer` against the model before loading it: a model accepts its own
repository id and that of every pinned model with an identical `tokenizer.json` (the SmolLM2
sizes share one). Times in a real replay report are wall-clock times on whatever else the machine
was doing; nothing here is a benchmark.

Checks (float32, teacher forced with the contiguous reference's greedy continuation, every output
position compared; gate as above: max abs logit diff 1e-3, argmax equal outside near-ties):

- `tests/metal/test_batched_vs_unbatched.py` (O3): 12 requests of 23 to 200 prompt tokens, each
  alone and all together with staggered arrivals, at most 6 running, a 64-token prefill budget
  (prompts are chunked and share steps with decode rows) and a 24-block pool that forces 2
  recompute preemptions (282 rows recomputed). Largest difference, together against alone:
  6.44e-5 on both smol135 and smol360. A free-running greedy run of the same configuration with
  the prefix cache on matches the reference continuation on 12 of 12 requests.
- `tests/metal/test_prefix_cached.py` (O4): 9 requests sharing a 100-token prefix, one of them a
  second turn that reuses blocks its first turn filled while decoding. With the cache on,
  requests hit 96 and 128 tokens; with it off, 0; cached and uncached logits differ by at most
  8.54e-5. Under eviction pressure (at most 3 cached blocks, or a 16-block pool) hits are
  partial and logits still agree.
  After a fork inside a shared, partly filled block, with parent and child forced along different
  continuations, exactly one block is copied and both match their own reference.
- `tests/metal/test_replay_mlx.py`: the example trace on smol135 gives the same `cached_tokens`,
  `computed_tokens` and `output_tokens` per call as the simulated runner (closed timing,
  concurrency 1), with `simulated: false`; `generate` through the engine prints the same ids as
  the batch-1 reference path.

Seeded bugs used to check these tests have power (each made a test fail): skipping the block copy
of copy-on-write (fork logits off by 8.87), a block hash that covers only part of a block (wrong
cache hits, logits off by 7.76), sampled tokens handed to the wrong sequence (free run diverges),
and a preempted request resuming one token short (a position sampled twice).

## Speculative decoding: scheduling and simulation

With a draft model, every sequence has two KV spaces, target and draft, that share one block
table, so sharing, eviction, copy-on-write and preemption apply to both at once. Each engine step
is one iteration (`scheduler.plan_spec`, `spec.SpecController.execute`,
`scheduler.commit_spec`). For a sequence with pending token `x` at position `L`, the draft runs
`K` steps batched over all speculating sequences and proposes `d_1 .. d_K`, the target scores
`[x, d_1 .. d_K]` in one step next to the iteration's prefill chunks, and the rejection rule
(arXiv 2211.17192 and 2302.01318; the numpy reference is `core/specmath.py`) accepts `a`
drafts and draws one more token. Randomness is keyed by (seed, position, stream), so the output of
a request does not depend on what else is in the batch.

The target then holds `L + a + 1` committed positions and the draft `min(L + a + 1, L + K)`: after
a fully accepted iteration the draft is one position behind and its next first step has two rows.
Rows past those lengths are tentative; a block is published to the prefix cache only when all of
its rows are committed in both spaces, and copy-on-write copies each space up to its own length.
A preempted sequence that already has output resumes by prefilling every token except the pending
one, then speculates from the same position. Under teacher forcing the drafts are the recorded
tokens, so a forced request commits up to `K + 1` tokens per iteration.

The simulator runs this with two toy runners (`core/fake.py`): the draft model is the toy target
plus seeded noise. Checks, all in `tests/core` (they also run on Linux CI):

- `test_spec_sim.py` (O9 with speculation): 200 random workloads for each of K = 1, 4 and 7, with
  tiny pools, preemptions (also while the draft is one behind), cancels, forks, shared prefixes,
  EOS and teacher forcing. Both runners check that every KV position a row reads resolves through
  the table to the right record, the harness checks the allocator invariants and that no write
  lands in a shared or published block after every step, and every output must equal the same
  request run alone through the reference iteration (`spec_expected`). Greedy speculation equals
  plain greedy decoding for every draft noise level tried.
- The same file runs 100,000 sampled requests (vocabulary 12, temperature 1, K = 1) through the
  scheduler and controller and tests output tokens 2 to 4, which are produced by speculative
  iterations including catch-up ones, against the exact joint distribution of the target alone:
  chi-square p = 0.61 on 989 pooled bins. The same test with a wrong acceptance rule (after a
  rejection, draw from `p` instead of the residual) gives p = 0 on 20,000 requests.
- `test_mutants.py`: a seeded bug that publishes blocks holding tentative rows is caught.

## Speculative decoding on MLX

`build_engine(lm, kv_blocks, draft=draft_lm, spec_k=K)` gives the engine a second `MLXRunner`
for the draft model with its own KV pool of the same geometry. The allocator and the block table
of a sequence serve both pools (position `t` of a sequence sits at the same slot index in each),
and the prefix-cache fingerprint covers both checkpoints, because a cached block holds KV of
both. Both models must use the same tokenizer. Every request of such an engine speculates; `K`
is fixed per engine, and the `K` draft steps of an iteration are `K` separate evals.

Acceptance runs where the distributions are, on the GPU. Both runners keep the processed
distributions of their sampled rows (after temperature, top-k and top-p, the ones the tokens were
drawn from), and `sampling.spec_accept` applies the rejection rule to all sampled sequences of
an iteration at once, in float32: accept `d_i` iff `u_i * q_i(d_i) < p_i(d_i)`, then draw the
next token from `norm(max(p - q, 0))` at the first rejection, or from `p_{K+1}` when every draft
was accepted. Greedy sequences never compute a distribution: a draft is accepted iff it equals
the argmax of the verify row's logits.

```
uv run slipstream generate --model smol360 --draft smol135 --spec-k 4 --temperature 0 \
    --prompt-file examples/prompt.txt --max-tokens 128 --stats --print-ids --dtype float32
```

prints the ids and `stats: 128 tokens, 35 speculative iterations of K=4, acceptance rate 0.657
(92/140 drafts), 3.63 tokens per iteration, 19 draft catch-ups`. The ids equal those of the same
command without `--draft`. That equality is a float32 statement. With the checkpoint's bf16
weights (the default `--dtype`) the two runs of this example agree on the first 20 tokens and
then part: plain decoding reads the pool one row at a time and a verify step reads it five rows
at a time, the two paths round differently, and bf16 logits of this size are spaced 0.125 apart,
so two close candidates can come out in a different order. Nothing here is a timing result.

Checks, all on the smol135 (draft) and smol360 (target) pair in float32 (`tests/metal`):

- `test_spec_greedy.py` (O5): 16 prompts by 96 tokens, free running. Speculative greedy output
  must equal plain greedy output up to the plain run's first near-tie (top-2 logit margin below
  2e-3), and at least 12 of 16 prompts must match in full. Measured: 16 of 16 match in full for
  K = 1, 2, 4 and 7, one request at a time and batched, and for K = 4 on a pool of 48 blocks
  with 10 preemptions. The K = 4 runs accept 1,103 of 1,840 drafts and take the two-row
  catch-up step about 190 times. (One request at a time at K = 1, 2 and 7 needs `--runslow`.)
- `test_spec_accept_math.py`: `spec_accept` equals the float64 reference `core/specmath.accept`
  on 1,000 of 1,000 random cases (vocabulary 5 to 40, K 1 to 7, masked rows, 202 full
  acceptances). O6b: on 141 `(p, q)` rows logged from a real speculative run, `min(p, q) +
  (1 - sum(min(p, q))) * residual(p, q)` equals `p` to 1.8e-7 (gate 1e-5).
- `test_spec_distribution.py`, path test: because the uniforms are keyed by (seed, position,
  stream), the engine's sampled speculative output can be compared token by token with the
  numpy reference driven by plain forward passes of both models. 8 of 8 prompts agree on all 24
  tokens (temperature 1.0 with top-k 4, and temperature 0.8 with top-p 0.95; 17 catch-ups).
- `test_spec_distribution.py`, exact test (O6c, `--runslow`; it took 20 minutes on a loaded
  machine, a provisional figure): 20,000 requests with seeds 0 to 19,999 at temperature 1.0, top-k 4, K = 3, four
  output tokens each (the first is sampled without speculation, the next three by speculative
  iterations), against the exact joint distribution over the 256 outcomes from 85 plain forward
  passes of the target: chi-square 253.0 on 233 pooled bins, p = 0.16, no sample outside the
  256 outcomes, draft acceptance 0.43. Negative control on the same seeds (after a rejection
  the token is drawn from `p` instead of the residual): chi-square 9,954.6, p = 0.
- `test_prefix_cached.py` (O4 with a draft): the prefix-cache schedules of the engine section
  run again as speculative iterations. Under teacher forcing the target's verify rows and the
  draft's rows are compared with each model's own contiguous reference: worst difference 9.2e-5
  (gate 1e-3) over cache on, cache off, eviction pressure and a fork that copies one block in
  each pool; cached tokens per request are the same as without a draft.

Limits. The top-k and top-p filters sort the whole vocabulary for every sampled row, and a
verify step samples `K + 1` rows per sequence, so sampled speculation pays that cost `K + 1`
times per iteration; it has not been optimized. `K` does not adapt to the acceptance rate. The
bf16 statement above applies to every comparison between two runs that batch differently.

## OpenAI-compatible server

```
uv run slipstream serve --model smol135 --port 8080
curl -s localhost:8080/health
curl -sN localhost:8080/v1/completions \
    -d '{"model":"smol135","prompt":"Hello","max_tokens":8,"stream":true}'
```

`server.py` runs starlette on uvicorn in front of one engine. The model loads before the port
opens, so `/health` answers 200 as soon as the server accepts connections. One engine thread
owns every MLX object (weights, pools, engine) and steps the engine while it has work; HTTP
handlers on the asyncio loop tokenize the request, check it against the scheduler limits,
hand it to the engine thread, and receive token and finish events back through
`loop.call_soon_threadsafe`.

Endpoints: `POST /v1/completions`, `POST /v1/chat/completions` (server-sent events when
`stream` is true, ending with `data: [DONE]`), `GET /v1/models`, `GET /health`, `GET /metrics`
(JSON counters from the engine thread: steps, running and waiting sequences, live, cached and
peak blocks, preemptions, finished requests by reason, generated, prompt and cached tokens).

Parameters: `model`, `prompt` (a string, a list of token ids, or a batch of one) or `messages`
(text content only), `max_tokens` (and `max_completion_tokens` for chat), `temperature`,
`top_p`, `top_k` (0 or -1 for no filter), `seed`, `stop` (a string or a list), `stream`,
`stream_options.include_usage`, `ignore_eos` and `chat_template_kwargs` (for example
`{"enable_thinking": false}` for Qwen3). Defaults follow the OpenAI API: temperature 1.0, top_p
1.0, 16 tokens for completions; chat requests without a limit get `--default-max-tokens` (256).
`usage` carries `prompt_tokens_details.cached_tokens`, the prompt tokens served from the prefix
cache.

- Chat prompts are rendered with the model's own Jinja chat template, in the same sandboxed
  environment and with the same options as `transformers.apply_chat_template`; a test checks
  that the rendered text and token ids equal transformers' for SmolLM2 and Qwen3 (Qwen3 also
  with `enable_thinking` false).
- Text is streamed through an incremental detokenizer that holds back a partial UTF-8
  character until it completes, so no streamed delta carries a replacement character and the
  deltas join to the full decode. Special tokens are not shown, and neither is the EOS that
  ends a request.
- A stop string ends the response with `finish_reason: "stop"` and cancels the request in the
  engine. Text that might be the start of a stop string is held back until it can be ruled
  out. `usage.completion_tokens` counts every generated token, including an EOS that ends a
  request and the token that completed a stop string.
- A client that disconnects cancels its request, streaming or not, and its blocks are freed at
  the engine's next step.
- Refused with HTTP 400 and an OpenAI-style error body naming the parameter: `n` or `best_of`
  above 1, `logprobs`, `top_logprobs`, `echo`, `suffix`, `tools`, `tool_choice`, `functions`,
  `function_call`, `logit_bias`, presence, frequency and repetition penalties, a non-text
  `response_format`, batched prompts, values of the wrong type or out of range, and requests
  whose prompt plus `max_tokens` exceed the scheduler's limits (checked before any byte is
  streamed). A `model` other than the served name is a 404.

`slipstream serve` flags: engine settings `--dtype`, `--kv-blocks` (default 512),
`--block-size`, `--max-seqs`, `--max-seq-len`, `--prefill-tokens`, `--evict`, `--cache-blocks`,
`--attn-mode` and `--mlx-cache-mb`, plus `--served-model-name`, `--host`, `--port`,
`--default-max-tokens` and `--log-level`. It serves one model and has no draft model option
yet.

Checks (`tests/metal/test_server.py`, O11): the server runs smol135 in a subprocess on a free
port and is driven with httpx and with the `openai` Python client (pointed at localhost only).
A greedy completion of "The capital of France is" returns the text of the mlx-lm reference
token ids; streamed and non-streamed responses give the same text, for completions and chat;
the second of two requests sharing a 172-token prompt reports 160 cached tokens (ten full
16-token blocks); stop strings cut the text and the token count; a client that disconnects
mid-stream, or before a non-streamed answer, leaves 0 live blocks; six concurrent seeded
requests each finish with their full token count. On both endpoints, streamed and not, a
sample of the refusals (`n`, `logprobs`, `echo`, `tools`, batched prompts, out-of-range and
oversized requests, an empty prompt) returns 400 with the right `param`;
`tests/core/test_server_parse.py` covers each refused parameter on its own.

Limits. With bf16 weights a seeded sampled request is reproducible when sent alone, but the
same seed inside a different batch can give different tokens: bf16 logits of this size are
0.125 apart and the batch shape changes how they round. The server tests check determinism
for a request sent alone twice, not equality across batches.

## Load client and workloads

```
uv run slipstream fetch --set traces          # BurstGPT_1.csv and two Mooncake traces (60 MB)
uv run python bench/load/workloads.py burstgpt --stats
uv run python bench/load/client.py --base-url http://127.0.0.1:8080 --workload burstgpt \
    --rate 2 --requests 50 --out .scratch/load.json
uv run python bench/load/workloads.py mooncake --scale 16 --limit 200 --tokenizer smol135 \
    --out .scratch/m.jsonl
uv run slipstream replay --trace .scratch/m.jsonl --runner fake --kv-blocks 4096 \
    --out .scratch/mr.jsonl --summary .scratch/ms.json
```

Traces. `models.toml` lists BurstGPT v2.0 (`BurstGPT_1.csv`, GitHub release asset, CC-BY-4.0)
and the Mooncake FAST25 conversation and tool-agent traces (raw files at commit `3cca71da`,
Apache-2.0) as plain URLs. The first `fetch --set traces` wrote the size and sha256 it observed
into `models.toml`; later fetches verify against them. The two Mooncake files share their first
four lines and differ after that (12,031 and 23,608 lines); the fetch prints the comparison.

`bench/load/workloads.py burstgpt` keeps rows with `Log Type` "Conversation log", a non-zero
response (a zero response is a failed request) and a non-zero prompt: 145,707 of 1,429,737
rows (1,275,518 API log rows and 8,512 failed rows dropped). Prompts are clipped to 2,048
tokens (3.71% of kept rows) and outputs to 256 (46.08%). The lengths are GPT token counts used
as lengths in the serving model's tokenizer; each prompt is a window of the wikitext-2 test
split of that length, decoded to text. Seeds draw from four disjoint pools of rows (seed mod 4),
so the tuning seed 1 and the reporting seed 2 never share a request.

`workloads.py mooncake` converts a Mooncake trace to a `slipstream.replay/v1` trace: lengths
divided by `--scale` (16, so a 512-token hash block becomes 32 tokens) and rounded up,
`timestamp` milliseconds to `arrival_s`, and the tokens of each hash block a fixed function of
its hash id (blake2b over the tokenizer's ordinary vocabulary), so calls that share hash ids
share token prefixes. The traces record no sessions, so each call is its own session.

`bench/load/client.py` is an open-loop client for `/v1/completions`: arrivals are Poisson at
`--rate` with a fixed seed, each request is sent from its own asyncio task at its scheduled
time whatever is still in flight, and the connection pool has no size limit. Requests stream,
are greedy, carry no `seed` and set `ignore_eos` (`--extra-body` adds fields such as
`logit_bias` for servers without it). Before the clock starts it opens a few connections and
streams one single-token request, because the first streamed requests of a run otherwise
arrived about 10 ms late. The output JSON holds, per request, the scheduled and actual send
time, time to first token (send to the first chunk with text), the arrival time of every text
chunk, output tokens (from `usage`, else the chunk count) and any error; the summary counts a
failed or timed-out request as an infinite time to first token, so it stays in the
denominator and fails the SLO.

Checks (`tests/core/test_client_mock.py`, O12) run the client against `bench/load/mock_server.py`,
which streams with scripted delays and logs each request's arrival: measured time to first
token within 5 ms of the injected delay; with 150 requests at 100 per second against 2 s
responses (150 in flight), send times and server arrival times within 5 ms of the schedule;
HTTP 500s and timeouts counted as misses. The two timing scenarios rerun up to 3 times and
pass if one run meets the gate, because the machine is shared with other builds; every run's
numbers are printed. A client that waited for responses would miss by seconds.

## Baseline servers and memory sampler

```
brew install llama.cpp                                    # llama-server 1.2.0 (build 13368)
bash bench/baselines/convert_gguf.sh qwen3-0.6b           # f16 GGUF of the pinned safetensors
bash bench/baselines/mlx_lm_server.sh qwen3-0.6b 8081     # mlx_lm.server 0.32.2
bash bench/baselines/llama_server.sh qwen3-0.6b 8082      # llama-server, 8 slots
uv run python bench/baselines/sanity.py --out results/provisional/baseline_sanity.json
uv run python bench/mem.py --selftest
```

Both baselines run the same Qwen3-0.6B snapshot slipstream loads. `convert_gguf.sh` runs
llama.cpp's `convert_hf_to_gguf.py` from the release tag that matches the installed
`llama-server` (`b13368`, checked against the binary's commit) in a throwaway uv environment
under `~/.cache/slipstream/gguf/` (torch included; safe to delete after the run), and writes
`qwen3-0.6b-f16.gguf` with its sha256 (`9cee2622...7aba`, 1,509,347,264 bytes; the converter
keeps the checkpoint's separate `lm_head` tensor as `output.weight`). The launch scripts `exec`
the server binary, so the script's pid is the server's pid. `mlx_lm.server` requests must use
`"model": "default_model"` and must not carry `seed` (a seeded request is served outside the
batch). `llama_server.sh` serves the model under its slipstream name with continuous batching,
the prompt cache and all layers on the GPU; `-np` and `-c` default to 8 and 8192 and can be
overridden after the port.

EOS suppression, per engine: slipstream and llama-server take `"ignore_eos": true` in the
request. `mlx_lm.server` has no such field (it ignores unknown fields), so requests carry
`logit_bias` -100 on the EOS ids 151643 and 151645 (mlx-lm's own stop id from `config.json`
plus the `generation_config.json` ids).

`bench/baselines/sanity.py` is oracle O13. It starts each engine in turn, sends the same 16
wikitext prompts (64 to 256 tokens, 64 output tokens, greedy, streaming, no `seed`) through the
load client's request code, closed loop at concurrency 1 and then 8, and applies three gates:
output tokens per second at concurrency 8 at least 2x concurrency 1 (the engine batches),
`usage.prompt_tokens` equal across engines within 1 token on every request, and output tokens
equal to `max_tokens` on at least 99% of requests. It also records each engine's tuning flags
as its `--help` lists them, with the default as printed or, where `--help` prints none, as the
installed source defines it: `mlx_lm.server --prompt-concurrency` 8, `--decode-concurrency` 32,
`--prefill-step-size` 2048; `llama-server --parallel` -1 (auto), `--ctx-size` 0 (from the
model); `slipstream serve --prefill-tokens` 256, `--max-prefill-segments` 4.

The run in `results/provisional/baseline_sanity.json` (1-minute load average 25.0 at the start
and 6.4 at the end, from other builds, so the speeds are not results) passed all three gates:

| engine | tok/s at 1 | tok/s at 8 | ratio | full length | footprint after load, peak |
|---|---|---|---|---|---|
| slipstream | 33.26 | 106.99 | 3.217 | 32 of 32 | 2.12 GiB, 2.31 GiB |
| mlx_lm.server | 40.57 | 83.94 | 2.069 | 32 of 32 | 1.33 GiB, 3.28 GiB |
| llama-server | 37.65 | 258.84 | 6.875 | 32 of 32 | 0.96 GiB, 1.32 GiB |

Prompt token counts were identical on all three engines for every request (spread 0).

`bench/mem.py` is the one memory method for every engine: the process's physical footprint
(`ri_phys_footprint` from `proc_pid_rusage`, the number Activity Monitor shows), polled at 5 Hz
from a thread, with named marks such as "loaded" so a run reports its peak minus the footprint
after model load. Resident size would not do: it misses Metal buffers (in the self-test an MLX
helper that allocates 512 MiB grows its footprint by 512.2 MiB and its resident size by 0.2
MiB). The footprint does not include
clean file-backed pages, so llama-server's memory-mapped weights are outside it, which is one
reason the comparison uses the delta after load. `--selftest` starts helpers that allocate and
touch 512 MB (a Python `bytearray` and an MLX array) and requires the sampled peak minus the
footprint after imports to be within 10% of 512 MB.

## Early head-to-head against mlx-lm (provisional)

`bench/inproc.py checkpoint` runs closed-loop batches through slipstream's engine and through
mlx-lm's `BatchGenerator` (0.32.2, default batching settings), each engine in its own process,
in the order mlx-lm, slipstream, slipstream, mlx-lm. Model: Qwen3-0.6B, bf16 weights (slipstream's
pool is bf16 too). Every request gets a disjoint window of the wikitext-2 test split as its
prompt, the same token ids for both engines, and decodes 64 tokens greedily with EOS ignored.
slipstream runs with its default scheduler settings and the prefix cache off.

```
uv run python bench/inproc.py checkpoint --model qwen3-0.6b --out results/provisional/checkpoint.json
```

Decode step: median gap between consecutive steps in which every request produced a token, first
4 gaps dropped. Batch TTFT: submission to the first token of the batch's last request. Held KV:
slipstream's peak live blocks times bytes per block; mlx-lm's peak summed size of its KV cache
arrays. Medians of the two repetitions (each repetition is in the JSON), from
`results/provisional/checkpoint.json`. The machine was running other work, so all of these are
provisional.

| Shape | mlx-lm decode ms | slipstream decode ms | mlx-lm batch TTFT s | slipstream batch TTFT s | mlx-lm held KV MB | slipstream held KV MB |
|---|---|---|---|---|---|---|
| B1 T128 | 16.82 | 19.73 | 0.116 | 0.074 | 28.0 | 21.0 |
| B8 T128 | 38.17 | 41.92 | 0.553 | 0.599 | 224.0 | 168.0 |
| B8 T1024 | 50.62 | 63.78 | 4.801 | 6.050 | 1120.0 | 945.0 |
| B8, 1x1024 + 7x128 | 42.17 | 45.44 | 4.950 | 1.189 | 1120.0 | 266.0 |

What it shows, and only this: slipstream's decode step is slower than mlx-lm's at every shape
measured, by 1.08x to 1.26x (1.26x at B8 T1024). On the ragged batch slipstream reaches the last
first token in 1.19 s against 4.95 s; on eight 1,024-token prompts it is slower (6.05 s against
4.80 s), since once one request decodes its chunked prefill hands out 256 prompt tokens per step.
mlx-lm's batch cache is left-padded to the longest prompt and grows in 256-token steps, which is
visible in its held bytes being the same on the ragged batch as on 8x1024. Measured at a 1-minute
load average of 2.3 to 2.6; mlx-lm's numbers came out 12% to 16% slower than in an earlier
measurement on this machine (reference values and ratios under `probe_r1_check` in the JSON).

## Step profile and decode-path tuning (provisional)

```
uv run python bench/micro/step_profile.py --model qwen3-0.6b --batch 8 --out results/provisional/step_profile.json
uv run python bench/micro/perf_ab.py --model qwen3-0.6b --out results/provisional/perf_ab.json
```

The engine times every step in four parts: planning, graph build, eval (from launch until the
step's tokens are on the host, which covers MLX's command encoding and the device time) and
commit; host time is the step minus build and eval. The totals and the last step's split are in
the server's `/metrics` (`step_time`, `last_step_time`). `step_profile.py` prefills eight
256-token wikitext windows on Qwen3-0.6B, drops 8 decode steps and times the next 64. Medians:
step 40.46 ms, eval 39.57 ms, build 0.79 ms, host 0.10 ms. Host work is 0.25% of the step and
graph build 1.9%, so the per-step gap to mlx-lm in the table above is not Python bookkeeping; it
sits inside eval.

`perf_ab.py` decides each decode-path option by an interleaved A/B: arms in ABBA order over 5
alternations, and the candidate wins only with a lower median and non-overlapping interquartile
ranges. Defaults live in `src/slipstream/core/tuning.py` and change only when a candidate wins.
In the run in `results/provisional/perf_ab.json` none did:

| Option | Default (A) | Candidate (B) | Result |
|---|---|---|---|
| Lookahead: build and launch the next pure decode step with `mx.async_eval` while the current one runs (`--lookahead`) | synchronous, 40.11 ms per step | lookahead, 40.77 ms per step | B slower, IQRs apart; stays off |
| Kernel `SPAN` and threadgroup sizes (one-at-a-time sweep at B8 T1024, then the best value of each against the default) | 4, 64, 128: 61.82 ms per step | 16, 256, 128: 62.13 ms per step | IQRs overlap; default kept |
| `kernel_max_q` on a bfloat16 pool (attention calls alone, B8 T1024, kernel against batched gather) | 2 | 3 to 5 | tie at 2 rows (1.79 against 1.80 ms); gather faster from 3 rows (1.99 against 2.57 ms) to 5 (2.77 against 4.14 ms); stays 2 |

Lookahead can hide at most the host and build time of a step, about 2% here, and the lookahead
arm came out 1.6% slower; where that extra time goes was not profiled. Greedy tokens were
identical in both arms. The lookahead path stays in the engine behind the flag, tested for equality with
the synchronous loop. Both runs were on a machine doing other work (load average about 2.5).

Speculation and weight dtype, same rule (`perf_ab.py --only 4,5`, written into the same JSON;
load average 5.5 to 11, so provisional):

| Option | Default (A) | Candidate (B) | Result |
|---|---|---|---|
| Fused speculative iteration, `tail`: the first K - 1 draft steps one eval each, then the last draft step, the verify step and the acceptance rule in one graph (smol360 with smol135 drafting, K 4, B8, 256-token prompts, bf16) | step by step: 148.09 ms per iteration greedy, 148.64 ms at T 0.8 | 146.22 ms greedy, 148.09 ms at T 0.8 | IQRs overlap at both temperatures; default kept |
| Fused speculative iteration, `full`: the whole iteration in one graph (same shape, greedy) | 150.04 ms per iteration | 144.84 ms | B faster, IQRs apart, but it fails the pool guard (below); not adoptable |
| float16 weights (cast at load, float16 pool) against the checkpoint's bfloat16 (bfloat16 pool), Qwen3-0.6B, B8 T256 decode | 59.13 ms per step | 49.01 ms per step | B faster, IQRs apart; overflow check passed; not made the default (below) |

Both fused modes give exactly the step-by-step tokens and speculation counters
(`tests/metal/test_spec_one_graph.py`: float32, greedy and sampled requests, staggered arrivals,
K 1 and 4, with preemption). The pool guard is O10 with speculation: `tail` writes each pool
once per eval and stays in place (peak minus active about 11 MB at 1 GB pools), while `full`
writes the draft pool K times inside one eval, and MLX keeps every buffer that an earlier
kernel of the same eval read until its command buffer completes, so those writes become copies
(peak minus active about 1.28 GB). `spec_graph` stays `"steps"`.

The float16 overflow check runs the 8 wikitext prompts of the logits oracle (64 to 512 tokens)
through the float16 model and takes the largest absolute value of every intermediate of each
layer: the maximum is 7232 (layer index 25; every layer from index 2 on reaches about 7200)
against the 3e4 limit, all finite. Greedy tokens of the two arms agree on 204 of 314 generated
tokens: 4 of the 8 requests part from the bf16 run, first at token 6 to 22. The weights stay in the
checkpoint dtype by default because the head-to-head runs both MLX engines on the same bf16
weights; `--dtype float16` turns the cast on. Item 6 of the pass (`--spec-k auto`) was not
built.

## Benchmark runner

```
uv run python bench/run.py --smoke --only tune,b1,b2,b3,b3i,b7,b7m --out results/provisional
uv run python bench/run.py --smoke --only b4,b5,b6 --out results/provisional
uv run python bench/run.py --status --out results/provisional
uv run python bench/run.py --full --quiet --pass headline --resume --out results/quiet
```

`bench/run.py` runs every benchmark as a fixed list of points. A point is one unit of work (one
engine on one configuration, or one rate search) and writes one JSON file,
`<out>/<size>/<bench>/<point>.json`, atomically and only when it finished. `--resume` skips
points whose file exists, so a long pass can run detached and survive an interrupted session;
a rate search also keeps one file per measured rate and a resumed search reads them back
instead of measuring again. A run without `--resume` measures everything again. `--status`
compares the files with the plan recorded when the run started and prints `complete` or what
is missing. `--smoke` uses small shapes that keep every process under 3 GB on a shared machine;
`--full` uses the sizes below. `--pass headline` is tune, B1, B3, B3i, B7 and B7m; `--pass
secondary` is B2, B4, B5 and B6. `--quiet` waits before each point until the 1-minute
load average is at most 2.2 and `pmset -g therm` reports no limit, and only then writes
`"provisional": false`. Each point records the load it started at and the line it was held to
(`quiet_gate`), and table T3 counts the points that started above 1.0.

Gate amendment of 2026-12-22, written after a failed gate check on the idle machine and before
any quiet point was measured. The line was first set at a 1-minute load of 1.0 without an idle
sample. On the idle Mac (on AC power, the usual desktop apps open, no benchmark, build or test
running, CPU about 95% idle) 45 samples taken about every 15 s ran from 1.20 to 2.42, none at
or below 1.0, so a 1.0 gate would never start a point. The new line is 1.5 times the median of
those samples (1.49), rounded to one decimal: 2.2. The samples are in
`results/idle_load_2026-12-22.txt`, and `tests/core/test_bench_resume.py` recomputes the line
from them. The thermal check is unchanged, and every point still records thermal state, load
average and swap at its start and end.

### Quiet pass 1 (2026-12-22 to 2026-12-24)

The headline pass (`--pass headline`: tune, B1, B3, B3i, B7, B7m) ran detached from 14:27:57 on
2026-12-22 to 00:17:51 on 2026-12-24, 33 h 50 min of wall time, and finished 72 of 72 points. The
gate held back 20 points with 69 waits of 30 s, about 35 minutes in total. 71 points started
above the original 1.0 load line and none above 2.2. Figures and tables are in `docs/figures/`;
`headline.py` prints every number below with the rule applied to it.

**Runs that do not count.** A rate is valid only if at least 99% of its requests return
full-length output. No mlx_lm.server run met that. The server's generation thread died with a
Metal out-of-memory error in all of its runs (7 tuning configurations, the coarse tuning rate, 2
searches, 6 confirmations), all at 0.25 req/s, the lowest rate; between 2% and 40% of the
requests of a run finished. So there is no valid HTTP measurement of mlx-lm, and "mlx-lm tuned"
only means the first configuration of the grid. The same batch generator run in process on the
same schedule finished every request, so the failure belongs to the server process. This pass does not
isolate the cause; the diagnostic below does. llama-server (tuned) also has 3 invalid rates,
0.648 req/s and up.

**Why the mlx_lm.server runs died (diagnostic, 2026-12-24).** This was run after the pass and is
outside the registered plan. It supports no timing claim, and the results above are unchanged.
`bench/baselines/probe_prompt_cache.py` repeated the first tuning run (configuration 0, tuning
seed, 0.25 req/s) twice, once per arm, with one flag changed:

| Prompt cache | Full-length requests | Server | Metal memory in use, peak | Largest size the prompt cache reported |
|---|---|---|---|---|
| default (10 entries) | 43 of 200 | died, Metal out of memory | 11.27 GiB | 1.13 GiB |
| `--prompt-cache-size 0` | 200 of 200 | stayed up | 3.51 GiB | 0 GiB |

So with this workload on this machine the prompt cache is what runs the server out of memory. The
cache counted at most 1.13 GiB for its own entries, far less than the difference between the two
arms; the probe does not show where the rest is held. The registered runs keep the server's
default, so C1 stays without a valid HTTP baseline. Data:
`results/diagnostic/mlx_server_prompt_cache.json`.

**Confirmation.** The 2 s pass rate of every configuration that had one failed its confirmation
runs (3 x 500 requests): the confirmation p99 came out higher than in the 300-request search.
The 2 s brackets are therefore search results, marked unconfirmed wherever they are shown.

**Memory limit.** `bench/run.py` sets a limit of 10 GB (9.31 GiB) per process for full-size
runs, a budget chosen before the pass for a 16 GB machine. A point above it is recorded and
makes the run exit with an error; nothing is stopped, dropped or rerun. 24 points crossed it, at
10.59 to 12.18 GiB: every mlx_lm.server and llama-server point of tune and B3, and mlx-lm in
process on B1 mixed and on B7m. No slipstream point did (largest 8.91 GiB). Swap use grew during
23 points, among them all of the mlx-lm B1 mixed and B7m runs, so those mlx-lm timings may be
slower than the engine is with more memory.

**Lid closed at the end of the pass.** The power log of macOS (`results/quiet/power_events.txt`)
shows the lid closed at 23:48:47 on 2026-12-23, 29 minutes before the pass ended. The Mac was on
AC power and did not sleep. `bench/conditions.py` lists what ran with the lid closed: the last 458
of the 1166 s of the mlx-lm memory run of B3i, both B7 points and all 9 B7m points. **So
all of C3 was measured with the lid closed, and no repetition of B7 or B7m has it open.** Two
indirect checks are possible:

- The mlx-lm memory run repeats the schedule of a rate-search run made with the lid open. For the 142
  requests that arrived after the lid closed, the median ratio to the same request with the lid
  open is 1.002 for time to first token (quartiles 0.973 and 1.015) and 1.000 for time per output token
  (0.991 and 1.003).
- One B7m shape was also run in pass 2 with the lid open, one prompt of 1024 tokens with the
  kernel: 22.28, 23.00 and 21.41 ms per decode step closed, 22.04 and 22.14 ms open.

Neither shows an effect of the lid. They cover one mlx-lm run and one of the 7 shapes, so
they do not prove that the other B7 and B7m numbers are free of one. The lid was also closed for
1 s at 11:32:51 on 2026-12-23, during an mlx_lm.server confirmation run that is invalid anyway.

**Load client.** The check of the load client's own timing (O12) does not pass reliably on this
machine: it fails in some suite runs and passes in others. In the suite run after the pass
(`results/quiet/pytest_report.json`) requests reached the mock server later than the 5 ms gate
allows, by less than another 5 ms. That is small against a 2 s limit, but the gate is not met, and
time to first token over HTTP carries that error.

| Claim, as fixed before the pass | Measured | Verdict |
|---|---|---|
| C1: at least 1.2x the request rate of tuned mlx-lm at p99 TTFT 2 s | HTTP: void. In process: lower end 1.54, upper end unknown, because mlx-lm missed 2 s at the lowest rate (p99 2.09 s); at 4 s, 1.41 to 1.68. Search brackets only, against an untuned mlx-lm | not established |
| C2: mlx-lm uses at least 2x the KV memory | footprint delta 2113 MiB against 3689 MiB, ratio 1.75, at 0.25 req/s | fails |
| C3: cost of the block-table kernel, bf16, attention only | 1.53x to 2.19x dense on uniform batches of 8 or more; 0.91x and 1.04x on the two mixed-length shapes; gather is slower than the kernel on every shape. All measured with the lid closed (above) | above the 1.5x line |

Closed-loop output tokens per second at batch 32 (B1, median of 3):

| Prompts | slipstream kernel | slipstream gather | mlx-lm | llama-server |
|---|---|---|---|---|
| uniform, 256 tokens | 291.8 | 243.0 | 377.8 | 417.5 |
| mixed, 1 x 2048 + 31 x 128 | 318.3 | 149.2 | 191.2 (over the memory limit, swapping) | 448.6 |

With the kernel, slipstream is slower than mlx-lm at every uniform batch size and faster at every
mixed batch size from 2 up. llama-server, which runs f16 weights, has the highest throughput at
every batch size from 2 up in both variants.

### Quiet pass 2 (2026-12-24)

The secondary pass (`--pass secondary`: B2, B4, B5, B6) ran detached from 11:09:30 to 19:47:47, 8 h
38 min of wall time, and finished 22 of 22 points. The gate held back 6 points with 134 waits of
30 s, 67 minutes in total. All 22 started above the original 1.0 load line and none above 2.2. No
point crossed the memory limit (largest process 9.17 GiB). The power log shows no sleep and no lid
event. Tables T2 and T5 and figures F4 and F5 are in `docs/figures/`. An earlier start at 11:06
recorded a tree with an uncommitted file; its six B2 points were set aside unread and B2 ran again.

**The last two ablations are noisier.** The gate checks the start of a point only. The display was
on for 52.2 of the 77.7 minutes of `block_size` and 23.1 of the 38.9 minutes of `weights`, so
the Mac was probably in use, and `block_size` ended at a load of 4.37. The slowest runs of the default
engine are in these two points. Swap use grew during `speculation` (1066 MB) and `weights`
(1322 MB).

**Time to first token, in process (B2, T5).** Seconds, median of 3:

| Engine | State | 64 tokens | 256 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|---|---|
| slipstream, 256-token chunks (default) | idle | 0.044 | 0.128 | 0.496 | 1.111 |
| mlx-lm | idle | 0.083 | 0.175 | 0.578 | 1.369 |
| slipstream, 64-token chunks | 8 decoding | 0.076 | 0.307 | 1.318 | 2.993 |
| slipstream, 256-token chunks (default) | 8 decoding | 0.075 | 0.163 | 0.693 | 1.573 |
| slipstream, 1024-token chunks | 8 decoding | 0.078 | 0.162 | 0.533 | 1.181 |
| mlx-lm | 8 decoding | 0.186 | 0.307 | 0.747 | 1.640 |

Under load, small chunks cost the new request time: with 64-token chunks slipstream is slower than
mlx-lm from 1024 tokens up. B2 does not record what a larger chunk does to the gaps between
the tokens of the 8 running sequences. For 8 prompts submitted together, all first tokens are out
after 1.036 s against 4.281 s (one prompt of 1024 tokens and seven of 128) and 1.646 s against
10.598 s (one of 2048). That mlx-lm is the default one, which pads 8 prompts to the longest; a
prompt concurrency of 1 avoids the padding and was not measured on these shapes.

**Prefix cache (B4, F4).** First 200 calls of each Mooncake trace, lengths divided by 16, one run
per arm:

| Trace | Cache | Hit ratio | Prompt tokens computed | TTFT p50 | TTFT p99 |
|---|---|---|---|---|---|
| conversation | on | 3.5% | 167897 | 42.9 s | 71.6 s |
| conversation | off | 0% | 173977 | 45.2 s | 77.5 s |
| toolagent | on | 26.0% | 94070 | 22.4 s | 53.6 s |
| toolagent | off | 0% | 127062 | 35.6 s | 78.1 s |

The calls arrive faster than this machine serves them, so these times are mostly queueing: with one
call in flight the p50 is 0.28 s on conversation and 0.07 s on toolagent (lru, whole pool). On
toolagent, 128 cached blocks give a hit ratio of 21.8% with lru and 17.2% with fifo; 1024
blocks with lru reach 27.2%, the same as the whole pool. On conversation the cache size does not
matter with lru (3.7% at every size).

**Speculative decoding (B5, F5).** Output tokens per second over the same engine without a draft,
median of 3, best of K = 2, 4 and 7:

| Pair | Temperature | 1 sequence | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|---|
| P2, smol135 for smol1.7b | 0 | 0.85 | 1.58 | 1.38 | 1.20 | 0.97 |
| P2 | 0.8 | 0.91 | 1.64 | 1.30 | 1.05 | 0.90 |
| P3, qwen3-0.6b for qwen3-1.7b | 0 | 1.01 | 1.49 | 1.20 | 0.86 | 0.84 |
| P3 | 0.8 | 0.81 | 1.09 | 0.96 | 0.85 | 0.72 |

Picking the best K per cell flatters speculation; F5 and the point files show every K. With its best
K, speculation helps P2 from 2 to 8 sequences and P3 at 2 (at temperature 0 also at 4). At 16 every
configuration loses. Part of the peak at 2 is a slow baseline: without a draft, 2 sequences produce
no more tokens per second in total than 1 (19.8 against 21.7 for smol1.7b, 17.3 against 19.7 for
qwen3-1.7b, greedy). B1 shows little or no gain from 1 to 2 uniform prompts for slipstream (48.1
to 50.7) and mlx-lm (62.8 to 60.8) as well, and a large one for llama-server (62.8 to 109.1).
Acceptance rates are equal in all 3 repetitions because prompts and seeds are fixed; they differ
between batch sizes because each batch size has its own prompts.

**Ablations (B6, T2).** The default engine runs as the first arm of every switch, so on qwen3-0.6b
T2 holds 12 runs of one configuration: 91.4 to 130.0 output tokens per second and a p99 TTFT of
1.57 to 5.49 s. With 2 runs per arm, only a change larger than that range can be read as an effect:

- Gather instead of the kernel costs throughput: 82.5 and 80.8 against 124.3 and 112.5 tok/s.
- One prompt at a time, a bare loop over a contiguous cache reaches 45.0 tok/s and the
  engine 38.8. The difference includes the scheduler's work per step, not only paging.
- Speculation at K = 4 lowers a batch of 8 on qwen3-1.7b from 59.0 to 38.8 tok/s, the same direction as B5.
- Pool dtype, chunked prefill, prefix cache, block size and weight dtype: no arm has both runs
  outside the range, so this pass does not show an effect. The `weights` arm keeps a bfloat16 pool, so
  it does not repeat the provisional A/B above, which changed both.

Two more limits. The open loop runs at 0.386 req/s, the pass rate of the in-process search, which was
never confirmed; 11 of the 12 default runs miss 2 s there. Near saturation p99 swings widely, so the
p99 column of T2 says little. And that rate overloads qwen3-1.7b (p99 110 s without a draft), so the
p99 of the `speculation` row measures a growing queue, not latency. In all 7 switches with an open
loop, the default arm's first closed batch was faster than its last; the cause was not looked into, and
the ABBA order only cancels it if the drift is steady.

### What each benchmark does

| Benchmark | What it measures | Engines |
|---|---|---|
| tune | coarse rate grid of each server's default configuration with the tuning seed (1), then at most 8 configurations at that rate; winner: lowest p99 TTFT among those with mean time per output token at most 100 ms | slipstream (`prefill_tokens` x `max_prefill_segments`), mlx_lm.server (`--prompt-concurrency` x `--decode-concurrency`, then `--prefill-step-size`), llama-server (`-np`) |
| b1 | closed-loop output tokens per second and decode step against batch size, uniform and mixed prompt lengths | slipstream kernel and gather, mlx-lm in process, llama-server over HTTP |
| b2 | TTFT against prompt length, idle and under 8 decoding sequences (slipstream sweeps `prefill_tokens`), and batch TTFT on ragged prefill shapes | slipstream and mlx-lm in process |
| b3 | open-loop BurstGPT load over HTTP with the reporting seed (2): rate search, confirmation of the bracket rates in ABBA order, sustained-rate and ratio intervals | the three servers, default and tuned |
| b3i | the same schedule in process: rate search, then the memory runs (needed, held and footprint-delta KV bytes, slipstream's pool right-sized from a generous run), then the in-process ratio and its overlap with the HTTP one | slipstream `Engine.submit`, mlx-lm `BatchGenerator.insert` |
| b4 | prefix cache on the first calls of the Mooncake conversation and toolagent traces, lengths divided by 16: TTFT, computed tokens and hit ratio with the cache on (lru) and off (arrival timing), then hit ratio against `cache_blocks` for lru and fifo (closed timing, one call in flight) | slipstream (`slipstream.replay`); smoke smol360, full qwen3-0.6b |
| b5 | speculation: output tokens per second against concurrency for each K, greedy and temperature 0.8, against the same engine without a draft; acceptance rate and tokens per iteration on every row | slipstream; smoke pair P1 (smol135 drafting for smol360), full P2 (smol135 for smol1.7b) and P3 (qwen3-0.6b for qwen3-1.7b) |
| b6 | ablations, one switch per point (attention mode, pool dtype, paged or contiguous at batch 1, chunked prefill, prefix cache, speculation, block size, weight dtype), the default engine as the first arm: closed-batch output tokens per second and open-loop p99 TTFT per arm, and each arm's change against the first | slipstream in process |
| b7 | the attention micro-benchmark (`bench/micro/paged_attn.py`), per dtype | none |
| b7m | decode step of the B7 shapes inside the real model | slipstream kernel and gather, mlx-lm in process |

The rate search (`bench/ratesearch.py`) runs a geometric grid from 0.25 requests per second in
2x steps until every SLO level (p99 TTFT of 1, 2 and 4 s, each with mean time per output token
at most 100 ms) fails, then bisects geometrically 3 times per level between the last passing
and the first failing grid rate, so a bracket is 2^(1/8), about 9%, wide. Confirmation runs
both bracket rates of the 2 s level 3 times with 500 requests; a rate passes when the p99
pooled over the 1,500 requests meets the level and at least 2 of the 3 repetitions meet it
alone. Ratios between engines are intervals, `[r_pass_a / r_fail_b, r_fail_a / r_pass_b]`.
Every point JSON carries the environment block (git sha, versions, macOS, chip, RAM, load
average, swap, thermal and power before and after), the model revision, weight and pool dtype,
the engine configuration and the seed, and the peak memory of every process the point ran.

Two launch choices apply to every run: both MLX servers run with a 512 MB MLX buffer cache
limit (slipstream's default; `MLX_CACHE_MB` in `mlx_lm_server.sh`, since mlx_lm.server sets
none), and llama-server uses one KV buffer shared by its slots (`-kvu`), so a long prompt is not
limited to `ctx / slots`. Smoke runs only: mlx_lm.server runs with `--prompt-cache-size 0`,
because its prompt cache held 5 to 6 GB after a 10-request smoke run and `--prompt-cache-bytes`
did not bound it.

B4 to B6 details. B4 writes each converted trace to `.scratch/bench-traces/` and replays it
with one loaded model: a warm-up on the first calls (discarded), cache on and off, then the
sweep; the point JSON keeps the per-call rows of the on and off runs and the unscaled statistics
of the same records beside the scaled ones. B5 runs each batch of wikitext continuation prompts
to completion with EOS ignored; `speedup` divides by the no-draft row of the same batch and
temperature, and `decode_speedup` counts only tokens after the last request's first token.
B6 arms differ from the default engine (`evict lru`, the tuned or default slipstream
configuration) in one knob each. Notes that bound what a row says: block-size arms keep the
pool's token capacity; the weight-dtype arm keeps the pool in bfloat16; the BurstGPT prompts
share no prefixes, so the prefix-cache row is the cost of the cache without reuse (B4 measures
reuse); the speculation row runs on a pair's target model; and the contiguous arm of the paged
row is the bare model loop over a preallocated cache with no scheduler, so its difference from
the paged arm includes the engine's per-step host work.

## Figures, tables and the number check

```
uv run python bench/figures/make_all.py --results results/provisional --out .scratch/figs
uv run python bench/figures/headline.py --results results/provisional
uv run pytest -q tests --report-json results/provisional/pytest_report.json
uv run python bench/figures/check_readme_numbers.py --results results/quiet
```

Every figure and table has its own script under `bench/figures/` that reads only result JSON
(each also runs alone with `--results` and `--out`); `make_all.py` runs them all, or a subset
with `--only F1,T4`. A figure or table is stamped PROVISIONAL, in its title and as a watermark
(figures) or a first line (tables), unless every point it reads has `"provisional": false`.
Figures are written as PDF and PNG with no timestamps in the files. When a result folder holds
both sizes, `full` is read and `smoke` ignored.

| Item | Script | Reads | Shows |
|---|---|---|---|
| F1 | `fig_throughput.py` | b1 | output tokens per second against batch size, uniform and mixed prompts, four engines |
| F2 | `fig_paged_attn.py` | b7 | attention-only time per layer by variant and shape (median and IQR), one panel per dtype, and the QN sweep |
| F3 | `fig_load.py` | b3 | p50 and p99 TTFT and time per output token against request rate, with bootstrap 95% intervals (1,000 resamples of each rate's requests, failures as misses), SLO lines and the 2 s sustained brackets |
| F4 | `fig_prefix.py` | b4 | TTFT and computed tokens with the prefix cache on and off; hit ratio against `cache_blocks` for lru and fifo |
| F5 | `fig_spec.py` | b5 | speed-up over no draft and acceptance rate against concurrency for each pair and K, per temperature |
| F6 | `fig_memory.py` | b3i, b1 | needed, held and footprint-delta KV bytes on the B3i schedule; held KV against batch size on B1 mixed |
| T1 | `table_oracles.py` | `pytest_report.json` | O1 to O11: what each checks, its gate, tests passed, result, and the values its tests printed |
| T2 | `table_ablation.py` | b6 | one row per switch and arm: change in output tokens per second and in p99 TTFT against the default arm, every run, and the range of the default engine over all switches |
| T3 | `table_env.py` | every point, `models.toml` | machine, versions, power, thermal, load and swap over the result set; model and data revisions with sha256 |
| T4 | `table_decomposition.py` | b3, b3i | mlx-lm default and tuned, slipstream gather and kernel: sustained brackets at 1, 2 and 4 s, p99 TTFT at the highest rate all four measured, footprint delta |
| T5 | `table_ttft.py` | b2 | time to first token against prompt length, idle and under 8 decoding sequences, and for ragged batches, median and range |

`bench/conditions.py` reads the points of `results/quiet` and `power_events.txt` and writes
`conditions.json`: wall time and gate waits per pass, the points that ran with the lid closed, and
the two checks of the lid.

`headline.py` prints C1 (rate ratio against tuned mlx-lm), C2 (footprint ratio) and C3 (kernel
and gather against dense, and the in-model decode step), then whether each kill criterion
fires, does not fire, or cannot be decided from the files present. The rules are applied as
written before any measurement: C1 holds only if the conservative end of the ratio interval is
at least 1.2, and an unknown end (the baseline never failed in the searched range) does not
count; if the HTTP and in-process intervals do not overlap, the lower one is used; the headline
level is p99 TTFT 2 s unless no engine meets it at the lowest searched rate. K4 reads
`checkpoint.json`.

T1 is built from the JSON that `--report-json` makes pytest write: each test's outcome and the
measurement lines it reported. An oracle passes when every one of its tests that ran passed.

`check_readme_numbers.py` reads every number in the prose of `README.md` and
`docs/RESULTS.md` and fails unless each equals some value in the result JSON at the precision
it is written with (`435.2` must lie in `[435.15, 435.25]`). A unit scales the value first: `%`
multiplies a fraction by 100, `ms` and `us` convert seconds, `MiB` and `GiB` convert bytes,
and `MB` or `GB` accept either the decimal or the binary divisor. Code, link targets, dates,
version strings, and numbers glued to letters (model names, shape names like `B8` or `1x1024`)
are not checked. The test fixture in `tests/core/fixtures/check_numbers/` holds a correct
README and a copy with one planted wrong number.
