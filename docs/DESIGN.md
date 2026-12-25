# Design

How slipstream is built and why. Measured results are in [RESULTS.md](RESULTS.md); how to rerun them, and
the measurement protocol, are in [REPRODUCE.md](REPRODUCE.md).

Numbers in this file are test tolerances, sizes, readings printed by the tests, or measurements that settled
a design choice. Timings marked PROVISIONAL were taken while the machine was doing other work. They explain
a decision and are not results.

## Overview

```
  server.py (HTTP, asyncio)        cli.py, replay.py
             |  requests in, token events out  |
             v                                 v
  engine.py       drain inbox -> plan -> execute -> commit -> emit events
                  (one thread owns every MLX object)
             |                                 ^
             v StepPlan                        | StepResult
  core/           scheduler.py, blocks.py, prefix.py      no MLX import, tested on Linux
             |
             v Runner protocol (core/plan.py)
     +-------+-----------------------------+
     |                                     |
  backend_mlx/runner.py                 core/fake.py
  model, attention, kvpool, sampling    toy model, KV-integrity checker, cost model
```

One engine step:

1. The scheduler turns its state into a `StepPlan`: a list of segments. A segment is a run of rows of one
   sequence at consecutive positions, with that sequence's block table. A decoding sequence contributes one
   row, a prompt being read contributes a chunk.
2. The runner packs all rows into one `[N, hidden]` array and runs the transformer once. K and V go into the
   block pool, attention reads them back through the block tables, and logits are computed only for rows
   that need a token.
3. The scheduler commits: lengths advance, full blocks become reusable by other requests, finished requests
   release their blocks, and token events go out.

`core/` has no MLX import. This lets the scheduler, allocator, prefix cache and speculation bookkeeping run
on hosted Linux CI against a toy model that checks every KV read. The `Runner` protocol is the only
abstraction over the backend.

## Blocks and the prefix index

The pool holds a fixed number of blocks of 16 token slots (`--block-size`). Block `b` owns slots `b * BS` to
`(b + 1) * BS - 1`, and position `t` of a sequence lives in slot `table[t // BS] * BS + t % BS`, where
`table` is the sequence's list of block ids.

Prefix reuse works on full blocks. The hash of a block commits to every token before it: `h_i =
blake2b(h_{i-1} | tokens of block i)`, starting from a root that covers the salt, the model fingerprint, the
dtype and the block size. A lookup walks the chain from the root and stops at the first miss. At least one
prompt token is always computed, because its logits are needed. A block is published at commit, after the
runner has written all of its rows, so two requests that overlap in time with the same new prefix both
compute it.

Blocks with no users that are still published stay cached until they are needed. `lru` orders them by last
release, `fifo` by first publish, and `none` never publishes. A finished sequence releases its blocks tail
first, so a parent outlives its children in the eviction order.

Invariants, checked by `BlockAllocator.check()` after every operation in the property tests:

- every block is exactly one of free, cached (no users, published) or live;
- a block's reference count equals its number of occurrences in the tables of live sequences;
- the index maps a hash to a block if and only if that block is published;
- only a block with no users is ever evicted or handed out, and its hash entry goes first;
- no slot of a published or shared block is ever written.

A write to a shared or published block copies it first. With full-block sharing the serving path never needs
that; it happens only through `Scheduler.fork`, which the tests use.

## Scheduler

Scheduling happens at every step, in strict arrival order:

- Every running sequence that finished its prompt gets one decode row. If the pool has no block for it, the
  most recently admitted sequence is preempted by recompute: its blocks are released and it goes back to the
  front of the queue with its prompt plus the tokens it has produced. Its published blocks stay cached, so
  the resume usually finds most of them.
- Waiting requests are admitted until the first one that does not fit. There is no skip-ahead, so a large
  request cannot be starved by small ones.
- Prompts are read in chunks. The budget is 256 prompt tokens per step (`--prefill-tokens`) and 1024 when
  nothing is decoding, over at most 4 prompts per step.

The earliest admitted sequence is never preempted unless it is alone, so it always advances and every
request finishes. `tests/core/test_scheduler_sim.py` checks this on random workloads with small pools.

## Reference forward pass

```
uv run slipstream generate --model smol135 --prompt "The capital of France is" --max-tokens 8 --print-ids
```

`backend_mlx/model.py` runs the transformer on a flat `[N, hidden]` token batch with per-row RoPE positions;
its reference entry point serves one sequence over a contiguous K and V cache (`attention.py`), and the
paged paths are tested against it. Weights are the original safetensors, loaded with `mx.load` into a plain
dict; a stored tied head is checked equal to the embedding and dropped. `generate` runs through the engine;
`--reference` selects this batch-1 path (greedy only).

Logits oracle (O1): `tools/make_oracle.py` runs [mlx-lm](https://github.com/ml-explore/mlx-lm) in a
subprocess on 8 [wikitext-2](https://huggingface.co/datasets/Salesforce/wikitext) test prompts (64 to 512
tokens) and caches its logits at every position, its greedy continuations, and its own noise floor (batch 1
against left-padded batch 4) under `~/.cache/slipstream/oracle/`. `tests/metal/test_logits_oracle.py`
compares slipstream to that reference under teacher forcing and prints the measured deviation, noise floor
and near-tie count. Gates: float32 max abs logit diff at most 2e-3; bfloat16 at most twice mlx-lm's noise
floor. Metal tests run locally with `make test` (CI runs only `tests/core` on Linux).

## Paged KV pool and attention kernel

`backend_mlx/kvpool.py` holds one K and one V array per layer, `[n_kv, blocks * block_size, head_dim]`,
allocated once and written in place by slot index. `paged_attention` in `backend_mlx/attention.py` reads K
and V through a per-sequence block table with two JIT Metal kernels (`mx.fast.metal_kernel`: scores, then a
weighted sum of V) and a softmax between them. It serves one to a few query rows per sequence (decode, and
later speculative verify), does all arithmetic in float32, and never touches padding.

Checks (`make test`, local only since hosted runners have no Metal):

- `tests/metal/test_kernel_vs_sdpa.py`: the kernel against fused SDPA on the same data, with ragged lengths,
  fragmented tables, 1 to 5 query rows, GQA and non-GQA shapes, float32, float16 and bfloat16, and NaN in
  every slot the kernel must not read. float32 inputs agree within 1e-5; half-precision inputs within 1e-4
  before the output cast and within 2 units in the last place after it. A second reference written as
  float64 loops shares no code with MLX attention.
- `tests/metal/test_pool_inplace.py`: 40 decode steps on a 64 MB and a 1 GB pool. A pool that gets copied
  instead of updated in place would show up as step time or peak memory growing with pool size; a control
  test forces such a copy and checks that the measurement sees it.
- `tests/metal/test_pool_dtype.py`: what a float16 pool does to bfloat16 K and V captured from qwen3-0.6b.

Pool dtype. Metal has no native bfloat16, and the kernel is slower on a bfloat16 pool than on a float16 one.
`bench/micro/kernel_dtype.py` times an 8-layer decode step (attention plus the K and V write, no linear
layers, Qwen3-0.6B attention shape, 200 interleaved steps) for bfloat16 weights:

| Shape | dense SDPA, bf16 | kernel, bf16 pool | kernel, fp16 pool |
|---|---|---|---|
| B8 T1024 | 4.02 ms | 7.72 ms (1.92x) | 5.84 ms (1.45x) |
| B32 T512 | 9.09 ms | 17.16 ms (1.89x) | 12.43 ms (1.37x) |
| B8, 1x4096 + 7x256 | 9.71 ms | 8.24 ms (0.85x) | 6.55 ms (0.67x) |

Median step time; ratios are against dense. The quiet numbers for the attention paths are in
[RESULTS.md](RESULTS.md); this table is what the decision was made on. PROVISIONAL: measured on 2026-12-15
on an M2 that was running other jobs (load average near 8); see `results/provisional/kernel_dtype.json` for
quartiles. Dense here is a left-padded contiguous cache, so the paged kernel loses on uniform batches and
wins on the ragged one, where dense attends over padding.

The float16 pool is faster, but it is not exact: of 102.8 million K and V values captured from qwen3-0.6b
over 8 wikitext prompts, 1,032 are smaller than 2**-17 in magnitude and change by up to 3e-8 when stored as
float16 (none is out of range). The rule set before measuring was that the float16 pool becomes the default
only if it changes no value, so the default pool dtype is the weight dtype, and `KVPool(...,
dtype=mx.float16)` stays available as an option.

```
uv run python bench/micro/kernel_dtype.py --out results/provisional/kernel_dtype.json
```

### Gather paths

Two more read paths in `backend_mlx/attention.py`, both `mx.take` of the needed pool slots followed by fused
SDPA:

- `gather_attention`: batched, for several query rows per sequence. It gathers every sequence's context into
  a padded `[B, n_kv, T, D]` copy and applies a bool mask. Same contract as `paged_attention`, so it is also
  the `attn_mode=gather` ablation for decode.
- `prefill_attention`: one prefill chunk at a time. It gathers the context plus the chunk and uses
  `mask="causal"`, which MLX aligns lower right when there are fewer queries than keys.

`tests/metal/test_gather_paths.py` checks both through fragmented tables against SDPA on a dense copy of the
same data, and the causal prefill against an explicit lower-right mask (float32, max abs diff at most 1e-6).

The kernel's cost grows with the number of query rows per sequence (QN), while the gather is paid once per
call. `bench/micro/paged_attn.py` sweeps QN 1, 2, 5 and 9 on two shapes, B8 T1024 and B8 1x4096 + 7x256.
Time of the attention path (K and V projections, cache write, read) with the kernel over the same with the
gather, summed over both shapes, from the quiet pass (`results/quiet/full/b7/`):

| Pool dtype | QN 1 | QN 2 | QN 5 | QN 9 |
|---|---|---|---|---|
| float16 | 0.390 | 0.511 | 0.776 | 1.121 |
| bfloat16 | 0.532 | 0.864 | 1.136 | 1.400 |

`kernel_max_q`, the largest row count still sent to the kernel, is therefore 5 for a float16 pool and 2 for
a bfloat16 pool (`default_kernel_max_q` in `attention.py`).

## Flat-batch forward pass and runner

`backend_mlx/runner.py` turns one step plan (a list of segments: rows of one sequence at consecutive
positions, with that sequence's block table) into one lazy graph and one `mx.eval`. All rows of all
sequences are packed into a single `[N, hidden]` array, so every linear layer runs once per step and nothing
is padded. In each layer the rows' K and V are scattered into the pool first, then each row reads its
context back through one of three paths:

| Rows | Path |
|---|---|
| one row per sequence (decode) | block-table kernel, one query row |
| 2 to `kernel_max_q` rows per sequence (verify) | the same kernel with a per-sequence row count |
| more rows than that per sequence | batched gather plus fused SDPA with a mask |
| prefill segments | per-segment gather plus fused SDPA with a causal mask |

`attn_mode="gather"` sends the first two rows of the table to the batched gather as well (the ablation).
Logits are computed only for sampled rows. Sampling runs in the same graph (`backend_mlx/sampling.py`):
softmax at the row's temperature, top-k then top-p, and the token is read off the cumulative distribution at
a uniform that depends only on the request's seed and the token's position, so a request's tokens do not
depend on what else is in the batch. A plan is validated before anything is written (the kernels do no
bounds checks).

Checks, all in float32 on a pool whose slots start as NaN and whose blocks come from a shuffled free list:

- `tests/metal/test_paged_vs_contiguous.py`: the 8 wikitext prompts (1,792 positions), fed as uneven prefill
  chunks, one-row decode steps and 2 to 6 row verify segments with staggered starts, against the same
  sequences run alone through the contiguous reference. smol135 and smol360, kernel and gather modes, block
  sizes 4, 16 and 64. Largest logit difference: 1.24e-4 (smol135) and 2.99e-4 (smol360), gate 1e-3; one
  position is a near-tie (reference top-2 margin under 2e-3) and no argmax differs; the 16-token greedy
  continuation matches on 8 of 8 prompts in every configuration.
- `tests/metal/test_flat_batch.py`: one plan mixing 3 decode rows, a 3-row verify segment and 2 prefill
  segments; every sampled row is within 5.9e-5 of the same row run alone (gate 1e-3).
- `tests/metal/test_sampling.py`: 100,000 draws over a 50-token distribution pass a chi-square test against
  the exact distribution (p = 0.50 at T 1.0, p = 0.32 at T 0.7) and fail it against a temperature 10% lower
  (the control); 1,515 rows with mixed temperature, top-k and top-p settings pick the same token as a
  float64 reference; four requests on smol135 give the same 24 tokens alone and inside a batch.
- `tests/metal/test_pool_inplace.py`: with the runner in the loop the pool is still written in place. Peak
  minus active memory over 40 decode steps on a 1 GB pool stays under 4 MB (gate 64), and holding a stale
  reader of one pool array on purpose raises it to 257 MB.

## Engine

`engine.py` runs the step loop: drain submitted and cancelled requests, ask the scheduler for a step plan,
execute it, commit the sampled tokens. The same loop drives the toy runner of the simulator and `MLXRunner`;
`backend_mlx/loader.py` builds the real one (`load_model`, `build_engine`). The prefix cache is keyed by a
fingerprint of the checkpoint (repo, revision and safetensors sha256 from `models.toml`) and the weight and
pool dtypes, so two models never share cached blocks.

```
uv run slipstream generate --model smol135 --prompt "The capital of France is" --max-tokens 8 --print-ids
uv run slipstream replay --trace examples/trace_small.jsonl --runner mlx --model smol135 \
    --kv-blocks 256 --timing closed --concurrency 1 --out .scratch/rm.jsonl
```

`generate` accepts `--temperature`, `--top-p`, `--top-k` and `--seed`. `replay --runner mlx` checks the
trace's `tokenizer` against the model before loading it: a model accepts its own repository id and that of
every pinned model with an identical `tokenizer.json` (the SmolLM2 sizes share one). Times in a real replay
report are wall-clock times, whatever else the machine was doing.

Checks (float32, teacher forced with the contiguous reference's greedy continuation, every output position
compared; gate as above: max abs logit diff 1e-3, argmax equal outside near-ties):

- `tests/metal/test_batched_vs_unbatched.py` (O3): 12 requests of 23 to 200 prompt tokens, each alone and
  all together with staggered arrivals, at most 6 running, a 64-token prefill budget (prompts are chunked
  and share steps with decode rows) and a 24-block pool that forces 2 recompute preemptions (282 rows
  recomputed). Largest difference, together against alone: 6.44e-5 on both smol135 and smol360. A
  free-running greedy run of the same configuration with the prefix cache on matches the reference
  continuation on 12 of 12 requests.
- `tests/metal/test_prefix_cached.py` (O4): 9 requests sharing a 100-token prefix, one of them a second turn
  that reuses blocks its first turn filled while decoding. With the cache on, requests hit 96 and 128
  tokens; with it off, 0; cached and uncached logits differ by at most 8.54e-5. Under eviction pressure (at
  most 3 cached blocks, or a 16-block pool) hits are partial and logits still agree. After a fork inside a
  shared, partly filled block, with parent and child forced along different continuations, exactly one block
  is copied and both match their own reference.
- `tests/metal/test_replay_mlx.py`: the example trace on smol135 gives the same `cached_tokens`,
  `computed_tokens` and `output_tokens` per call as the simulated runner (closed timing, concurrency 1),
  with `simulated: false`; `generate` through the engine prints the same ids as the batch-1 reference path.

Seeded bugs used to check these tests have power (each made a test fail): skipping the block copy of
copy-on-write (fork logits off by 8.87), a block hash that covers only part of a block (wrong cache hits,
logits off by 7.76), sampled tokens handed to the wrong sequence (free run diverges), and a preempted
request resuming one token short (a position sampled twice).

## Speculative decoding: scheduling

With a draft model, every sequence has two KV spaces, target and draft, that share one block table, so
sharing, eviction, copy-on-write and preemption apply to both at once. Each engine step is one iteration
(`scheduler.plan_spec`, `spec.SpecController.execute`, `scheduler.commit_spec`). For a sequence with pending
token `x` at position `L`, the draft runs `K` steps batched over all speculating sequences and proposes `d_1
.. d_K`, the target scores `[x, d_1 .. d_K]` in one step next to the iteration's prefill chunks, and the
rejection rule ([arXiv 2211.17192](https://arxiv.org/abs/2211.17192) and [arXiv
2302.01318](https://arxiv.org/abs/2302.01318); the numpy reference is `core/specmath.py`) accepts `a` drafts
and draws one more token. Randomness is keyed by (seed, position, stream), so the output of a request does
not depend on what else is in the batch.

The target then holds `L + a + 1` committed positions and the draft `min(L + a + 1, L + K)`: after a fully
accepted iteration the draft is one position behind and its next first step has two rows. Rows past those
lengths are tentative; a block is published to the prefix cache only when all of its rows are committed in
both spaces, and copy-on-write copies each space up to its own length. A preempted sequence that already has
output resumes by prefilling every token except the pending one, then speculates from the same position.
Under teacher forcing the drafts are the recorded tokens, so a forced request commits up to `K + 1` tokens
per iteration.

The simulator runs this with two toy runners (`core/fake.py`): the draft model is the toy target plus seeded
noise. Checks, all in `tests/core` (they also run on Linux CI):

- `test_spec_sim.py` (O9 with speculation): 200 random workloads for each of K = 1, 4 and 7, with tiny
  pools, preemptions (also while the draft is one behind), cancels, forks, shared prefixes, EOS and teacher
  forcing. Both runners check that every KV position a row reads resolves through the table to the right
  record, the harness checks the allocator invariants and that no write lands in a shared or published block
  after every step, and every output must equal the same request run alone through the reference iteration
  (`spec_expected`). Greedy speculation equals plain greedy decoding for every draft noise level tried.
- The same file runs 100,000 sampled requests (vocabulary 12, temperature 1, K = 1) through the scheduler
  and controller and tests output tokens 2 to 4, which are produced by speculative iterations including
  catch-up ones, against the exact joint distribution of the target alone: chi-square p = 0.61 on 989 pooled
  bins. The same test with a wrong acceptance rule (after a rejection, draw from `p` instead of the
  residual) gives p = 0 on 20,000 requests.
- `test_mutants.py`: a seeded bug that publishes blocks holding tentative rows is caught.

## Speculative decoding on MLX

`build_engine(lm, kv_blocks, draft=draft_lm, spec_k=K)` gives the engine a second `MLXRunner` for the draft
model with its own KV pool of the same geometry. The allocator and the block table of a sequence serve both
pools (position `t` of a sequence sits at the same slot index in each), and the prefix-cache fingerprint
covers both checkpoints, because a cached block holds KV of both. Both models must use the same tokenizer.
Every request of such an engine speculates; `K` is fixed per engine, and the `K` draft steps of an iteration
are `K` separate evals.

Acceptance runs where the distributions are, on the GPU. Both runners keep the processed distributions of
their sampled rows (after temperature, top-k and top-p, the ones the tokens were drawn from), and
`sampling.spec_accept` applies the rejection rule to all sampled sequences of an iteration at once, in
float32: accept `d_i` iff `u_i * q_i(d_i) < p_i(d_i)`, then draw the next token from `norm(max(p - q, 0))`
at the first rejection, or from `p_{K+1}` when every draft was accepted. Greedy sequences never compute a
distribution: a draft is accepted iff it equals the argmax of the verify row's logits.

```
uv run slipstream generate --model smol360 --draft smol135 --spec-k 4 --temperature 0 \
    --prompt-file examples/prompt.txt --max-tokens 128 --stats --print-ids --dtype float32
```

prints the ids and `stats: 128 tokens, 35 speculative iterations of K=4, acceptance rate 0.657 (92/140
drafts), 3.63 tokens per iteration, 19 draft catch-ups`. The ids equal those of the same command without
`--draft`. That equality is a float32 statement. With the checkpoint's bf16 weights (the default `--dtype`)
the two runs of this example agree on the first 20 tokens and then part: plain decoding reads the pool one
row at a time and a verify step reads it five rows at a time, the two paths round differently, and bf16
logits of this size are spaced 0.125 apart, so two close candidates can come out in a different order.

Checks, all on the smol135 (draft) and smol360 (target) pair in float32 (`tests/metal`):

- `test_spec_greedy.py` (O5): 16 prompts by 96 tokens, free running. Speculative greedy output must equal
  plain greedy output up to the plain run's first near-tie (top-2 logit margin below 2e-3), and at least 12
  of 16 prompts must match in full. Measured: 16 of 16 match in full for K = 1, 2, 4 and 7, one request at a
  time and batched, and for K = 4 on a pool of 48 blocks with 10 preemptions. The K = 4 runs accept 1,103 of
  1,840 drafts and take the two-row catch-up step about 190 times. (One request at a time at K = 1, 2 and 7
  needs `--runslow`.)
- `test_spec_accept_math.py`: `spec_accept` equals the float64 reference `core/specmath.accept` on 1,000 of
  1,000 random cases (vocabulary 5 to 40, K 1 to 7, masked rows, 202 full acceptances). O6b: on 141 `(p, q)`
  rows logged from a real speculative run, `min(p, q) + (1 - sum(min(p, q))) * residual(p, q)` equals `p` to
  1.8e-7 (gate 1e-5).
- `test_spec_distribution.py`, path test: because the uniforms are keyed by (seed, position, stream), the
  engine's sampled speculative output can be compared token by token with the numpy reference driven by
  plain forward passes of both models. 8 of 8 prompts agree on all 24 tokens (temperature 1.0 with top-k 4,
  and temperature 0.8 with top-p 0.95; 17 catch-ups).
- `test_spec_distribution.py`, exact test (O6c, `--runslow`; it took 20 minutes on a loaded machine, a
  provisional figure): 20,000 requests with seeds 0 to 19,999 at temperature 1.0, top-k 4, K = 3, four
  output tokens each (the first is sampled without speculation, the next three by speculative iterations),
  against the exact joint distribution over the 256 outcomes from 85 plain forward passes of the target:
  chi-square 253.0 on 233 pooled bins, p = 0.16, no sample outside the 256 outcomes, draft acceptance 0.43.
  Negative control on the same seeds (after a rejection the token is drawn from `p` instead of the
  residual): chi-square 9,954.6, p = 0.
- `test_prefix_cached.py` (O4 with a draft): the prefix-cache schedules of the engine section run again as
  speculative iterations. Under teacher forcing the target's verify rows and the draft's rows are compared
  with each model's own contiguous reference: worst difference 9.2e-5 (gate 1e-3) over cache on, cache off,
  eviction pressure and a fork that copies one block in each pool; cached tokens per request are the same as
  without a draft.

Limits. The top-k and top-p filters sort the whole vocabulary for every sampled row, and a verify step
samples `K + 1` rows per sequence, so sampled speculation pays that cost `K + 1` times per iteration; it has
not been optimized. `K` does not adapt to the acceptance rate. The bf16 statement above applies to every
comparison between two runs that batch differently.

## OpenAI-compatible server

```
uv run slipstream serve --model smol135 --port 8080
curl -s localhost:8080/health
curl -sN localhost:8080/v1/completions \
    -d '{"model":"smol135","prompt":"Hello","max_tokens":8,"stream":true}'
```

`server.py` runs [starlette](https://github.com/Kludex/starlette) on
[uvicorn](https://github.com/Kludex/uvicorn) in front of one engine. The model loads before the port opens,
so `/health` answers 200 as soon as the server accepts connections. One engine thread owns every MLX object
(weights, pools, engine) and steps the engine while it has work; HTTP handlers on the asyncio loop tokenize
the request, check it against the scheduler limits, hand it to the engine thread, and receive token and
finish events back through `loop.call_soon_threadsafe`.

Endpoints: `POST /v1/completions`, `POST /v1/chat/completions` (server-sent events when `stream` is true,
ending with `data: [DONE]`), `GET /v1/models`, `GET /health`, `GET /metrics` (JSON counters from the engine
thread: steps, running and waiting sequences, live, cached and peak blocks, preemptions, finished requests
by reason, generated, prompt and cached tokens).

Parameters: `model`, `prompt` (a string, a list of token ids, or a batch of one) or `messages` (text content
only), `max_tokens` (and `max_completion_tokens` for chat), `temperature`, `top_p`, `top_k` (0 or -1 for no
filter), `seed`, `stop` (a string or a list), `stream`, `stream_options.include_usage`, `ignore_eos` and
`chat_template_kwargs` (for example `{"enable_thinking": false}` for Qwen3). Defaults follow the OpenAI API:
temperature 1.0, top_p 1.0, 16 tokens for completions; chat requests without a limit get
`--default-max-tokens` (256). `usage` carries `prompt_tokens_details.cached_tokens`, the prompt tokens
served from the prefix cache.

- Chat prompts are rendered with the model's own Jinja chat template, in the same sandboxed environment and
  with the same options as `apply_chat_template` of
  [transformers](https://github.com/huggingface/transformers); a test checks that the rendered text and
  token ids equal transformers' for SmolLM2 and Qwen3 (Qwen3 also with `enable_thinking` false).
- Text is streamed through an incremental detokenizer that holds back a partial UTF-8 character until it
  completes, so no streamed delta carries a replacement character and the deltas join to the full decode.
  Special tokens are not shown, and neither is the EOS that ends a request.
- A stop string ends the response with `finish_reason: "stop"` and cancels the request in the engine. Text
  that might be the start of a stop string is held back until it can be ruled out. `usage.completion_tokens`
  counts every generated token, including an EOS that ends a request and the token that completed a stop
  string.
- A client that disconnects cancels its request, streaming or not, and its blocks are freed at the engine's
  next step.
- Refused with HTTP 400 and an OpenAI-style error body naming the parameter: `n` or `best_of` above 1,
  `logprobs`, `top_logprobs`, `echo`, `suffix`, `tools`, `tool_choice`, `functions`, `function_call`,
  `logit_bias`, presence, frequency and repetition penalties, a non-text `response_format`, batched prompts,
  values of the wrong type or out of range, and requests whose prompt plus `max_tokens` exceed the
  scheduler's limits (checked before any byte is streamed). A `model` other than the served name is a 404.

`slipstream serve` flags: engine settings `--dtype`, `--kv-blocks` (default 512), `--block-size`,
`--max-seqs`, `--max-seq-len`, `--prefill-tokens`, `--evict`, `--cache-blocks`, `--attn-mode` and
`--mlx-cache-mb`, plus `--served-model-name`, `--host`, `--port`, `--default-max-tokens` and `--log-level`.
It serves one model and has no draft model option yet.

Checks (`tests/metal/test_server.py`, O11): the server runs smol135 in a subprocess on a free port and is
driven with [httpx](https://github.com/encode/httpx) and with the
[openai](https://github.com/openai/openai-python) Python client (pointed at localhost only). A greedy
completion of "The capital of France is" returns the text of the mlx-lm reference token ids; streamed and
non-streamed responses give the same text, for completions and chat; the second of two requests sharing a
172-token prompt reports 160 cached tokens (ten full 16-token blocks); stop strings cut the text and the
token count; a client that disconnects mid-stream, or before a non-streamed answer, leaves 0 live blocks;
six concurrent seeded requests each finish with their full token count. On both endpoints, streamed and not,
a sample of the refusals (`n`, `logprobs`, `echo`, `tools`, batched prompts, out-of-range and oversized
requests, an empty prompt) returns 400 with the right `param`; `tests/core/test_server_parse.py` covers each
refused parameter on its own.

Limits. With bf16 weights a seeded sampled request is reproducible when sent alone, but the same seed inside
a different batch can give different tokens: bf16 logits of this size are 0.125 apart and the batch shape
changes how they round. The server tests check determinism for a request sent alone twice, not equality
across batches.

## Decisions

| Decision | Reason | Rejected |
|---|---|---|
| Decode attention reads the pool through the block table in a Metal kernel | It avoids the copy that a gather makes on every step. In the quiet pass it is faster than gather on all 7 shapes in both dtypes, and slower than dense attention on uniform batches ([RESULTS.md](RESULTS.md)) | gather as the default; it stays as `--attn-mode gather` for the ablation |
| No contiguous tail buffer per sequence | The hybrid variant in `bench/micro/paged_attn.py` costs 0.92x to 1.02x the plain kernel's attention time in the quiet pass, without the flush it would need. That does not pay for a second buffer | hybrid tail plus kernel |
| Up to `kernel_max_q` query rows per sequence in the kernel, a batched gather above it | The kernel's cost grows with the row count while the gather is paid once per call. The quiet sweep gives the defaults, 2 rows for a bfloat16 pool and 5 for float16 | one path for all row counts |
| Flat token batch | Linear layers run once per step on real rows only | padded `[batch, length]` arrays |
| One owner of the pool arrays, one `mx.eval` per step | A second reader of an old pool array turns an in-place write into a copy of the whole array, silently. `test_pool_inplace.py` guards it | lazy evaluation across steps |
| Synchronous step loop | Lookahead with `mx.async_eval` lost its A/B (below) | pipelined decode steps by default |
| Block hashes for the prefix cache | They fall out of the paged pool: one lookup per full block | a radix tree over tokens |
| Target and draft share one block table | Sharing, eviction, copy-on-write and preemption then apply to both models at once | a second allocator for the draft; switching speculation off per request |
| Randomness keyed by (seed, position, stream), sampling by inverse CDF | A request's draws do not depend on what else is in the batch | one random key per step |
| Preemption by recompute, last admitted first | On unified memory a swap would copy within the same memory | swapping blocks out |
| Weights and pool stay in the checkpoint's bfloat16 | The comparison with mlx-lm must use the same weights on both sides, and a float16 pool changes some values (above) | float16 by default; it is available with `--dtype float16` |

## Performance options and their A/B tests

PROVISIONAL: both runs were on a machine doing other work. Defaults live in `src/slipstream/core/tuning.py`.
A candidate becomes the default only with a lower median and non-overlapping interquartile ranges, over 5
alternations in ABBA order.

The step profile (`bench/micro/step_profile.py`, eight 256-token prompts on Qwen3-0.6B, 64 decode steps)
puts the median step at 40.46 ms: eval 39.57 ms, graph build 0.79 ms, host work 0.10 ms. The gap to mlx-lm's
decode step is therefore not Python bookkeeping; it sits inside eval.

| Option | Default (A) | Candidate (B) | Result |
|---|---|---|---|
| Lookahead: build and launch the next pure decode step with `mx.async_eval` while the current one runs (`--lookahead`) | synchronous, 40.11 ms per step | lookahead, 40.77 ms per step | B slower, IQRs apart; stays off |
| Kernel `SPAN` and threadgroup sizes (one-at-a-time sweep at B8 T1024, then the best value of each against the default) | 4, 64, 128: 61.82 ms per step | 16, 256, 128: 62.13 ms per step | IQRs overlap; default kept |
| `kernel_max_q` on a bfloat16 pool (attention calls alone, B8 T1024, kernel against batched gather) | 2 | 3 to 5 | tie at 2 rows (1.79 against 1.80 ms); gather faster from 3 rows (1.99 against 2.57 ms) to 5 (2.77 against 4.14 ms); stays 2 |

Lookahead can hide at most the host and build time of a step, about 2% here, and the lookahead arm came out
1.6% slower; where that extra time goes was not profiled. Greedy tokens were identical in both arms. The
lookahead path stays in the engine behind the flag, tested for equality with the synchronous loop. Both runs
were on a machine doing other work (load average about 2.5).

Speculation and weight dtype, same rule (`perf_ab.py --only 4,5`, written into the same JSON; load average
5.5 to 11, so provisional):

| Option | Default (A) | Candidate (B) | Result |
|---|---|---|---|
| Fused speculative iteration, `tail`: the first K - 1 draft steps one eval each, then the last draft step, the verify step and the acceptance rule in one graph (smol360 with smol135 drafting, K 4, B8, 256-token prompts, bf16) | step by step: 148.09 ms per iteration greedy, 148.64 ms at T 0.8 | 146.22 ms greedy, 148.09 ms at T 0.8 | IQRs overlap at both temperatures; default kept |
| Fused speculative iteration, `full`: the whole iteration in one graph (same shape, greedy) | 150.04 ms per iteration | 144.84 ms | B faster, IQRs apart, but it fails the pool guard (below); not adoptable |
| float16 weights (cast at load, float16 pool) against the checkpoint's bfloat16 (bfloat16 pool), Qwen3-0.6B, B8 T256 decode | 59.13 ms per step | 49.01 ms per step | B faster, IQRs apart; overflow check passed; not made the default (below) |

Both fused modes give exactly the step-by-step tokens and speculation counters
(`tests/metal/test_spec_one_graph.py`: float32, greedy and sampled requests, staggered arrivals, K 1 and 4,
with preemption). The pool guard is O10 with speculation: `tail` writes each pool once per eval and stays in
place (peak minus active about 11 MB at 1 GB pools), while `full` writes the draft pool K times inside one
eval, and MLX keeps every buffer that an earlier kernel of the same eval read until its command buffer
completes, so those writes become copies (peak minus active about 1.28 GB). `spec_graph` stays `"steps"`.

The float16 overflow check runs the 8 wikitext prompts of the logits oracle (64 to 512 tokens) through the
float16 model and takes the largest absolute value of every intermediate of each layer: the maximum is 7232
(layer index 25; every layer from index 2 on reaches about 7200) against the 3e4 limit, all finite. Greedy
tokens of the two arms agree on 204 of 314 generated tokens: 4 of the 8 requests part from the bf16 run,
first at token 6 to 22. The weights stay in the checkpoint dtype by default because the head-to-head runs
both MLX engines on the same bf16 weights; `--dtype float16` turns the cast on. Choosing K automatically
from the acceptance rate was planned and not built.
