<h1 align="center"><img src="docs/brand/wordmark.svg" alt="slipstream"></h1>

<p align="center">An LLM inference engine written from scratch for the Mac. It served the same requests in
2113 MiB of working memory where mlx-lm needed 3689 MiB.</p>

<p align="center"><img src="docs/hero.gif" alt="The demo page: a chat streams next to the block pool that
holds the memory of every chat, above a race between slipstream, mlx-lm and llama.cpp"></p>

`open demo/index.html` plays this demo in a browser. It replays a recorded run and the committed benchmark
results, so it needs no model and no network.

slipstream runs on Apple silicon through [MLX](https://github.com/ml-explore/mlx). It has its own
transformer forward pass over standard safetensors checkpoints ([Qwen3](https://huggingface.co/Qwen/Qwen3-0.6B) and
[SmolLM2](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct)), a paged KV cache read by Metal
kernels that compile at run time, continuous batching, prefix caching, speculative decoding with a draft
model, and an OpenAI-compatible streaming server. [mlx-lm](https://github.com/ml-explore/mlx-lm) and
[llama.cpp](https://github.com/ggml-org/llama.cpp) appear only as test references and baselines.

## Results

Measured on one Apple M2 (MacBook Air, 10-core GPU, 16 GB, no fan), serving Qwen3-0.6B from its published
bfloat16 weights:

- **Memory.** On the same request schedule, slipstream needs 2113 MiB beyond the loaded model and mlx-lm
  needs 3689 MiB, a ratio of 1.75. The target was 2.
- **Cost of paging.** The attention path (K and V projections, cache write and read) takes 1.53x to 2.19x as
  long through a block table as with a dense contiguous cache on uniform batches of 8 or more. On two
  batches that mix long and short contexts it takes 0.91x and 1.04x.
- **Request rate.** Not established in the registered study, whose claims, targets and protocol were fixed
  before anything was measured. slipstream passed a p99 time to first token of 2 s at 0.386 requests per
  second in the rate search and failed at 0.420, but 0.386 did not hold when it was run again (p99 2.40 s).
  The mlx_lm.server baseline ran out of memory in every run, so there is no valid rate to compare with.

  **Follow-up: established, narrowly.** A second pass, designed with those results known, ran both servers
  on new draws of requests and started mlx_lm.server with `--prompt-cache-size 0`, which is not its default.
  slipstream passed 2 s at 0.386 requests per second (p99 1.998 s) and mlx_lm.server failed at 0.25
  (p99 2.68 s), a ratio of at least 1.54 where the target was 1.2. slipstream had 15 of 1500 requests over
  2 s, the most that still passes. See [docs/FOLLOWUP.md](docs/FOLLOWUP.md).

Throughput in output tokens per second, closed loop, median of 3 runs:

| Prompts | Batch | slipstream | mlx-lm | llama-server (f16), not like for like |
|---|---|---|---|---|
| uniform, 256 tokens each | 1 | 48.1 | 62.8 | 62.8 |
| | 8 | 149.6 | 189.9 | 281.8 |
| | 32 | 291.8 | 377.8 | 417.5 |
| mixed, one of 2048 tokens, the rest 128 | 1 | 29.9 | 35.9 (over budget) | 39.0 |
| | 8 | 128.8 | 66.1 (over budget) | 228.0 |
| | 32 | 318.3 | 191.2 (over budget) | 448.6 |

slipstream is slower than mlx-lm at every uniform batch size and faster at every mixed batch size from 2 up.
Those two ran the same prompts inside the benchmark process. The mixed mlx-lm runs went over the benchmark's
memory budget (10.59 to 10.78 GiB against 9.31) and grew swap, so mlx-lm may do better there with more
memory. llama-server shows the highest numbers from batch 2 up, but it ran as an HTTP server and got other
prompts of the same lengths, so that column is a rough reference and not a controlled comparison.

The registered study met neither of its two targets, memory and request rate, and the follow-up does not
change its verdicts. [docs/RESULTS.md](docs/RESULTS.md) has every number, the verdicts, and the runs that
failed.

## Reproduce

On a Mac with Apple silicon and [uv](https://github.com/astral-sh/uv):

```
uv sync
uv run slipstream fetch --set dev     # three small models and a text sample, 2.5 GB
uv run pytest -q
```

`uv run python bench/figures/headline.py --results results/quiet` computes the registered numbers above from
the committed runs, and `uv run python bench/followup_report.py` those of the follow-up. Measuring them again
takes close to two days on an idle machine, and about 10 hours more for the follow-up;
[docs/REPRODUCE.md](docs/REPRODUCE.md) has the commands, the baselines and the protocol.

To try the engine:

```
uv run slipstream generate --model qwen3-0.6b --prompt "The capital of France is" --max-tokens 32 --temperature 0
uv run slipstream serve --model qwen3-0.6b --port 8080      # keeps running; stop it with Ctrl-C
```

and, in a second terminal while the server runs:

```
curl -sN localhost:8080/v1/completions \
    -d '{"model":"qwen3-0.6b","prompt":"Hello","max_tokens":32,"stream":true}'
```

## Throughput and latency

![Output tokens per second against batch size](docs/figures/F1_throughput.png)

![Time to first token and time per output token against request rate](docs/figures/F3_load.png)

Both figures show the registered study only. The second is an open-loop load over HTTP with prompt and output
lengths from the [BurstGPT](https://github.com/HPMLL/BurstGPT) trace. Shaded bands are the 2 s brackets of
the rate search; none of them passed its confirmation runs, so they are not sustained rates. mlx_lm.server is
missing because none of its runs was valid.

## How it differs from mlx-lm and vllm-metal

**mlx-lm** (0.32.2, the version measured here) keeps one contiguous cache per batch, padded to the longest
sequence. slipstream keeps KV in fixed-size blocks, packs the rows of all sequences into one flat array and
pads nothing. Requests share cached prefixes block by block, where mlx_lm.server copies a whole cache per
request. mlx_lm.server turns batching off when a draft model is loaded; slipstream speculates inside the
batch.

**[vllm-metal](https://github.com/vllm-project/vllm-metal)** already has a paged Metal attention kernel,
[vLLM](https://github.com/vllm-project/vllm)'s scheduler and prefix cache, several kinds of speculative
decoding, and far more models. Paged attention on a Mac is not new here. What slipstream offers next to it
is a much smaller code base, sampled requests that speculate too (vllm-metal's documentation, read on
2026-12-25, says it drafts only for greedy requests), and the cost of paging measured against dense
attention and against a gather. The two were not benchmarked against each other.

To serve models on a Mac, use one of those projects or llama.cpp.

## Limitations

What failed, or was not run:

- The registered request-rate comparison has no valid HTTP baseline, and no engine in it, slipstream
  included, has a confirmed request rate at a p99 time to first token of 2 s. In a separate diagnostic, one
  run per arm, mlx_lm.server ran out of memory again with its prompt cache on and finished with the cache
  off. The follow-up rests on that change of the baseline.
- slipstream's pass in the follow-up is marginal. The 95% interval of its p99 at 0.386 requests per second is
  1.75 to 2.13 s, and the same rate failed on the requests of the registered study. Its tokens also came more
  slowly, 59 ms each against 42 ms for mlx_lm.server at 0.25. llama-server was not part of the follow-up.
- The memory comparison uses an mlx-lm that could not be tuned, because every tuning run of its server failed.
  It was not repeated in the follow-up.
- llama-server was not given the prompts of the other two engines in the throughput table above.
- The registered attention-cost runs were all made with the laptop lid closed. The follow-up repeated them with
  the lid open, days later, and got 1.53x to 1.82x on uniform batches of 8 or more.
- The load client sent 99% of its requests within 3.88 ms of their time and the latest one 903 ms late. No
  verdict changes when latency is counted from the scheduled time instead of the send.
- mlx-lm and llama-server went over the runner's memory limit in some runs. Those numbers are kept and
  marked.
- Speculative decoding is no general win. With the best draft length it gains up to 1.64x at 2 sequences and
  loses at 16 on every pair and temperature tested.
- Most ablations (block size, pool dtype, chunked prefill, prefix cache, weight dtype) show no effect that
  the noise of the runs would allow to call.
- Bursts were not tested: arrivals are Poisson, and only the request lengths come from the trace.

What the engine does not do:

- Quantized weights, multimodal input, LoRA, logprobs, tool calls, or more than one completion per request.
- Speculation in the server. `slipstream serve` has no draft model option; `generate` and the Python API do.
- Exact equality across batches in bfloat16. Two runs that batch differently can part where two candidate
  tokens are nearly tied. The equality tests run in float32.

These results hold for small models on this one machine.

## Correctness

The tests compare the reference forward pass with mlx-lm's logits, every paged, batched, preempted and
prefix-cached path with that reference, speculative greedy output with plain greedy output, and sampled
speculation with the exact target distribution. The allocator and scheduler run against a toy model that
checks every KV read, with seeded bugs that the tests must catch. [Table T1](docs/figures/T1_oracles.md)
lists each check with its tolerance and measured value.

## Layout

```
src/slipstream/
  core/          allocator, prefix index, scheduler, replay trace, simulator (no MLX import)
  backend_mlx/   weights, KV pool, attention kernels, forward pass, sampling, runner
  engine.py  spec.py  server.py  replay.py  fetch.py  cli.py  tokenizer.py
tests/core/      runs anywhere, also on hosted Linux CI
tests/metal/     needs Apple silicon and the downloaded models
bench/           benchmark runner, load client, baselines, figures and tables
results/         quiet/ holds the registered runs, followup/ those of the follow-up, provisional/
                 development data
demo/            the demo page, its recorded run, and the scripts that build and check it
docs/            RESULTS.md, FOLLOWUP.md, DESIGN.md, REPRODUCE.md, figures/, brand/
```

[docs/DESIGN.md](docs/DESIGN.md) explains the architecture and the decisions behind it.
