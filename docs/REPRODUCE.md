# Reproducing the results

Needs a Mac with Apple silicon, [uv](https://github.com/astral-sh/uv) and, for the llama.cpp baseline,
Homebrew. Xcode is not needed: the Metal kernels compile at run time. The core tests also run on Linux.

## Check the code

```
uv sync
uv run slipstream fetch --set dev     # 2.5 GB into ~/.cache/slipstream
uv run pytest -q                      # 6 to 10 minutes on an M2
```

`models.toml` pins every model and data file to a full revision with its size and sha256 (regenerate with
`uv run python tools/pin_models.py`). `slipstream fetch` resumes partial files and refuses any file whose
size or sha256 does not match; a second run only rehashes what is on disk. Set `SLIPSTREAM_CACHE` to use
another folder. On 2026-12-25 a fresh clone with an empty cache passed 713 tests in 7 min 41 s and skipped
the 5 slow ones, which need `--runslow`.

| Name | Source | Set | License |
|---|---|---|---|
| smol135 | [HuggingFaceTB/SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | dev | apache-2.0 |
| smol360 | [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) | dev | apache-2.0 |
| qwen3-0.6b | [Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) | dev | apache-2.0 |
| wikitext2-test | [Salesforce/wikitext](https://huggingface.co/datasets/Salesforce/wikitext), wikitext-2-raw-v1 test split | dev | cc-by-sa-3.0, gfdl |
| qwen3-1.7b | [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B) | bench | apache-2.0 |
| smol1.7b | [HuggingFaceTB/SmolLM2-1.7B-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct) | bench | apache-2.0 |
| burstgpt | [HPMLL/BurstGPT](https://github.com/HPMLL/BurstGPT) release v2.0, `BurstGPT_1.csv` | traces | cc-by-4.0 |
| mooncake-fast25 | [kvcache-ai/Mooncake](https://github.com/kvcache-ai/Mooncake) FAST25 traces at commit `3cca71da` | traces | apache-2.0 |

Metal tests run only on a Mac, so hosted CI (`.github/workflows/ci.yml`) runs `tests/core`, the linter and
the dash check. Two kinds of test measure time and can fail on a busy machine: the load client check in
`tests/core/test_client_mock.py`, which also fails in some runs on an otherwise idle Mac, and the pool
step-time ratio in `tests/metal/test_pool_inplace.py`.

## Recompute the reported numbers from the committed runs

```
uv run python bench/figures/headline.py --results results/quiet
uv run python bench/figures/make_all.py --results results/quiet --out docs/figures
uv run python bench/figures/check_readme_numbers.py
```

The first prints the three claims with their verdicts, the second rebuilds every figure and table, and the
third compares every number in the README and in RESULTS.md with the values in `results/quiet`.

## Rerun the benchmarks

A small run that takes minutes (its numbers mean nothing):

```
brew install llama.cpp
bash bench/baselines/convert_gguf.sh qwen3-0.6b      # f16 GGUF for llama-server, about 1.5 GB
uv run python bench/run.py --smoke --only b1,b7 --out .scratch/smoke
```

Without the GGUF the llama-server points of `b1` fail and the others still run.

The two passes behind the reported numbers ran on a MacBook Air (Apple M2, 8 CPU and 10 GPU cores, 16 GB, no
fan). Leave the machine alone on AC power with the lid open:

```
uv run slipstream fetch --set bench                  # 7.5 GB
uv run slipstream fetch --set traces                 # 60 MB
caffeinate -i uv run python bench/run.py --full --quiet --pass headline --resume --out results/quiet
caffeinate -i uv run python bench/run.py --full --quiet --pass secondary --resume --out results/quiet
uv run python bench/run.py --status --out results/quiet
```

The headline pass took 33 h 50 min and the secondary pass 8 h 38 min on the M2. `--resume` skips points that
are already there, and the repository contains them all, so write to a new folder (`--out`) to measure
again.

## Benchmark runner

`bench/run.py` runs every benchmark as a fixed list of points. A point is one unit of work (one engine on
one configuration, or one rate search) and writes one JSON file, `<out>/<size>/<bench>/<point>.json`,
atomically and only when it finished. `--resume` skips points whose file exists, so a long pass can run
detached and survive an interrupted session; a rate search also keeps one file per measured rate and a
resumed search reads them back instead of measuring again. A run without `--resume` measures everything
again. `--status` compares the files with the plan recorded when the run started and prints `complete` or
what is missing. `--smoke` uses small shapes that keep every process under 3 GB on a shared machine;
`--full` uses the sizes in `SIZES["full"]`. `--pass headline` is tune, B1, B3, B3i, B7 and B7m; `--pass
secondary` is B2, B4, B5 and B6. `--quiet` waits before each point until the 1-minute load average is at
most 2.2 and `pmset -g therm` reports no limit, and only then writes `"provisional": false`. Each point
records the load it started at and the line it was held to (`quiet_gate`), and table T3 counts the points
that started above 1.0.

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

The rate search (`bench/ratesearch.py`) runs a geometric grid from 0.25 requests per second in 2x steps
until every SLO level (p99 TTFT of 1, 2 and 4 s, each with mean time per output token at most 100 ms) fails,
then bisects geometrically 3 times per level between the last passing and the first failing grid rate, so a
bracket is 2^(1/8), about 9%, wide. Confirmation runs both bracket rates of the 2 s level 3 times with 500
requests; a rate passes when the p99 pooled over the 1,500 requests meets the level and at least 2 of the 3
repetitions meet it alone. Ratios between engines are intervals, `[r_pass_a / r_fail_b, r_fail_a /
r_pass_b]`. Every point JSON carries the environment block (git sha, versions, macOS, chip, RAM, load
average, swap, thermal and power before and after), the model revision, weight and pool dtype, the engine
configuration and the seed, and the peak memory of every process the point ran.

Two launch choices apply to every run: both MLX servers run with a 512 MB MLX buffer cache limit
(slipstream's default; `MLX_CACHE_MB` in `mlx_lm_server.sh`, since mlx_lm.server sets none), and
llama-server uses one KV buffer shared by its slots (`-kvu`), so a long prompt is not limited to `ctx /
slots`. Smoke runs only: mlx_lm.server runs with `--prompt-cache-size 0`, because its prompt cache held 5 to
6 GB after a 10-request smoke run and `--prompt-cache-bytes` did not bound it.

B4 to B6 details. B4 writes each converted trace to `.scratch/bench-traces/` and replays it with one loaded
model: a warm-up on the first calls (discarded), cache on and off, then the sweep; the point JSON keeps the
per-call rows of the on and off runs and the unscaled statistics of the same records beside the scaled ones.
B5 runs each batch of wikitext continuation prompts to completion with EOS ignored; `speedup` divides by the
no-draft row of the same batch and temperature, and `decode_speedup` counts only tokens after the last
request's first token. B6 arms differ from the default engine (`evict lru`, the tuned or default slipstream
configuration) in one knob each. Notes that bound what a row says: block-size arms keep the pool's token
capacity; the weight-dtype arm keeps the pool in bfloat16; the BurstGPT prompts share no prefixes, so the
prefix-cache row is the cost of the cache without reuse (B4 measures reuse); the speculation row runs on a
pair's target model; and the contiguous arm of the paged row is the bare model loop over a preallocated
cache with no scheduler, so its difference from the paged arm includes the engine's per-step host work.

## Measurement conditions

### The load gate

Gate amendment of 2026-12-22, written after a failed gate check on the idle machine and before any quiet
point was measured. The line was first set at a 1-minute load of 1.0 without an idle sample. On the idle Mac
(on AC power, the usual desktop apps open, no benchmark, build or test running, CPU about 95% idle) 45
samples taken about every 15 s ran from 1.20 to 2.42, none at or below 1.0, so a 1.0 gate would never start
a point. The new line is 1.5 times the median of those samples (1.49), rounded to one decimal: 2.2. The
samples are in `results/idle_load_2026-12-22.txt`, and `tests/core/test_bench_resume.py` recomputes the line
from them. The thermal check is unchanged, and every point still records thermal state, load average and
swap at its start and end.

### Conditions during the quiet passes

| Pass | Ran | Points | Held back by the gate |
|---|---|---|---|
| headline | 2026-12-22 14:27:57 to 2026-12-24 00:17:51 | 72 of 72 | 20 points, 69 waits of 30 s, about 35 min |
| secondary | 2026-12-24 11:09:30 to 19:47:47 | 22 of 22 | 6 points, 134 waits of 30 s, 67 min |

93 of the 94 points started above the original 1.0 load line and none above 2.2. The Mac was on AC power, no
thermal limit was reported, and every point ran from a clean tree. An earlier start of the secondary pass at
11:06 recorded a tree with an uncommitted file; its six B2 points were set aside unread and B2 ran again.
`results/quiet/conditions.json` has the per-point record. The two B7 files embed the raw output of
`bench/micro/paged_attn.py`, which always writes `"provisional": true` for itself; the flag that counts is
the one at the top level of the point.

**Lid closed at the end of the headline pass.** The power log of macOS (`results/quiet/power_events.txt`)
shows the lid closed at 23:48:47 on 2026-12-23, 29 minutes before the pass ended. The Mac was on AC power
and did not sleep. `bench/conditions.py` lists what ran with the lid closed: the last 458 of the 1166 s of
the mlx-lm memory run of B3i, both B7 points and all 9 B7m points. **So the whole attention-cost claim (C3)
was measured with the lid closed, and no repetition of B7 or B7m has it open.** Two indirect checks are
possible:

- The mlx-lm memory run repeats the schedule of a rate-search run made with the lid open. For the 142
  requests that arrived after the lid closed, the median ratio to the same request with the lid open is
  1.002 for time to first token (quartiles 0.973 and 1.015) and 1.000 for time per output token (0.991 and
  1.003).
- One B7m shape was also run in pass 2 with the lid open, one prompt of 1024 tokens with the kernel: 22.28,
  23.00 and 21.41 ms per decode step closed, 22.04 and 22.14 ms open.

Neither shows an effect of the lid. They cover one mlx-lm run and one of the 7 shapes, so they do not prove
that the other B7 and B7m numbers are free of one. The lid was also closed for 1 s at 11:32:51 on
2026-12-23, during an mlx_lm.server confirmation run that is invalid anyway.

### Why the mlx_lm.server runs died

A diagnostic of 2026-12-24, run after the headline pass and outside the plan fixed before it. It supports no
timing claim and changes no result. `bench/baselines/probe_prompt_cache.py` repeated the first tuning run
(configuration 0, tuning seed, 0.25 req/s) twice, once per arm, with one flag changed:

| Prompt cache | Full-length requests | Server | Metal memory in use, peak | Largest size the prompt cache reported |
|---|---|---|---|---|
| default (10 entries) | 43 of 200 | died, Metal out of memory | 11.27 GiB | 1.13 GiB |
| `--prompt-cache-size 0` | 200 of 200 | stayed up | 3.51 GiB | 0 GiB |

So with this workload on this machine the prompt cache is what runs the server out of memory. The cache
counted at most 1.13 GiB for its own entries, far less than the difference between the two arms; the probe
does not show where the rest is held. The registered runs keep the server's default, so the request-rate
claim stays without a valid HTTP baseline. Data: `results/diagnostic/mlx_server_prompt_cache.json`.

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

Traces. `models.toml` lists BurstGPT v2.0 (`BurstGPT_1.csv`, GitHub release asset, CC-BY-4.0) and the
Mooncake FAST25 conversation and tool-agent traces (raw files at commit `3cca71da`, Apache-2.0) as plain
URLs. The first `fetch --set traces` wrote the size and sha256 it observed into `models.toml`; later fetches
verify against them. The two Mooncake files share their first four lines and differ after that (12,031 and
23,608 lines); the fetch prints the comparison.

`bench/load/workloads.py burstgpt` keeps rows with `Log Type` "Conversation log", a non-zero response (a
zero response is a failed request) and a non-zero prompt: 145,707 of 1,429,737 rows (1,275,518 API log rows
and 8,512 failed rows dropped). Prompts are clipped to 2,048 tokens (3.71% of kept rows) and outputs to 256
(46.08%). The lengths are GPT token counts used as lengths in the serving model's tokenizer; each prompt is
a window of the wikitext-2 test split of that length, decoded to text. Seeds draw from four disjoint pools
of rows (seed mod 4), so the tuning seed 1 and the reporting seed 2 never share a request.

`workloads.py mooncake` converts a Mooncake trace to a `slipstream.replay/v1` trace: lengths divided by
`--scale` (16, so a 512-token hash block becomes 32 tokens) and rounded up, `timestamp` milliseconds to
`arrival_s`, and the tokens of each hash block a fixed function of its hash id (blake2b over the tokenizer's
ordinary vocabulary), so calls that share hash ids share token prefixes. The traces record no sessions, so
each call is its own session.

`bench/load/client.py` is an open-loop client for `/v1/completions`: arrivals are Poisson at `--rate` with a
fixed seed, each request is sent from its own asyncio task at its scheduled time whatever is still in
flight, and the connection pool has no size limit. Requests stream, are greedy, carry no `seed` and set
`ignore_eos` (`--extra-body` adds fields such as `logit_bias` for servers without it). Before the clock
starts it opens a few connections and streams one single-token request, because the first streamed requests
of a run otherwise arrived about 10 ms late. The output JSON holds, per request, the scheduled and actual
send time, time to first token (send to the first chunk with text), the arrival time of every text chunk,
output tokens (from `usage`, else the chunk count) and any error; the summary counts a failed or timed-out
request as an infinite time to first token, so it stays in the denominator and fails the SLO.

Checks (`tests/core/test_client_mock.py`, O12) run the client against `bench/load/mock_server.py`, which
streams with scripted delays and logs each request's arrival: measured time to first token within 5 ms of
the injected delay; with 150 requests at 100 per second against 2 s responses (150 in flight), send times
and server arrival times within 5 ms of the schedule; HTTP 500s and timeouts counted as misses. The two
timing scenarios rerun up to 3 times and pass if one run meets the gate; every run's numbers are printed.
Even so the check fails in some suite runs on this machine (see [RESULTS.md](RESULTS.md)). A client that
waited for responses would miss by seconds.

## Baseline servers and memory sampler

```
brew install llama.cpp                                    # llama-server 1.2.0 (build 13368)
bash bench/baselines/convert_gguf.sh qwen3-0.6b           # f16 GGUF of the pinned safetensors
bash bench/baselines/mlx_lm_server.sh qwen3-0.6b 8081     # mlx_lm.server 0.32.2
bash bench/baselines/llama_server.sh qwen3-0.6b 8082      # llama-server, 8 slots
uv run python bench/baselines/sanity.py --out results/provisional/baseline_sanity.json
uv run python bench/mem.py --selftest
```

Both baselines ([mlx-lm](https://github.com/ml-explore/mlx-lm) and
[llama.cpp](https://github.com/ggml-org/llama.cpp)) run the same Qwen3-0.6B snapshot slipstream loads.
`convert_gguf.sh` runs llama.cpp's `convert_hf_to_gguf.py` from the release tag that matches the installed
`llama-server` (`b13368`, checked against the binary's commit) in a throwaway uv environment under
`~/.cache/slipstream/gguf/` (torch included; safe to delete after the run), and writes `qwen3-0.6b-f16.gguf`
with its sha256 (`9cee2622...7aba`, 1,509,347,264 bytes; the converter keeps the checkpoint's separate
`lm_head` tensor as `output.weight`). The launch scripts `exec` the server binary, so the script's pid is
the server's pid. `mlx_lm.server` requests must use `"model": "default_model"` and must not carry `seed` (a
seeded request is served outside the batch). `llama_server.sh` serves the model under its slipstream name
with continuous batching, the prompt cache and all layers on the GPU; `-np` and `-c` default to 8 and 8192
and can be overridden after the port.

EOS suppression, per engine: slipstream and llama-server take `"ignore_eos": true` in the request.
`mlx_lm.server` has no such field (it ignores unknown fields), so requests carry `logit_bias` -100 on the
EOS ids 151643 and 151645 (mlx-lm's own stop id from `config.json` plus the `generation_config.json` ids).

`bench/baselines/sanity.py` is oracle O13. It starts each engine in turn, sends the same 16 wikitext prompts
(64 to 256 tokens, 64 output tokens, greedy, streaming, no `seed`) through the load client's request code,
closed loop at concurrency 1 and then 8, and applies three gates: output tokens per second at concurrency 8
at least 2x concurrency 1 (the engine batches), `usage.prompt_tokens` equal across engines within 1 token on
every request, and output tokens equal to `max_tokens` on at least 99% of requests. It also records each
engine's tuning flags as its `--help` lists them, with the default as printed or, where `--help` prints
none, as the installed source defines it: `mlx_lm.server --prompt-concurrency` 8, `--decode-concurrency` 32,
`--prefill-step-size` 2048; `llama-server --parallel` -1 (auto), `--ctx-size` 0 (from the model);
`slipstream serve --prefill-tokens` 256, `--max-prefill-segments` 4.

The run in `results/provisional/baseline_sanity.json` (1-minute load average 25.0 at the start and 6.4 at
the end, so the speeds are not results) passed all three gates:

| engine | tok/s at 1 | tok/s at 8 | ratio | full length | footprint after load, peak |
|---|---|---|---|---|---|
| slipstream | 33.26 | 106.99 | 3.217 | 32 of 32 | 2.12 GiB, 2.31 GiB |
| mlx_lm.server | 40.57 | 83.94 | 2.069 | 32 of 32 | 1.33 GiB, 3.28 GiB |
| llama-server | 37.65 | 258.84 | 6.875 | 32 of 32 | 0.96 GiB, 1.32 GiB |

Prompt token counts were identical on all three engines for every request (spread 0).

`bench/mem.py` is the one memory method for every engine: the process's physical footprint
(`ri_phys_footprint` from `proc_pid_rusage`, the number Activity Monitor shows), polled at 5 Hz from a
thread, with named marks such as "loaded" so a run reports its peak minus the footprint after model load.
Resident size would not do: it misses Metal buffers (in the self-test an MLX helper that allocates 512 MiB
grows its footprint by 512.2 MiB and its resident size by 0.2 MiB). The footprint does not include clean
file-backed pages, so llama-server's memory-mapped weights are outside it, which is one reason the
comparison uses the delta after load. `--selftest` starts helpers that allocate and touch 512 MB (a Python
`bytearray` and an MLX array) and requires the sampled peak minus the footprint after imports to be within
10% of 512 MB.

## Figures, tables and the number check

```
uv run python bench/figures/make_all.py --results results/quiet --out docs/figures
uv run python bench/figures/headline.py --results results/quiet
uv run pytest -q tests --report-json results/provisional/pytest_report.json
uv run python bench/figures/check_readme_numbers.py --results results/quiet
```

Every figure and table has its own script under `bench/figures/` that reads only result JSON (each also runs
alone with `--results` and `--out`); `make_all.py` runs them all, or a subset with `--only F1,T4`. A figure
or table is stamped PROVISIONAL, in its title and as a watermark (figures) or a first line (tables), unless
every point it reads has `"provisional": false`. Figures are written as PDF and PNG with no timestamps in
the files. When a result folder holds both sizes, `full` is read and `smoke` ignored.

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
`conditions.json`: wall time and gate waits per pass, the points that ran with the lid closed, and the two
checks of the lid.

`headline.py` prints C1 (rate ratio against tuned mlx-lm), C2 (footprint ratio) and C3 (kernel and gather
against dense, and the in-model decode step), then whether each kill criterion fires, does not fire, or
cannot be decided from the files present. The rules are applied as written before any measurement: C1 holds
only if the conservative end of the ratio interval is at least 1.2, and an unknown end (the baseline never
failed in the searched range) does not count; if the HTTP and in-process intervals do not overlap, the lower
one is used; the headline level is p99 TTFT 2 s unless no engine meets it at the lowest searched rate. K4
reads `checkpoint.json`.

T1 is built from the JSON that `--report-json` makes pytest write: each test's outcome and the measurement
lines it reported. An oracle passes when every one of its tests that ran passed.

`check_readme_numbers.py` reads every number in the prose of `README.md` and `docs/RESULTS.md` and fails
unless each equals some value in the result JSON at the precision it is written with (`435.2` must lie in
`[435.15, 435.25]`). A unit scales the value first: `%` multiplies a fraction by 100, `ms` and `us` convert
seconds, `MiB` and `GiB` convert bytes, and `MB` or `GB` accept either the decimal or the binary divisor.
Code, link targets, dates, version strings, and numbers glued to letters (model names, shape names like `B8`
or `1x1024`) are not checked. The test fixture in `tests/core/fixtures/check_numbers/` holds a correct
README and a copy with one planted wrong number.

## Demo page

`demo/index.html` is one file with no outside requests. Its race and memory numbers come from
`results/quiet`, its chats from `demo/recording.json`. The recording holds block tables, token counts and
text, and no times.

```
uv run python demo/build.py --check     # every number on the page against its source file
uv run python demo/build.py             # rebuild the page after a change
uv run python demo/record.py            # record the chats again (loads Qwen3-0.6B, a few seconds)
uv run --with playwright python demo/capture.py --check               # runs offline, no console errors
uv run --with playwright python demo/capture.py --gif docs/hero.gif   # needs Chrome, ffmpeg and gifsicle
```
