## T2 Ablations (B6)

| Switch | Reference arm | Arm | Throughput change | Runs, tok/s (reference / arm) | p99 TTFT change | Runs, p99 s (reference / arm) | Outside the reference arm's range | Note |
|---|---|---|---|---|---|---|---|---|
| attn_mode | kernel | gather | -31.0% | 124.3, 112.5 / 82.5, 80.8 | +19.6% | 2.26, 2.73 / 3.01, 2.96 | throughput |  |
| pool_dtype | bfloat16 | float16 | -5.9% | 130.0, 117.2 / 111.0, 121.6 | -0.9% | 2.76, 2.17 / 2.55, 2.32 | neither |  |
| paged | paged | contiguous | +16.2% | 38.9, 38.6 / 45.1, 45.0 | n/a | n/a | throughput | batch 1, one prompt: the contiguous arm is the bare model loop over a preallocated cache (no scheduler), so the difference includes the engine's per-step host work; no open-loop p99 |
| chunked_prefill | on | off | -4.4% | 129.4, 113.2 / 118.2, 113.6 | -15.1% | 2.24, 2.66 / 2.07, 2.08 | neither |  |
| prefix_cache | on | off | -4.2% | 123.0, 115.3 / 117.1, 111.1 | +9.8% | 2.19, 2.19 / 2.40, 2.41 | neither | the BurstGPT prompts share no prefixes, so this row is the cost of the cache without reuse; B4 measures reuse |
| speculation | off | on | -34.2% | 66.0, 52.0 / 39.1, 38.6 | +261.9% | 111.57, 109.30 / 409.81, 389.54 | throughput, p99 TTFT | target qwen3-1.7b, draft qwen3-0.6b |
| block_size | 16 | 8 | -13.3% | 129.3, 110.8 / 113.2, 94.9 | -22.0% | 1.57, 5.49 / 2.18, 3.33 | neither |  |
| block_size | 16 | 32 | -6.3% | 129.3, 110.8 / 115.8, 109.2 | -23.6% | 1.57, 5.49 / 2.87, 2.52 | neither |  |
| block_size | 16 | 64 | -13.7% | 129.3, 110.8 / 101.1, 106.2 | -15.6% | 1.57, 5.49 / 3.52, 2.44 | neither |  |
| weights | bfloat16 | float16 | -0.1% | 118.3, 91.4 / 119.9, 89.4 | -15.9% | 2.23, 4.40 / 2.73, 2.84 | neither | the pool stays bfloat16 in both arms |

- Throughput: closed batch of one long and seven 128-token prompts. p99 TTFT: the in-process BurstGPT open loop at a fixed rate. Arms alternate in ABBA order; a change compares the medians of the runs listed.
- A negative p99 TTFT change is an improvement; a negative throughput change is a loss.
- The reference arm is the tuned configuration, not the engine's default: 1024 prefill tokens per step, at most 4 prefill segments, prefix cache lru.
- Range of the reference arm on qwen3-0.6b with one prompt: 2 runs, 38.6 to 38.9 tok/s.
- Range of the reference arm on qwen3-0.6b: 12 runs, 91.4 to 130.0 tok/s, p99 1.57 to 5.49 s.
- Range of the reference arm on qwen3-1.7b: 2 runs, 52.0 to 66.0 tok/s, p99 109.30 to 111.57 s.
- The range column names the metrics for which every run of the arm falls outside that range. It was added after the runs were seen, as a reading aid; no rule depends on it.
- Flag: b6/speculation: swap grew in 1 of 1 points (up to 1066 MB).
- Flag: b6/weights: swap grew in 1 of 1 points (up to 1322 MB).
