# Example results

On an Apple M2 with 16 GB, slipstream sustains between 3.364 and 3.668 req/s at a p99 TTFT
of 2 s, against 2.0 to 2.181 req/s for tuned mlx-lm: a ratio interval of [1.54, 1.83].
Its footprint delta is 435.2 MiB against 1,052.0 MiB for mlx-lm (2.42x).

| Batch | Output tokens per second | Decode step |
|---|---|---|
| 8 | 212.5 | 37.65 ms |

Gather attention changes throughput by -9.4% and p99 TTFT by -18.3%.

Numbers in code are not prose: `uv run bench 99.99`, and neither are dates (2026-12-20),
versions (mlx 0.32.5), model names (Qwen3-0.6B), shapes (1x1024 + 7x128) or links
([the run log](https://example.com/777)).

```
12345.6 inside a fenced block is ignored
```
