## T4 Decomposition on the B3 workload

| Configuration | Search bracket, req/s: p99 TTFT 1 s | 2 s | 4 s | p99 TTFT (s) at 0.250 req/s | Footprint delta (MiB, B3i) |
|---|---|---|---|---|---|
| mlx-lm default | invalid | invalid | invalid | invalid | not measured |
| mlx-lm not tuned (first of the tuning grid) | invalid | invalid | invalid | invalid | 3689.2 |
| slipstream, gather attention (tuned with the kernel) | [none, 0.250) | [0.273, 0.297) not confirmed | [0.273, 0.297) | 1.56 | not measured |
| slipstream, block-table kernel (tuned) | [none, 0.250) | [0.386, 0.420) not confirmed | [0.500, 0.545) | 1.29 | 2113.2 |

- Brackets are [r_pass, r_fail) from the rate search, not sustained rates; 'none' means the search found no failing (or no passing) rate in its range. Only the two rates of the 2 s bracket were run again, and a bracket is a sustained rate only where the table says confirmed.
- mlx-lm default, 1 s: invalid: only 2% of requests came back full length in the worst run at 0.250 req/s (needs 99%).
- mlx-lm default, 2 s: invalid: only 2% of requests came back full length in the worst run at 0.250 req/s (needs 99%).
- mlx-lm default, 4 s: invalid: only 2% of requests came back full length in the worst run at 0.250 req/s (needs 99%).
- mlx-lm not tuned (first of the tuning grid), 1 s: invalid: only 2% of requests came back full length in the worst run at 0.250 req/s (needs 99%).
- mlx-lm not tuned (first of the tuning grid), 2 s: invalid: only 2% of requests came back full length in the worst run at 0.250 req/s (needs 99%).
- mlx-lm not tuned (first of the tuning grid), 4 s: invalid: only 2% of requests came back full length in the worst run at 0.250 req/s (needs 99%).
- slipstream, gather attention (tuned with the kernel), 2 s: unconfirmed: 0.273 req/s failed its confirmation runs (pooled p99 TTFT 2.15 s).
- slipstream, block-table kernel (tuned), 2 s: unconfirmed: 0.386 req/s failed its confirmation runs (pooled p99 TTFT 2.40 s).
- Footprint delta is measured on the in-process B3i schedule, one run per engine, with the configuration of its row.
- Flag: b3/mlx_lm.server-default: over the 9.31 GiB process limit in 4 of 4 points (11.70 to 12.05 GiB), swap grew in 4 of 4 points (up to 2268 MB).
- Flag: b3/mlx_lm.server-tuned: over the 9.31 GiB process limit in 4 of 4 points (11.49 to 12.18 GiB), swap grew in 1 of 4 points (up to 599 MB).
- Flag: b3/slipstream-gather-tuned: swap grew in 1 of 4 points (up to 155 MB).
- Flag: b3i/memory-slipstream: swap grew in 1 of 1 points (up to 448 MB).
