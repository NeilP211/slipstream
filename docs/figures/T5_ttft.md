## T5 Time to first token in process (B2)

| Engine state | Engine | Configuration | 64 tokens | 256 tokens | 1024 tokens | 2048 tokens |
|---|---|---|---|---|---|---|
| idle | slipstream | prefill_tokens_64 | 0.043 (0.042 to 0.043) | 0.130 (0.125 to 0.130) | 0.495 (0.493 to 0.567) | 1.101 (1.099 to 1.185) |
| idle | slipstream | prefill_tokens_256 | 0.044 (0.042 to 0.045) | 0.128 (0.127 to 0.131) | 0.496 (0.489 to 0.507) | 1.111 (1.075 to 1.113) |
| idle | slipstream | prefill_tokens_1024 | 0.042 (0.042 to 0.042) | 0.127 (0.127 to 0.130) | 0.489 (0.488 to 0.533) | 1.077 (1.074 to 1.127) |
| idle | mlx_lm | default | 0.083 (0.083 to 0.084) | 0.175 (0.161 to 0.176) | 0.578 (0.571 to 0.580) | 1.369 (1.314 to 1.370) |
| 8 decoding | slipstream | prefill_tokens_64 | 0.076 (0.071 to 0.079) | 0.307 (0.305 to 0.324) | 1.318 (1.258 to 1.342) | 2.993 (2.975 to 3.005) |
| 8 decoding | slipstream | prefill_tokens_256 | 0.075 (0.074 to 0.080) | 0.163 (0.160 to 0.166) | 0.693 (0.691 to 0.711) | 1.573 (1.554 to 1.585) |
| 8 decoding | slipstream | prefill_tokens_1024 | 0.078 (0.077 to 0.078) | 0.162 (0.159 to 0.171) | 0.533 (0.521 to 0.559) | 1.181 (1.178 to 1.207) |
| 8 decoding | mlx_lm | default | 0.186 (0.177 to 0.192) | 0.307 (0.302 to 0.340) | 0.747 (0.744 to 0.759) | 1.640 (1.565 to 1.662) |

| Prompts submitted together | Engine | All first tokens out | First of them |
|---|---|---|---|
| 1x1024+7x128 | slipstream | 1.036 (1.035 to 1.051) | 0.486 (0.485 to 0.493) |
| 1x1024+7x128 | mlx_lm | 4.281 (4.156 to 5.073) | 4.281 (4.156 to 5.073) |
| 1x2048+7x128 | slipstream | 1.646 (1.640 to 1.684) | 1.083 (1.081 to 1.121) |
| 1x2048+7x128 | mlx_lm | 10.598 (10.258 to 13.752) | 10.598 (10.258 to 13.752) |

- Seconds; median over the repetitions (lowest to highest).
- Both engines run in process. mlx-lm uses its default BatchGenerator settings here, which prefill up to 8 prompts together, padded to the longest; no tuned mlx-lm was measured on these shapes.
