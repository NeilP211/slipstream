## T3 Environment

| Item | Value |
|---|---|
| Chip | Apple M2 |
| RAM (GiB) | 16 |
| CPU cores | 8 |
| macOS | 26.5.1 |
| Python | 3.12.2 |
| MLX | 0.32.5 |
| mlx-lm | 0.32.2 |
| Git commit of the runs | 2d13592, 91916d5 |
| Points run from a tree with uncommitted changes | 0 of 94 |
| Power source | AC Power |
| Low power mode | False |
| Thermal readings with a limit (start or end) | 0 of 188 |
| 1-minute load average at point start | 0.96 to 2.19 |
| Points with swap growth | 25 of 94 |
| Points passed through the quiet gate | 94 of 94 |
| Quiet gate load line | 2.2 |
| Gated points that started above the original 1.0 load line | 93 of 94 |

| Name | Kind | Repository | Revision | File | Bytes | sha256 |
|---|---|---|---|---|---|---|
| smol135 | model | HuggingFaceTB/SmolLM2-135M-Instruct | 12fd25f77366fa6b3b4b768ec3050bf629380bac | model.safetensors | 269060552 | 5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c |
| smol360 | model | HuggingFaceTB/SmolLM2-360M-Instruct | a10cc1512eabd3dde888204e902eca88bddb4951 | model.safetensors | 723674912 | e6bffe7435d7ddc10fd3b9a9efd429dafbacb1cb17015fb5562664e7532bf86e |
| qwen3-0.6b | model | Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca | model.safetensors | 1503300328 | f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b |
| wikitext2-test | dataset | Salesforce/wikitext | b08601e04326c79dfdd32d625aee71d232d685c3 | wikitext-2-raw-v1/test-00000-of-00001.parquet | 732610 | 5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91 |
| qwen3-1.7b | model | Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | model-00001-of-00002.safetensors | 3441185608 | 169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5 |
| qwen3-1.7b | model | Qwen/Qwen3-1.7B | 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e | model-00002-of-00002.safetensors | 622329984 | 912becff8d60672aa8628ef08c05898d9adf17c2ad4ae3caf99b065622fdeff9 |
| smol1.7b | model | HuggingFaceTB/SmolLM2-1.7B-Instruct | 31b70e2e869a7173562077fd711b654946d38674 | model.safetensors | 3422777952 | f55217be716b6a997b97b9d8d7eb6fad02e00858f5010ec24f64603c3a98a0e8 |
| burstgpt | trace | HPMLL/BurstGPT | v2.0 | BurstGPT_1.csv | 52283111 | 4bb3783693d0a435686fbfc885615d2349bd067239079fa4b749f2e679e12122 |
| mooncake-fast25 | trace | kvcache-ai/Mooncake | 3cca71daccf2a7afb8fe3f0295358f70e3a69fdb | conversation_trace.jsonl | 3029533 | b8cbb061a85206d729d91cdc2981f43c9e0d99209dce588d3af5f7934408b9df |
| mooncake-fast25 | trace | kvcache-ai/Mooncake | 3cca71daccf2a7afb8fe3f0295358f70e3a69fdb | toolagent_trace.jsonl | 4415857 | 48a2db1a13d3bc05e6330140c64f604ba366df20d3c9e128b5c35a01c1fa5f71 |

- 94 point JSONs under results/quiet/full.
- The llama.cpp GGUF is converted locally; its sha256 is recorded in baseline_sanity.json.
- Flag: b1/mlx_lm-mixed: over the 9.31 GiB process limit in 3 of 3 points (10.59 to 10.78 GiB), swap grew in 3 of 3 points (up to 465 MB).
- Flag: b3/llama-server-default: over the 9.31 GiB process limit in 4 of 4 points (11.65 to 11.65 GiB), swap grew in 4 of 4 points (up to 1935 MB).
- Flag: b3/llama-server-tuned: over the 9.31 GiB process limit in 4 of 4 points (11.71 to 11.75 GiB), swap grew in 3 of 4 points (up to 322 MB).
- Flag: b3/mlx_lm.server-default: over the 9.31 GiB process limit in 4 of 4 points (11.70 to 12.05 GiB), swap grew in 4 of 4 points (up to 2268 MB).
- Flag: b3/mlx_lm.server-tuned: over the 9.31 GiB process limit in 4 of 4 points (11.49 to 12.18 GiB), swap grew in 1 of 4 points (up to 599 MB).
- Flag: b3/slipstream-gather-tuned: swap grew in 1 of 4 points (up to 155 MB).
- Flag: b3i/memory-slipstream: swap grew in 1 of 1 points (up to 448 MB).
- Flag: b6/speculation: swap grew in 1 of 1 points (up to 1066 MB).
- Flag: b6/weights: swap grew in 1 of 1 points (up to 1322 MB).
- Flag: b7m/mlx_lm: over the 9.31 GiB process limit in 3 of 3 points (10.78 to 10.83 GiB), swap grew in 3 of 3 points (up to 788 MB).
- Flag: tune/llama-server: over the 9.31 GiB process limit in 1 of 1 points (11.71 to 11.71 GiB), swap grew in 1 of 1 points (up to 537 MB).
- Flag: tune/mlx_lm.server: over the 9.31 GiB process limit in 1 of 1 points (12.16 to 12.16 GiB), swap grew in 1 of 1 points (up to 910 MB).
- Flag: tune/slipstream: swap grew in 1 of 1 points (up to 70 MB).
