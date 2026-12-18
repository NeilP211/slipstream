# Examples

`trace_small.jsonl` is a format example for `slipstream replay` (schema `slipstream.replay/v1`).
It is hand-built, not recorded: the token ids are made up (100 to 5235) and do not encode real
text. The `tokenizer` field names SmolLM2's tokenizer only so that `--runner mlx` accepts the
file with the SmolLM2 models (every id is inside their vocabulary of 49,152). It holds 12 calls
in 3 sessions of 4 turns.

- Every session starts with the same 32-token system prompt (ids 100 to 131), so first calls of
  later sessions hit the cache across sessions.
- Each turn's prompt is the previous prompt, the previous call's output, and a new user turn.
- Sessions `sess-a` and `sess-b` carry `output_token_ids` (teacher forcing), so the next turn can
  reuse blocks that cover the previous output. `sess-c` has none and runs free, so only its
  prompt blocks are reused.
- `arrival_s` spaces the turns 10 s apart; the sessions start 2 s apart.

```
uv run slipstream replay --trace examples/trace_small.jsonl --runner fake --kv-blocks 64 \
    --block-size 16 --evict lru --out .scratch/r.jsonl --summary .scratch/s.json
uv run python -m slipstream.core.trace validate .scratch/r.jsonl
```

With `--runner fake` the model is a toy LM and every time in the report comes from a cost model
(`simulated: true`): token counts are exact, times are not measurements.

The same trace runs on a real model with `--runner mlx --model smol135` (`simulated: false`,
wall-clock times). With `--timing closed --concurrency 1` the token columns (`cached_tokens`,
`computed_tokens`, `output_tokens`) equal the fake runner's on this file:

```
uv run slipstream replay --trace examples/trace_small.jsonl --runner mlx --model smol135 \
    --kv-blocks 256 --timing closed --concurrency 1 --out .scratch/rm.jsonl
uv run python -m slipstream.core.trace validate .scratch/rm.jsonl --real
```

Omit `output_token_ids` for free generation. An empty array produces an error row because
the runner requires at least one output token. Rejected calls contribute no cache entries
and are excluded from summary totals. Replay writes the reports and exits 0 if any call ran.
If all calls were rejected, it exits 1 and prints `hit ratio n/a`. The JSON ratio is then null.
