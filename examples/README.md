# Examples

`trace_small.jsonl` is a format example for `slipstream replay` (schema `slipstream.replay/v1`).
It is hand-built, not recorded: the token ids are made up and belong to no real tokenizer
(the `tokenizer` field says `example/made-up-ids`). It holds 12 calls in 3 sessions of 4 turns.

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
