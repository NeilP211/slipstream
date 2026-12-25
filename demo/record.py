"""Record one engine run for the demo page: which chat owns each KV block after every step.

    uv run python demo/record.py [--out demo/recording.json]

Runs the chats below on the real engine (Qwen3-0.6B, greedy) with a small block pool, so that
sharing, reuse and eviction all happen, and writes what the scheduler and the allocator did.
The recording holds counts, block tables and text. It holds no times: this script may run on a
busy machine, and the page plays the steps back at a fixed pace.

Per step, `blocks` lists only the blocks that changed: 0 is free, 1 is kept for reuse (no
users, still published), and a list holds the requests that use the block.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from slipstream.core.scheduler import Request, Scheduler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "recording.json"
SCHEMA = "slipstream.demo.recording/v1"
FREE, KEPT = 0, 1

MODEL = "qwen3-0.6b"
POOL_BLOCKS = 80
MAX_NEW = 200
SYSTEM = (
    "You are a friendly writing assistant. People ask you for short pieces of writing. Write in "
    "plain, warm English. Keep every answer to one short paragraph of about four sentences. Do "
    "not use headings, lists, emojis or bold text. Write only the piece itself, with no "
    "introduction and no closing remark, and stop when it is done."
)


@dataclass(frozen=True)
class Arrival:
    """Request `req_id` arrives `delay` steps after request `after` finished, or after the
    start of the run. `make` builds it at that moment, so it can quote an earlier answer."""

    req_id: int
    delay: int
    make: Callable[[], Request]
    after: int | None = None


class Tap:
    """Runner wrapper that remembers the last plan."""

    def __init__(self, runner):
        self.runner = runner
        self.plan = None

    def execute(self, plan):
        self.plan = plan
        return self.runner.execute(plan)


def block_states(sched: Scheduler) -> list:
    states: list = [KEPT if sched.index.is_cached(b.id) else FREE for b in sched.alloc.blocks]
    for seq in sched.running:
        for b in seq.state.table:
            if isinstance(states[b], int):
                states[b] = []
            states[b].append(seq.seq_id)
    return states


def record(engine, arrivals: list[Arrival], text: Callable[[int, int], str]) -> dict:
    """Run every arrival to the end. `text(req_id, token)` turns a token into display text."""
    sched = engine.scheduler
    tap = engine.runner = Tap(engine.runner)
    bs = sched.bs
    prev: list = [FREE] * sched.cfg.num_blocks
    pending = list(arrivals)
    finished_at: dict[int, int] = {}
    admitted: set[int] = set()
    steps: list[dict] = []
    while pending or engine.has_work():
        n = len(steps)
        arrived = []
        for a in list(pending):
            start = 0 if a.after is None else finished_at.get(a.after)
            if start is not None and n >= start + a.delay:
                engine.submit(a.make())
                arrived.append(a.req_id)
                pending.remove(a)
        tap.plan = None
        evicted = sched.index.evictions
        events = engine.step()
        if engine.errors:
            raise RuntimeError(f"rejected: {engine.errors}")
        now = block_states(sched)
        segs = tap.plan.segments if tap.plan else ()
        step = {
            "blocks": {str(b): s for b, s in enumerate(now) if s != prev[b]},
            "written": sorted({s.table[t // bs] for s in segs for t in range(s.pos, s.end)}),
            "tokens": [[e.req_id, text(e.req_id, e.token)] for e in events if e.token is not None],
            "arrived": arrived,
            "admitted": [[s.seq_id, s.cached_tokens] for s in sched.seqs.values()
                         if s.admitted_once and s.seq_id not in admitted],
            "finished": [e.req_id for e in events if e.finish_reason],
            "evicted": sched.index.evictions - evicted,
        }  # fmt: skip
        admitted |= {r for r, _ in step["admitted"]}
        finished_at |= {r: n + 1 for r in step["finished"]}
        prev = now
        steps.append({k: v for k, v in step.items() if v})
    return {
        "schema": SCHEMA,
        "pool_blocks": sched.cfg.num_blocks,
        "block_size": bs,
        "requests": [{"req_id": s.seq_id, "prompt_tokens": len(s.req.prompt),
                      "cached_tokens": s.cached_tokens, "output_tokens": len(s.generated),
                      "finish_reason": s.finish_reason, "preemptions": s.preemptions}
                     for _, s in sorted(sched.seqs.items())],
        "steps": steps,
    }  # fmt: skip


def design_excerpt() -> str:
    """The first sections of docs/DESIGN.md after the overview: the one long prompt."""
    text = (ROOT / "docs" / "DESIGN.md").read_text()
    return text[text.index("## Blocks and the prefix index"):text.index("## Scheduler")].strip()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    from slipstream.backend_mlx.loader import build_engine, load_model
    from slipstream.tokenizer import IncrementalDetokenizer

    lm = load_model(MODEL)
    # title, delay in steps, request it waits for, user message
    script = [
        ("Fox story", 0, None, "Write a very short story about a fox who finds a lost umbrella."),
        ("Harbour", 10, None, "Describe a rainy morning in a small harbour town."),
        ("Long page", 24, None, "Explain the page below to a new colleague in three sentences.\n\n"
         + design_excerpt()),
        ("Bike note", 40, None, "Write a note to my neighbour Ana. She lent me her bike for a "
         "week and I loved it."),
        ("Fox story", 8, 0, "Give the fox a name."),
        ("Tailwind", 64, None, "Describe what it feels like to ride a bike with the wind behind "
         "you."),
        ("Bike note", 8, 3, "Make it shorter."),
    ]  # fmt: skip
    detok = {i: IncrementalDetokenizer(lm.tokenizer) for i in range(len(script))}

    def messages(i: int) -> list[dict]:
        title, _, after, user = script[i]
        if after is not None and script[after][0] == title:  # the next turn of the same chat
            answer = {"role": "assistant", "content": detok[after].text.strip()}
            head = [*messages(after), answer]
        else:
            head = [{"role": "system", "content": SYSTEM}]
        return [*head, {"role": "user", "content": user}]

    def make(i: int) -> Request:
        ids = lm.tokenizer.apply_chat_template(messages(i), enable_thinking=False)
        return Request(i, ids, MAX_NEW, eos_ids=lm.eos_ids)

    engine = build_engine(lm, POOL_BLOCKS, lookahead=False)
    rec = record(engine, [Arrival(i, d, lambda i=i: make(i), after)
                          for i, (_, d, after, _) in enumerate(script)],
                 lambda r, tok: detok[r].push(tok))  # fmt: skip
    for r, (title, _, _, user) in zip(rec["requests"], script, strict=True):
        r |= {"chat": title, "user": user}
    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, check=True,
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    rec |= {"model": MODEL, "git_sha": sha, "system": SYSTEM}
    a.out.write_text(json.dumps(rec, separators=(",", ":")) + "\n")
    for r in rec["requests"]:
        print(f"{r['chat']}: prompt {r['prompt_tokens']} ({r['cached_tokens']} cached), "
              f"output {r['output_tokens']}, {r['finish_reason']}")  # fmt: skip
        print("   " + detok[r["req_id"]].text.replace("\n", " / "))
    print(f"{len(rec['steps'])} steps, {a.out.stat().st_size} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
