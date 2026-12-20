r"""Where a decode step goes: planning, graph build, eval and the rest of the host work.

    uv run python bench/micro/step_profile.py --model qwen3-0.6b --batch 8 \
        --out results/provisional/step_profile.json

`--batch` requests with prompts of `--prompt` tokens (disjoint wikitext-2 windows, the same
windows as bench/inproc.py) are prefilled together; once every request is decoding, `--warmup`
steps are dropped and the next `--steps` steps are timed from the engine's own per-step
breakdown (`Engine.last_timing`):

  plan_ms    inbox drain and `Scheduler.plan` (host)
  build_ms   `MLXRunner` packing and building the lazy graph (host)
  eval_ms    `mx.eval` of the step plus reading the tokens back (device, and the host waiting)
  commit_ms  `Scheduler.commit` (host)
  host_ms    the whole step minus build and eval: plan, commit and the engine's bookkeeping
  step_ms    the whole `Engine.step` call

Reported per component: median, mean, quartiles. `host_frac` is the median over steps of
host_ms / step_ms (the host overhead of section M20, target at most 0.15 at batch 8);
`build_frac` and `not_eval_frac` (host plus build, the time the device waits for the host in
the synchronous loop) are printed beside it. With `--lookahead` the next step is built while
the current one runs, so build_ms is no longer on the critical path.

Numbers written on a machine doing other work are provisional and say so.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))

import env as benv  # noqa: E402
import inproc  # noqa: E402

KEYS = ("plan_s", "build_s", "eval_s", "commit_s", "host_s", "step_s")


def quartiles(xs: list[float]) -> dict:
    s = sorted(xs)
    n = len(s)

    def q(p: float) -> float:  # linear interpolation between closest ranks
        k = (n - 1) * p
        lo, hi = int(k), min(int(k) + 1, n - 1)
        return s[lo] + (s[hi] - s[lo]) * (k - lo)

    return {"median": q(0.5), "q1": q(0.25), "q3": q(0.75), "mean": sum(s) / n, "n": n}


def summarize_steps(rows: list[dict]) -> dict:
    """Per-component statistics in ms and the per-step shares, from `Engine.last_timing`s."""
    out = {k.replace("_s", "_ms"): quartiles([r[k] * 1e3 for r in rows]) for k in KEYS}
    share = {
        "host_frac": [r["host_s"] / r["step_s"] for r in rows],
        "build_frac": [r["build_s"] / r["step_s"] for r in rows],
        "not_eval_frac": [(r["host_s"] + r["build_s"]) / r["step_s"] for r in rows],
    }
    out.update({k: quartiles(v) for k, v in share.items()})
    return out


def batch_prompts(model: str, batch: int, prompt: int) -> list[list[int]]:
    return inproc.prompt_windows(inproc.wikitext_ids(model), [prompt] * batch)


def decoding_engine(lm, prompts, new_tokens: int, cache_mb: int = inproc.CACHE_MB, **kw):
    """An engine with every prompt prefilled and decoding (each request has its first token).
    Requests ignore EOS and run `new_tokens` tokens."""
    from slipstream.backend_mlx.loader import build_engine
    from slipstream.core.scheduler import Request

    lens = [len(p) for p in prompts]
    nblocks = inproc.pool_blocks(lens, new_tokens, inproc.BLOCK_SIZE)
    eng = build_engine(lm, nblocks, block_size=inproc.BLOCK_SIZE, evict="none",
                       cache_mb=cache_mb, **kw)  # fmt: skip
    for i, p in enumerate(prompts):
        eng.submit(Request(i, p, new_tokens, eos_ids=lm.eos_ids, ignore_eos=True))
    for _ in range(10_000):
        eng.step()
        seqs = [eng.seq(i) for i in range(len(prompts))]
        if all(s is not None and not s.prefilling and s.generated for s in seqs):
            return eng
    raise RuntimeError("the batch never reached decode")


def timed_steps(eng, n: int) -> list[dict]:
    rows = []
    for _ in range(n):
        eng.step()
        rows.append(dict(eng.last_timing))
    return rows


def profile(lm, prompts, steps: int, warmup: int, **kw) -> dict:
    import mlx.core as mx

    eng = decoding_engine(lm, prompts, warmup + steps + 4, **kw)
    mx.reset_peak_memory()
    timed_steps(eng, warmup)
    rows = timed_steps(eng, steps)
    res = {
        "summary": summarize_steps(rows),
        "steps": rows,
        "lookahead_steps": eng.lookahead_steps,
        "mlx_peak_bytes": int(mx.get_peak_memory()),
        "context_at_start": [len(eng.seq(i).tokens) - steps for i in range(len(prompts))],
        "tokens": [list(eng.seq(i).generated) for i in range(len(prompts))],
    }
    del eng
    mx.clear_cache()
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=256, help="prompt tokens per request")
    ap.add_argument("--steps", type=int, default=64, help="timed decode steps")
    ap.add_argument("--warmup", type=int, default=8, help="decode steps dropped first")
    ap.add_argument("--lookahead", action=argparse.BooleanOptionalAction, default=None,
                    help="default: the engine default (core/tuning.py)")  # fmt: skip
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    from slipstream.backend_mlx.loader import load_model
    from slipstream.core import tuning

    lookahead = tuning.LOOKAHEAD if args.lookahead is None else args.lookahead
    start = benv.snapshot()
    lm = load_model(args.model)
    prompts = batch_prompts(args.model, args.batch, args.prompt)
    profile(lm, prompts[:2], 8, 2, lookahead=lookahead)  # compile every kernel first
    t0 = time.perf_counter()
    res = profile(lm, prompts, args.steps, args.warmup, lookahead=lookahead)
    s = res["summary"]
    out = {
        "bench": "step_profile",
        "provisional": True,
        "date": date.today().isoformat(),
        "model": args.model,
        "weight_dtype": str(lm.dtype).replace("mlx.core.", ""),
        "config": {
            "batch": args.batch, "prompt": args.prompt, "steps": args.steps,
            "warmup": args.warmup, "lookahead": lookahead, "evict": "none",
            "span": tuning.KERNEL_SPAN, "tg_scores": tuning.KERNEL_TG_SCORES,
            "tg_wsum": tuning.KERNEL_TG_WSUM, "block_size": inproc.BLOCK_SIZE,
        },  # fmt: skip
        "host_overhead_target_frac": 0.15,
        "host_overhead_frac": s["host_frac"]["median"],
        "within_target": s["host_frac"]["median"] <= 0.15,
        **{k: v for k, v in res.items() if k != "tokens"},
        "wall_s": time.perf_counter() - t0,
        "env": {"static": benv.static_info(), "start": start, "end": benv.snapshot()},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"step profile {args.model} batch {args.batch} prompt {args.prompt}, "
          f"{args.steps} steps, lookahead {lookahead} (PROVISIONAL):")  # fmt: skip
    for k in ("plan_ms", "build_ms", "eval_ms", "commit_ms", "host_ms", "step_ms"):
        print(f"  {k:10s} median {s[k]['median']:7.3f}  mean {s[k]['mean']:7.3f}  "
              f"IQR [{s[k]['q1']:.3f}, {s[k]['q3']:.3f}]")  # fmt: skip
    print(f"  host overhead per step: {s['host_frac']['median']:.3f} of step time "
          f"(target <= 0.15: {out['within_target']}); build {s['build_frac']['median']:.3f}; "
          f"host plus build {s['not_eval_frac']['median']:.3f}")  # fmt: skip
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
