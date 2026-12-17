"""Command line entry point: `slipstream <command>`."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from slipstream import fetch


def _cmd_fetch(args: argparse.Namespace) -> int:
    manifest = Path(args.manifest) if args.manifest else fetch.default_manifest()
    root = Path(args.cache).expanduser() if args.cache else fetch.cache_root()
    t0 = time.perf_counter()
    try:
        arts = fetch.select(fetch.load_manifest(manifest), args.set)
        total_files = total_bytes = downloaded = 0
        for art in arts:
            res = fetch.fetch_artifact(art, root, log=lambda s: print(s, flush=True))
            n = len(art.files)
            total_files += n
            total_bytes += res.bytes
            downloaded += res.downloaded
            print(
                f"{art.name}: {n} files verified ({res.bytes / 1e9:.3f} GB, "
                f"{res.downloaded} downloaded) @ {art.revision[:12]}"
            )
    except fetch.FetchError as e:
        print(f"fetch failed: {e}", file=sys.stderr)
        return 1
    dt = time.perf_counter() - t0
    print(
        f"fetch {args.set}: {len(arts)} artifacts verified ({total_files} files, "
        f"{total_bytes / 1e9:.2f} GB, {downloaded} downloaded) in {dt:.1f} s under {root}"
    )
    return 0


def _cmd_generate(args: argparse.Namespace) -> int:
    if args.temperature != 0:
        print("generate: only --temperature 0 (greedy) is implemented", file=sys.stderr)
        return 2
    if args.max_tokens < 1:
        print("generate: --max-tokens must be at least 1", file=sys.stderr)
        return 2
    from slipstream.backend_mlx import weights
    from slipstream.backend_mlx.model import Model, greedy_generate
    from slipstream.tokenizer import Tokenizer

    path = weights.model_dir(args.model)
    cfg = weights.load_config(path)
    dtype = weights.resolve_dtype(args.dtype, cfg)
    tok = Tokenizer.from_dir(path)
    model = Model(cfg, weights.load_weights(path, cfg, dtype))
    prompt = tok.encode(args.prompt)
    ids = greedy_generate(model, prompt, args.max_tokens, tok.eos_ids)
    if args.print_ids:
        print("ids: " + " ".join(map(str, ids)))
    print(args.prompt + tok.decode(ids))
    return 0


def _cmd_replay(args: argparse.Namespace) -> int:
    from slipstream import replay
    from slipstream.core.trace import TraceError

    cfg = replay.ReplayConfig(
        runner=args.runner, model=args.model, kv_blocks=args.kv_blocks,
        block_size=args.block_size, cache_blocks=args.cache_blocks, evict=args.evict,
        timing=args.timing, concurrency=args.concurrency, speed=args.speed,
        ignore_eos=args.ignore_eos, max_seqs=args.max_seqs, prefill_tokens=args.prefill_tokens,
        salt=args.salt,
    )
    try:
        res = replay.run_replay(args.trace, cfg)
    except (TraceError, ValueError, NotImplementedError, OSError) as e:
        print(f"replay failed: {e}", file=sys.stderr)
        return 1
    replay.write_outputs(res, args.out, args.summary)
    s = res.summary
    t = s["totals"]
    ratio = "n/a" if s["hit_ratio"] is None else f"{s['hit_ratio']:.4f}"
    print(
        f"replay {s['calls']} calls ({s['errors']} errors, timing {s['timing_resolved']}, "
        f"runner {args.runner}{', simulated' if s['simulated'] else ''}): "
        f"prompt {t['prompt_tokens']}, cached {t['cached_tokens']}, "
        f"computed {t['computed_tokens']}, output {t['output_tokens']}, "
        f"hit ratio {ratio}, evictions {s['evictions']}, "
        f"preemptions {t['preemptions']}, peak live blocks {s['peak_live_blocks']} -> {args.out}"
    )
    return 1 if s["errors"] == s["calls"] else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="slipstream")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download and verify pinned models and data")
    f.add_argument("--set", default="dev", help="artifact set from models.toml, or 'all'")
    f.add_argument("--manifest", default=None, help="path to models.toml")
    f.add_argument("--cache", default=None, help="cache root (default ~/.cache/slipstream)")
    f.set_defaults(func=_cmd_fetch)
    g = sub.add_parser("generate", help="generate from one prompt (batch 1, reference path)")
    g.add_argument("--model", required=True, help="model name from models.toml, or a directory")
    g.add_argument("--prompt", required=True)
    g.add_argument("--max-tokens", type=int, default=32)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--dtype", default="auto", help="auto (checkpoint dtype), float32, bfloat16")
    g.add_argument("--print-ids", action="store_true", help="also print the generated token ids")
    g.set_defaults(func=_cmd_generate)
    r = sub.add_parser("replay", help="replay a JSONL trace of LLM calls (slipstream.replay/v1)")
    r.add_argument("--trace", required=True, help="input JSONL, one call per line")
    r.add_argument("--out", required=True, help="report JSONL, one row per call")
    r.add_argument("--summary", default=None, help="summary JSON")
    r.add_argument("--runner", choices=["fake", "mlx"], default="fake")
    r.add_argument("--model", default=None, help="model name (mlx runner)")
    r.add_argument("--kv-blocks", type=int, default=1024, help="blocks in the pool")
    r.add_argument("--block-size", type=int, default=16, help="tokens per block")
    r.add_argument("--cache-blocks", type=int, default=None, help="cap on cached blocks")
    r.add_argument("--evict", choices=["lru", "fifo", "none"], default="lru")
    r.add_argument("--timing", choices=["auto", "arrival", "closed"], default="auto")
    r.add_argument("--concurrency", type=int, default=1, help="calls in flight (closed timing)")
    r.add_argument("--speed", type=float, default=1.0, help="arrival time divisor")
    r.add_argument("--ignore-eos", action="store_true")
    r.add_argument("--max-seqs", type=int, default=32)
    r.add_argument("--prefill-tokens", type=int, default=256, help="prefill tokens per step")
    r.add_argument("--salt", default="", help="cache namespace")
    r.set_defaults(func=_cmd_replay)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
