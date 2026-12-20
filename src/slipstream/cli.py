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
            if res.pinned:
                fetch.pin_manifest(manifest, res.pinned)
                print(f"{art.name}: pinned {len(res.pinned)} files on first fetch in {manifest}")
                for f in res.pinned:
                    print(f"  {f.path}: {f.size} bytes, sha256 {f.sha256}")
            _trace_notes(art, root)
    except fetch.FetchError as e:
        print(f"fetch failed: {e}", file=sys.stderr)
        return 1
    dt = time.perf_counter() - t0
    print(
        f"fetch {args.set}: {len(arts)} artifacts verified ({total_files} files, "
        f"{total_bytes / 1e9:.2f} GB, {downloaded} downloaded) in {dt:.1f} s under {root}"
    )
    return 0


def _trace_notes(art: fetch.Artifact, root: Path) -> None:
    """The two Mooncake traces share their first two lines; say whether they differ after."""
    if art.name != "mooncake-fast25":
        return
    a, b = (fetch.artifact_dir(art, root) / f.path for f in art.files)
    c = fetch.compare_beyond_head(a, b)
    print(
        f"{art.name}: {a.name} {c['lines'][0]} lines, {b.name} {c['lines'][1]} lines; "
        f"first 2 lines identical: {'yes' if c['head_equal'] else 'no'}; "
        f"differ beyond the first 2 lines: {'yes' if c['differ_beyond_head'] else 'no'}"
    )


def _cmd_generate(args: argparse.Namespace) -> int:
    if args.max_tokens < 1:
        print("generate: --max-tokens must be at least 1", file=sys.stderr)
        return 2
    if args.temperature < 0:
        print("generate: --temperature must be >= 0", file=sys.stderr)
        return 2
    if args.reference and args.temperature != 0:
        print("generate: --reference is greedy only (--temperature 0)", file=sys.stderr)
        return 2
    if (args.prompt is None) == (args.prompt_file is None):
        print("generate: give exactly one of --prompt and --prompt-file", file=sys.stderr)
        return 2
    if args.reference and args.draft:
        print("generate: --reference runs without a draft model", file=sys.stderr)
        return 2
    if args.spec_k < 1:
        print("generate: --spec-k must be at least 1", file=sys.stderr)
        return 2
    text = args.prompt
    if text is None:
        try:
            text = Path(args.prompt_file).read_text().rstrip("\n")
        except OSError as e:
            print(f"generate: {e}", file=sys.stderr)
            return 2
    from slipstream.backend_mlx.loader import build_engine, load_model
    from slipstream.backend_mlx.model import greedy_generate
    from slipstream.core.plan import blocks_for
    from slipstream.core.scheduler import Request

    lm = load_model(args.model, args.dtype)
    prompt = lm.tokenizer.encode(text)
    stats = None
    if args.reference:
        ids = greedy_generate(lm.model, prompt, args.max_tokens, lm.tokenizer.eos_ids)
    else:
        k = args.spec_k if args.draft else 0
        need = blocks_for(len(prompt) + args.max_tokens + k, args.block_size)
        try:
            engine = build_engine(
                lm, need + 2 + need // 25, block_size=args.block_size,
                draft=load_model(args.draft, args.dtype) if args.draft else None, spec_k=k or 4,
            )  # fmt: skip
        except ValueError as e:
            print(f"generate: {e}", file=sys.stderr)
            return 2
        req = Request(
            0, prompt, args.max_tokens, temperature=args.temperature, top_p=args.top_p,
            top_k=args.top_k, seed=args.seed, eos_ids=lm.eos_ids,
        )  # fmt: skip
        (seq,) = engine.generate([req])
        if seq is None:
            print(f"generate: {engine.errors[0]}", file=sys.stderr)
            return 1
        ids = list(seq.generated)
        stats = _generate_stats(engine, len(ids))
        if seq.finish_reason == "stop":
            ids = ids[:-1]  # the EOS token is not printed
    if args.print_ids:
        print("ids: " + " ".join(map(str, ids)))
    print(text + lm.tokenizer.decode(ids))
    if args.stats and stats:
        print(stats)
    return 0


def _generate_stats(engine, n_tokens: int) -> str:
    """One line for `generate --stats`. The first output token comes from the prefill step, so
    speculative iterations produced `n_tokens - 1` tokens."""
    spec = engine.spec
    if spec is None:
        return f"stats: {n_tokens} tokens in {engine.steps} steps, no draft model"
    rate = spec.accepted / spec.proposed if spec.proposed else float("nan")
    per_iter = (n_tokens - 1) / spec.rows if spec.rows else float("nan")
    return (
        f"stats: {n_tokens} tokens, {spec.rows} speculative iterations of K={engine.scheduler.k}, "
        f"acceptance rate {rate:.3f} ({spec.accepted}/{spec.proposed} drafts), "
        f"{per_iter:.2f} tokens per iteration, {spec.catch_up} draft catch-ups"
    )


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


def _cmd_serve(args: argparse.Namespace) -> int:
    from slipstream import server

    def build():
        from slipstream.backend_mlx.loader import build_engine, load_model

        lm = load_model(args.model, args.dtype)
        engine = build_engine(
            lm, args.kv_blocks, block_size=args.block_size, max_seqs=args.max_seqs,
            max_seq_len=args.max_seq_len, prefill_tokens=args.prefill_tokens,
            max_prefill_segments=args.max_prefill_segments,
            evict=args.evict, cache_blocks=args.cache_blocks, attn_mode=args.attn_mode,
            cache_mb=args.mlx_cache_mb, lookahead=args.lookahead, span=args.span,
            tg_scores=args.tg_scores, tg_wsum=args.tg_wsum,
        )  # fmt: skip
        return engine, lm.tokenizer

    worker = server.EngineWorker(build)
    try:
        worker.start()
    except RuntimeError as e:
        print(f"serve: {e}", file=sys.stderr)
        return 1
    name = args.served_model_name or args.model
    cfg = server.ServerConfig(name, default_max_tokens=args.default_max_tokens)
    st = worker.stats
    print(
        f"serve: {name} on http://{args.host}:{args.port} "
        f"(pool {st['num_blocks']} blocks x {st['block_size']} tokens, max {args.max_seqs} seqs)",
        flush=True,
    )
    try:
        server.serve(server.create_app(worker, cfg), args.host, args.port, args.log_level)
    finally:
        worker.stop()
    return 0


def _tuning_args(s: argparse.ArgumentParser) -> None:
    from slipstream.core.tuning import KERNEL_SPAN, KERNEL_TG_SCORES, KERNEL_TG_WSUM, LOOKAHEAD

    s.add_argument(
        "--lookahead", action=argparse.BooleanOptionalAction, default=LOOKAHEAD,
        help="pipeline pure decode steps (default: %(default)s)",
    )  # fmt: skip
    s.add_argument("--span", type=int, default=KERNEL_SPAN, help="kernel blocks per thread")
    s.add_argument("--tg-scores", type=int, default=KERNEL_TG_SCORES,
                   help="threads per threadgroup, scores kernel")  # fmt: skip
    s.add_argument("--tg-wsum", type=int, default=KERNEL_TG_WSUM,
                   help="threads per threadgroup, weighted-sum kernel")  # fmt: skip


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="slipstream")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download and verify pinned models and data")
    f.add_argument("--set", default="dev", help="artifact set from models.toml, or 'all'")
    f.add_argument("--manifest", default=None, help="path to models.toml")
    f.add_argument("--cache", default=None, help="cache root (default ~/.cache/slipstream)")
    f.set_defaults(func=_cmd_fetch)
    g = sub.add_parser("generate", help="generate from one prompt through the engine")
    g.add_argument("--model", required=True, help="model name from models.toml, or a directory")
    g.add_argument("--prompt", default=None)
    g.add_argument("--prompt-file", default=None, help="read the prompt from a text file")
    g.add_argument("--draft", default=None, help="draft model for speculative decoding")
    g.add_argument("--spec-k", type=int, default=4, help="draft tokens per iteration")
    g.add_argument(
        "--stats", action="store_true",
        help="print acceptance rate and tokens per iteration (with --draft)",
    )  # fmt: skip
    g.add_argument("--max-tokens", type=int, default=32)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--top-p", type=float, default=1.0)
    g.add_argument("--top-k", type=int, default=0, help="0 means no top-k filter")
    g.add_argument("--seed", type=int, default=None)
    g.add_argument("--block-size", type=int, default=16, help="tokens per KV block")
    g.add_argument("--dtype", default="auto",
                   help="auto (checkpoint dtype), float32, bfloat16, float16")
    g.add_argument("--print-ids", action="store_true", help="also print the generated token ids")
    g.add_argument(
        "--reference", action="store_true",
        help="batch-1 contiguous reference path instead of the engine (greedy only)",
    )  # fmt: skip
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
    s = sub.add_parser("serve", help="OpenAI-compatible HTTP server")
    s.add_argument("--model", required=True, help="model name from models.toml, or a directory")
    s.add_argument("--served-model-name", default=None, help="name clients use (default --model)")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8080)
    s.add_argument("--dtype", default="auto",
                   help="auto (checkpoint dtype), float32, bfloat16, float16")
    s.add_argument("--kv-blocks", type=int, default=512, help="blocks in the KV pool")
    s.add_argument("--block-size", type=int, default=16, help="tokens per KV block")
    s.add_argument("--max-seqs", type=int, default=32, help="sequences running at once")
    s.add_argument("--max-seq-len", type=int, default=None, help="default: pool capacity")
    s.add_argument("--prefill-tokens", type=int, default=256, help="prefill tokens per step")
    s.add_argument(
        "--max-prefill-segments", type=int, default=4,
        help="prompts that may prefill in one step (default: %(default)s)",
    )  # fmt: skip
    s.add_argument("--evict", choices=["lru", "fifo", "none"], default="lru")
    s.add_argument("--cache-blocks", type=int, default=None, help="cap on cached blocks")
    s.add_argument("--attn-mode", choices=["kernel", "gather"], default="kernel")
    _tuning_args(s)
    s.add_argument("--mlx-cache-mb", type=int, default=512, help="MLX buffer cache limit")
    s.add_argument(
        "--default-max-tokens", type=int, default=256,
        help="chat max_tokens when the request gives none (completions default to 16)",
    )  # fmt: skip
    s.add_argument("--log-level", default="warning", help="uvicorn log level")
    s.set_defaults(func=_cmd_serve)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
