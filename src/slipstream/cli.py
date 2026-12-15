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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="slipstream")
    sub = p.add_subparsers(dest="command", required=True)
    f = sub.add_parser("fetch", help="download and verify pinned models and data")
    f.add_argument("--set", default="dev", help="artifact set from models.toml, or 'all'")
    f.add_argument("--manifest", default=None, help="path to models.toml")
    f.add_argument("--cache", default=None, help="cache root (default ~/.cache/slipstream)")
    f.set_defaults(func=_cmd_fetch)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
