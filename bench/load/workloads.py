"""Workloads built from real traces, for the load client and for `slipstream replay`.

burstgpt: request and response lengths from BurstGPT v2.0 (`BurstGPT_1.csv`). Kept rows have
`Log Type` "Conversation log", `Response tokens` > 0 (a zero response is a failed request) and
`Request tokens` > 0. Prompts are clipped to 2,048 tokens and outputs to 256. The lengths are
GPT token counts used as lengths in the serving model's tokenizer. Each request's prompt is a
window of the wikitext-2 raw test split, tokenized with that tokenizer, cut to the sampled
length and decoded back to text.

Seeded sampling: the kept rows are split once into 4 disjoint pools by a fixed permutation, and
seed `s` draws from pool `s % 4`, so seeds that differ mod 4 (the tuning seed 1 and the
reporting seed 2) never share a row.

mooncake: the Mooncake FAST25 traces (`timestamp` in milliseconds over one hour, input and
output lengths, `hash_ids` of 512-token blocks) converted to `slipstream.replay/v1`. Lengths
are divided by `scale` (16 by default, so a hash block becomes 32 tokens) and rounded up. The
tokens of a hash block are a pure function of its hash id (blake2b), drawn from the
tokenizer's ordinary vocabulary (added and special tokens excluded), so calls that share hash
ids share token prefixes. The traces carry no session ids; every call is its own session.

    python bench/load/workloads.py burstgpt --stats
    python bench/load/workloads.py burstgpt --requests 50 --seed 2 --tokenizer smol135 --out w.jsonl
    python bench/load/workloads.py mooncake --scale 16 --limit 200 --tokenizer smol135 --out m.jsonl
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

PROMPT_CLIP = 2048
OUTPUT_CLIP = 256
N_POOLS = 4
MOONCAKE_BLOCK = 512
BURSTGPT_COLUMNS = ("Timestamp", "Request tokens", "Response tokens", "Log Type")


@dataclass(frozen=True, slots=True)
class BurstRow:
    timestamp: float
    prompt: int
    output: int


@dataclass(frozen=True, slots=True)
class Sampled:
    row: int  # index into the kept rows
    prompt: int  # clipped lengths
    output: int


def read_burstgpt(path: str | Path) -> tuple[list[BurstRow], dict]:
    """Kept rows (unclipped) and the counts of what was dropped and clipped."""
    rows: list[BurstRow] = []
    api = failed = empty = total = 0
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        missing = [c for c in BURSTGPT_COLUMNS if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: missing column(s) {missing}")
        for r in reader:
            total += 1
            if r["Log Type"] != "Conversation log":
                api += 1
                continue
            req, resp = int(r["Request tokens"]), int(r["Response tokens"])
            if resp <= 0:
                failed += 1
            elif req <= 0:
                empty += 1
            else:
                rows.append(BurstRow(float(r["Timestamp"]), req, resp))
    n = len(rows)
    pc = sum(r.prompt > PROMPT_CLIP for r in rows)
    oc = sum(r.output > OUTPUT_CLIP for r in rows)
    stats = {
        "rows_total": total,
        "kept": n,
        "dropped_api_log": api,
        "dropped_failed": failed,
        "dropped_empty_prompt": empty,
        "prompt_clip": PROMPT_CLIP,
        "output_clip": OUTPUT_CLIP,
        "prompt_clipped": pc,
        "output_clipped": oc,
        "prompt_clip_rate": pc / n if n else 0.0,
        "output_clip_rate": oc / n if n else 0.0,
    }
    return rows, stats


def sample_lengths(rows: Sequence[BurstRow], n: int, seed: int) -> list[Sampled]:
    """n clipped (prompt, output) lengths drawn from the seed's pool, without replacement
    while the pool lasts."""
    perm = np.random.default_rng(0).permutation(len(rows))
    pool = perm[seed % N_POOLS :: N_POOLS]
    if not len(pool):
        raise ValueError("no rows to sample from")
    pick = np.random.default_rng(seed).choice(pool, size=n, replace=n > len(pool))
    return [
        Sampled(int(i), min(rows[i].prompt, PROMPT_CLIP), min(rows[i].output, OUTPUT_CLIP))
        for i in pick
    ]


def text_requests(lengths: Sequence[Sampled], ids: Sequence[int], tokenizer, seed: int) -> list:
    """One completion request per sampled length: a window of `ids` (wikitext tokens) of the
    sampled prompt length, decoded to text. `prompt_tokens` is the re-encoded length, which can
    differ from the target by a token or two at the window edges."""
    rng = np.random.default_rng(seed)
    out = []
    for k, s in enumerate(lengths):
        if s.prompt > len(ids):
            raise ValueError(f"prompt of {s.prompt} tokens is longer than the text ({len(ids)})")
        off = int(rng.integers(0, len(ids) - s.prompt + 1))
        text = tokenizer.decode(list(ids[off : off + s.prompt]))
        out.append({
            "i": k,
            "prompt": text,
            "prompt_tokens": len(tokenizer.encode(text, add_special_tokens=False)),
            "target_prompt_tokens": s.prompt,
            "max_tokens": s.output,
            "source_row": s.row,
        })  # fmt: skip
    return out


def block_tokens(hash_id: int, n: int, allowed: Sequence[int]) -> list[int]:
    """The n tokens of a Mooncake hash block: a pure function of the hash id."""
    out = []
    for j in range(n):
        d = hashlib.blake2b(f"{hash_id}:{j}".encode(), digest_size=8).digest()
        out.append(allowed[int.from_bytes(d, "little") % len(allowed)])
    return out


def mooncake_calls(
    records: Iterable[dict],
    scale: int,
    tokenizer_id: str,
    allowed: Sequence[int],
    name: str = "mooncake",
    limit: int | None = None,
) -> tuple[list[dict], dict]:
    """Replay-trace calls from Mooncake records, and conversion statistics."""
    if scale < 1 or MOONCAKE_BLOCK % scale:
        raise ValueError(f"scale must divide the {MOONCAKE_BLOCK}-token block, got {scale}")
    block = MOONCAKE_BLOCK // scale
    cache: dict[int, list[int]] = {}
    calls, short = [], 0
    for i, rec in enumerate(records):
        if limit is not None and i >= limit:
            break
        n_in = max(1, math.ceil(rec["input_length"] / scale))
        hashes = rec["hash_ids"]
        if len(hashes) * block < n_in:
            short += 1
            n_in = len(hashes) * block
        ids: list[int] = []
        for h in hashes[: math.ceil(n_in / block)]:
            if h not in cache:
                cache[h] = block_tokens(h, block, allowed)
            ids.extend(cache[h])
        calls.append({
            "session_id": f"{name}-{i}",
            "call_id": f"{name}-{i}",
            "prompt_token_ids": ids[:n_in],
            "max_new_tokens": max(1, math.ceil(rec["output_length"] / scale)),
            "tokenizer": tokenizer_id,
            "arrival_s": rec["timestamp"] / 1000.0,
        })  # fmt: skip
    stats = {
        "calls": len(calls),
        "prompt_tokens": sum(len(c["prompt_token_ids"]) for c in calls),
        "distinct_hash_ids": len(cache),
        "short_hash_rows": short,
        "scale": scale,
        "block_tokens": block,
    }
    return calls, stats


# file access (cache paths, tokenizers, wikitext); kept out of the pure functions above


def trace_path(artifact: str, filename: str) -> Path:
    from slipstream import fetch

    art = next(a for a in fetch.load_manifest(fetch.default_manifest()) if a.name == artifact)
    p = fetch.artifact_dir(art, fetch.cache_root()) / filename
    if not p.is_file():
        raise SystemExit(f"{p} is missing: run `uv run slipstream fetch --set traces`")
    return p


def load_tokenizer(model: str):
    """(Tokenizer, tokenizer id) of a model in models.toml, or of a model directory."""
    from slipstream import fetch
    from slipstream.tokenizer import Tokenizer

    arts = {a.name: a for a in fetch.load_manifest(fetch.default_manifest())}
    if model in arts:
        art = arts[model]
        return Tokenizer.from_dir(fetch.artifact_dir(art, fetch.cache_root())), art.repo
    return Tokenizer.from_dir(Path(model).expanduser()), str(Path(model).expanduser().resolve())


def ordinary_vocab(tok) -> list[int]:
    special = set(tok.hf.get_added_tokens_decoder())
    return [i for i in range(tok.vocab_size) if i not in special]


def wikitext_ids(tok) -> list[int]:
    import pyarrow.parquet as pq

    from slipstream import fetch

    arts = fetch.load_manifest(fetch.default_manifest())
    art = next(a for a in arts if a.name == "wikitext2-test")
    path = fetch.artifact_dir(art, fetch.cache_root()) / art.files[0].path
    text = "".join(pq.read_table(path).column("text").to_pylist())
    return tok.encode(text, add_special_tokens=False)


def burstgpt_requests(n: int, seed: int, model: str) -> tuple[list[dict], dict]:
    """The B3 request list: n BurstGPT lengths for `seed`, prompts cut from wikitext."""
    rows, stats = read_burstgpt(trace_path("burstgpt", "BurstGPT_1.csv"))
    tok, tok_id = load_tokenizer(model)
    reqs = text_requests(sample_lengths(rows, n, seed), wikitext_ids(tok), tok, seed)
    meta = {"workload": "burstgpt", "seed": seed, "tokenizer": tok_id, "burstgpt": stats}
    return reqs, meta


def _write_jsonl(path: str, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="kind", required=True)
    b = sub.add_parser("burstgpt", help="BurstGPT lengths with wikitext prompts")
    b.add_argument("--stats", action="store_true", help="print kept, dropped and clipped counts")
    b.add_argument("--requests", type=int, default=300)
    b.add_argument("--seed", type=int, default=2, help="1 tuning, 2 reporting")
    b.add_argument("--tokenizer", default="qwen3-0.6b", help="model name or directory")
    b.add_argument("--out", default=None, help="write the requests as JSONL")
    m = sub.add_parser("mooncake", help="Mooncake trace to a slipstream.replay/v1 trace")
    m.add_argument("--trace", choices=["conversation", "toolagent"], default="conversation")
    m.add_argument("--scale", type=int, default=16, help="divide every length by this")
    m.add_argument("--limit", type=int, default=None, help="first N records only")
    m.add_argument("--tokenizer", required=True, help="model name or directory")
    m.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if args.kind == "burstgpt":
        if not args.stats and not args.out:
            p.error("burstgpt: give --stats, --out or both")
        if args.stats:
            _, st = read_burstgpt(trace_path("burstgpt", "BurstGPT_1.csv"))
            print(
                f"burstgpt: {st['rows_total']} rows, kept {st['kept']} conversation rows; dropped "
                f"{st['dropped_api_log']} API log rows, {st['dropped_failed']} failed rows "
                f"(0 response tokens), {st['dropped_empty_prompt']} rows with 0 request tokens"
            )
            print(
                f"burstgpt: prompt clip {st['prompt_clip']}: {st['prompt_clipped']} rows "
                f"({100 * st['prompt_clip_rate']:.2f}%); output clip {st['output_clip']}: "
                f"{st['output_clipped']} rows ({100 * st['output_clip_rate']:.2f}%)"
            )
        if args.out:
            reqs, meta = burstgpt_requests(args.requests, args.seed, args.tokenizer)
            _write_jsonl(args.out, reqs)
            n, tok = len(reqs), meta["tokenizer"]
            print(f"burstgpt: {n} requests, seed {args.seed}, {tok} -> {args.out}")
        return 0

    path = trace_path("mooncake-fast25", f"{args.trace}_trace.jsonl")
    tok, tok_id = load_tokenizer(args.tokenizer)
    with open(path) as f:
        records = (json.loads(line) for line in f if line.strip())
        calls, st = mooncake_calls(
            records, args.scale, tok_id, ordinary_vocab(tok), name=args.trace, limit=args.limit
        )
    _write_jsonl(args.out, calls)
    print(
        f"mooncake {args.trace}: {st['calls']} calls, {st['prompt_tokens']} prompt tokens, "
        f"{st['distinct_hash_ids']} distinct hash blocks of {st['block_tokens']} tokens "
        f"(scale 1/{st['scale']}), {st['short_hash_rows']} rows with too few hash ids, "
        f"tokenizer {tok_id} -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
