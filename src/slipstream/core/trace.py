"""Replay trace format `slipstream.replay/v1`: input parser, report schema and validator.

Input: UTF-8 JSONL, one LLM call per line. Blank lines are ignored and so are unknown keys.

    session_id        string, required    groups the calls of one agent run or conversation
    prompt_token_ids  int array, >= 1     full prompt as token ids of `tokenizer`
    max_new_tokens    int >= 1            output budget
    tokenizer         string, required    tokenizer id; every line must agree
    arrival_s         number >= 0         seconds from trace start; on all lines or on none
    call_id           string              echoed in the report; default `L<line>`, zero based
    output_token_ids  int array           teacher forcing: exactly min(max_new_tokens, len)
                                          tokens are decoded and these are fed. An empty array
                                          produces an error row. Omit for free generation.

Report: one JSON object per call, in input order, with the keys of `REPORT_KEYS`. Timing fields
are seconds; a call that never ran (`finish_reason` "error") has null timings.

`python -m slipstream.core.trace validate REPORT.jsonl [--block-size N] [--real]` checks a
report. By default every line must say `simulated: true`; `--real` requires `false` instead.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

SCHEMA = "slipstream.replay/v1"
FINISH_REASONS = ("stop", "length", "forced", "error")
REPORT_KEYS = (
    "call_id",
    "session_id",
    "prompt_tokens",
    "cached_tokens",
    "computed_tokens",
    "output_tokens",
    "arrival_s",
    "queue_s",
    "ttft_s",
    "total_s",
    "finish_reason",
    "preemptions",
    "recomputed_tokens",
    "error",
    "simulated",
)
_INT_KEYS = (
    "prompt_tokens", "cached_tokens", "computed_tokens", "output_tokens",
    "preemptions", "recomputed_tokens",
)
_TIME_KEYS = ("queue_s", "ttft_s", "total_s")


class TraceError(ValueError):
    """The trace file breaks the input format."""


@dataclass(frozen=True, slots=True)
class TraceCall:
    line: int  # zero-based physical line number
    call_id: str
    session_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    tokenizer: str
    arrival_s: float | None = None
    output_token_ids: tuple[int, ...] | None = None


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return (isinstance(v, (int, float)) and not isinstance(v, bool)) and math.isfinite(v)


def _token_ids(v, key: str, where: str, allow_empty: bool) -> tuple[int, ...]:
    if not isinstance(v, list):
        raise TraceError(f"{where}: {key} must be an array of int")
    if not v and not allow_empty:
        raise TraceError(f"{where}: {key} must hold at least one token")
    for t in v:
        if not _is_int(t) or not 0 <= t < 2**32:
            raise TraceError(f"{where}: {key} holds {t!r}, not a token id in [0, 2^32)")
    return tuple(v)


def parse_call(obj, lineno: int) -> TraceCall:
    where = f"line {lineno}"
    if not isinstance(obj, dict):
        raise TraceError(f"{where}: expected a JSON object")
    for key in ("session_id", "prompt_token_ids", "max_new_tokens", "tokenizer"):
        if key not in obj:
            raise TraceError(f"{where}: missing required key {key}")
    sid, tok = obj["session_id"], obj["tokenizer"]
    if not isinstance(sid, str):
        raise TraceError(f"{where}: session_id must be a string")
    if not isinstance(tok, str):
        raise TraceError(f"{where}: tokenizer must be a string")
    prompt = _token_ids(obj["prompt_token_ids"], "prompt_token_ids", where, allow_empty=False)
    mnt = obj["max_new_tokens"]
    if not _is_int(mnt) or mnt < 1:
        raise TraceError(f"{where}: max_new_tokens must be an int >= 1")
    arrival = obj.get("arrival_s")
    if arrival is not None and (not _is_num(arrival) or arrival < 0):
        raise TraceError(f"{where}: arrival_s must be a number >= 0")
    call_id = obj.get("call_id", f"L{lineno}")
    if not isinstance(call_id, str):
        raise TraceError(f"{where}: call_id must be a string")
    out = None
    if "output_token_ids" in obj:
        out = _token_ids(obj["output_token_ids"], "output_token_ids", where, allow_empty=True)
    return TraceCall(
        lineno, call_id, sid, prompt, mnt, tok,
        float(arrival) if arrival is not None else None, out,
    )


def parse_lines(lines: Iterable[str]) -> list[TraceCall]:
    calls: list[TraceCall] = []
    for lineno, text in enumerate(lines):
        if not text.strip():
            continue
        try:
            obj = json.loads(text)
        except json.JSONDecodeError as e:
            raise TraceError(f"line {lineno}: not valid JSON ({e.msg})") from None
        calls.append(parse_call(obj, lineno))
    if not calls:
        raise TraceError("trace holds no calls")
    with_arrival = sum(c.arrival_s is not None for c in calls)
    if with_arrival not in (0, len(calls)):
        raise TraceError(
            f"arrival_s is on {with_arrival} of {len(calls)} lines; it must be on all or none"
        )
    tokenizers = {c.tokenizer for c in calls}
    if len(tokenizers) > 1:
        raise TraceError(f"lines disagree on tokenizer: {sorted(tokenizers)}")
    seen: set[str] = set()
    for c in calls:
        if c.call_id in seen:
            raise TraceError(f"line {c.line}: duplicate call_id {c.call_id!r}")
        seen.add(c.call_id)
    return calls


def load_trace(path: str | Path) -> list[TraceCall]:
    with open(path, encoding="utf-8") as f:
        return parse_lines(f)


# report


def write_report(path: str | Path, rows: Iterable[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({k: r[k] for k in REPORT_KEYS}) + "\n")


def _row_errors(r, block_size: int | None, simulated: bool | None) -> list[str]:
    if not isinstance(r, dict):
        return ["not a JSON object"]
    missing = [k for k in REPORT_KEYS if k not in r]
    if missing:
        return [f"missing keys {missing}"]
    errs = []
    for k in ("call_id", "session_id"):
        if not isinstance(r[k], str):
            errs.append(f"{k} must be a string")
    for k in _INT_KEYS:
        if not _is_int(r[k]) or r[k] < 0:
            errs.append(f"{k} must be an int >= 0, got {r[k]!r}")
    if not isinstance(r["simulated"], bool):
        errs.append("simulated must be a bool")
    elif simulated is not None and r["simulated"] is not simulated:
        errs.append(f"simulated is {r['simulated']}, expected {simulated}")
    reason = r["finish_reason"]
    if reason not in FINISH_REASONS:
        errs.append(f"finish_reason {reason!r} is not one of {FINISH_REASONS}")
    is_err = reason == "error"
    if is_err != isinstance(r["error"], str):
        errs.append("error must be a string exactly when finish_reason is error")
    if not _is_num(r["arrival_s"]) or r["arrival_s"] < 0:
        errs.append("arrival_s must be a number >= 0")
    for k in _TIME_KEYS:
        v = r[k]
        if v is None and is_err:
            continue
        if not _is_num(v) or v < 0:
            errs.append(f"{k} must be a number >= 0, got {v!r}")
    if errs:
        return errs
    p, c = r["prompt_tokens"], r["cached_tokens"]
    if p < 1:
        errs.append("prompt_tokens must be at least 1")
    if c > p - 1:
        errs.append(f"cached_tokens {c} exceeds prompt_tokens - 1 ({p - 1})")
    if block_size and c % block_size:
        errs.append(f"cached_tokens {c} is not a multiple of the block size {block_size}")
    if r["computed_tokens"] != p - c:
        errs.append("computed_tokens must equal prompt_tokens - cached_tokens")
    if not is_err:
        if r["output_tokens"] < 1:
            errs.append("a call that ran must produce at least one token")
        if not r["queue_s"] <= r["ttft_s"] <= r["total_s"]:
            errs.append("timings must satisfy queue_s <= ttft_s <= total_s")
    return errs


def validate_report_rows(
    rows: Iterable, block_size: int | None = None, simulated: bool | None = None
) -> list[str]:
    errs: list[str] = []
    seen: set = set()
    n = 0
    for i, r in enumerate(rows):
        n += 1
        errs += [f"row {i}: {e}" for e in _row_errors(r, block_size, simulated)]
        cid = r.get("call_id") if isinstance(r, dict) else None
        if cid in seen:
            errs.append(f"row {i}: duplicate call_id {cid!r}")
        seen.add(cid)
    if n == 0:
        errs.append("report holds no rows")
    return errs


def validate_report(
    path: str | Path, block_size: int | None = None, simulated: bool | None = None
) -> list[str]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for i, text in enumerate(f):
            if not text.strip():
                continue
            try:
                rows.append(json.loads(text))
            except json.JSONDecodeError as e:
                return [f"line {i}: not valid JSON ({e.msg})"]
    return validate_report_rows(rows, block_size, simulated)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m slipstream.core.trace")
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("validate", help=f"check a replay report against {SCHEMA}")
    v.add_argument("report")
    v.add_argument("--block-size", type=int, default=None, help="also check block multiples")
    v.add_argument("--real", action="store_true", help="expect simulated: false on every line")
    args = p.parse_args(argv)
    simulated = not args.real
    errs = validate_report(args.report, args.block_size, simulated)
    if errs:
        for e in errs[:50]:
            print(e, file=sys.stderr)
        print(f"{args.report}: {len(errs)} problems", file=sys.stderr)
        return 1
    with open(args.report, encoding="utf-8") as f:
        n = sum(1 for t in f if t.strip())
    print(f"{args.report}: {n} rows valid ({SCHEMA}, simulated: {str(simulated).lower()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
