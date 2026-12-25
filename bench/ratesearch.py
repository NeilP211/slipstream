"""Sustained-rate search for the open-loop benchmarks (B3 over HTTP, B3i in process).

The search runs a geometric grid of request rates from `start` upward in steps
of `factor` until every SLO level fails, then, per SLO level, bisects geometrically between the
last grid rate that passed and the first that failed. With a 2x grid and 3 bisection steps the
bracket is 2 ** (1 / 8), about 9% wide. A measurement at one rate serves every level, and a
rate is never measured twice (the caller's `measure` may also be backed by files, which is how
`bench/run.py --resume` skips finished rates).

Confirmation runs both bracket rates `reps` times. A rate passes if the p99 time to first token
pooled over every repetition meets the level, the mean time per output token meets its limit,
and at least two thirds of the repetitions (2 of 3) meet the level alone. The sustained rate is
the interval [r_pass, r_fail); the ratio of two engines is the interval
[r_pass_a / r_fail_b, r_fail_a / r_pass_b]. A bracket counts as sustained, and gives a ratio, only
if every run behind it was valid and both of its ends kept their verdict when they were run
again (`bracket_state`). Anything else is a search bracket and is named so.

SLO verdicts use the load client's definitions (bench/load/client.py): nearest-rank p99 over
every request, a failed or timed-out request counting as an infinite time to first token, and
the mean time per output token over successful requests.

Everything here is pure Python, so it is tested on Linux (tests/core/test_rate_search.py).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass

LEVELS_S = (1.0, 2.0, 4.0)
MIN_VALID = 0.99  # share of the requests of a run that must come back as asked
PROMPT_TOL = 1  # tokens by which a server's prompt count may differ from the prompt sent
TPOT_LIMIT_S = 0.1
HEADLINE_LEVEL_S = 2.0


@dataclass(frozen=True)
class SearchConfig:
    start: float = 0.25
    factor: float = 2.0
    bisect_steps: int = 3
    max_rate: float = 64.0
    levels: tuple[float, ...] = LEVELS_S

    def to_json(self) -> dict:
        return asdict(self)


def rate_key(rate: float) -> float:
    """Rates are rounded to 4 significant digits, so a rate has one name on disk."""
    return float(f"{rate:.4g}")


def percentile(xs: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (the client's definition); None for an empty list."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def slo_verdict(
    records: Sequence[Mapping], levels: Sequence[float] = LEVELS_S, tpot_limit: float = TPOT_LIMIT_S
) -> dict:
    """p99 TTFT (failures as inf), mean TPOT, and pass or fail per level, from request records
    in the load client's format (`ok`, `ttft_s`, `tpot_s`)."""
    ttfts = [r["ttft_s"] if r["ok"] else math.inf for r in records]
    tpots = [r["tpot_s"] for r in records if r["ok"] and r.get("tpot_s") is not None]
    p99 = percentile(ttfts, 99)
    mean_tpot = sum(tpots) / len(tpots) if tpots else None
    tpot_ok = mean_tpot is not None and mean_tpot <= tpot_limit
    passes = {lvl: p99 is not None and p99 <= lvl and tpot_ok for lvl in levels}
    return {
        "requests": len(records),
        "failures": sum(1 for r in records if not r["ok"]),
        "p99_ttft_s": None if p99 is None or math.isinf(p99) else p99,
        "mean_tpot_s": mean_tpot,
        "pass": {str(lvl): ok for lvl, ok in passes.items()},
    }


def passes_at(verdict: Mapping, level: float) -> bool:
    return bool(verdict["pass"][str(level)])


def search(measure: Callable[[float], Mapping], cfg: SearchConfig = SearchConfig()) -> dict:
    """Run the grid and the per-level bisections. `measure(rate)` returns a verdict (as
    `slo_verdict` gives, at least its `pass` map) and is called at most once per rate key."""
    seen: dict[float, Mapping] = {}
    order: list[float] = []

    def m(rate: float) -> Mapping:
        k = rate_key(rate)
        if k not in seen:
            seen[k] = measure(k)
            order.append(k)
        return seen[k]

    grid: list[float] = []
    r = cfg.start
    while rate_key(r) <= cfg.max_rate * (1 + 1e-9):
        v = m(r)
        grid.append(rate_key(r))
        if not any(passes_at(v, lvl) for lvl in cfg.levels):
            break
        r *= cfg.factor
    brackets = {}
    for lvl in cfg.levels:
        lo = hi = None
        for g in grid:
            if passes_at(seen[g], lvl):
                lo = g
            else:
                hi = g
                break
        if lo is not None and hi is not None:
            for _ in range(cfg.bisect_steps):
                mid = rate_key(math.sqrt(lo * hi))
                if mid in (lo, hi):
                    break
                if passes_at(m(mid), lvl):
                    lo = mid
                else:
                    hi = mid
        brackets[str(lvl)] = {
            "r_pass": lo,
            "r_fail": hi,
            "width": (hi / lo - 1) if lo and hi else None,
        }
    return {
        "config": cfg.to_json(),
        "grid": grid,
        "measured_order": order,
        "verdicts": {str(k): dict(v) for k, v in seen.items()},
        "brackets": brackets,
    }


def coarse_pass(result: Mapping, level: float) -> float | None:
    """The last grid rate that passed `level` before the first that failed (no bisection):
    the rate the tuning protocol runs each configuration at."""
    lo = None
    for g in result["grid"]:
        if passes_at(result["verdicts"][str(g)], level):
            lo = g
        else:
            break
    return lo


def tuned_config(result: Mapping) -> tuple[dict, bool]:
    """(configuration, tuned) of a finished tuning point. Without a winner among the valid runs
    the first configuration of the grid stands in, and `tuned` is False."""
    w = result.get("winner")
    if w and any(c["valid"] and c["config"] == w["config"] for c in result["configs"]):
        return dict(w["config"]), True
    return dict(result["configs"][0]["config"]), False


def majority(reps: int) -> int:
    """Repetitions that must pass alone: two thirds, rounded up (2 of 3, 1 of 1)."""
    return math.ceil(2 * reps / 3)


def confirm_rate(
    reps: Sequence[Sequence[Mapping]],
    levels: Sequence[float] = LEVELS_S,
    tpot_limit: float = TPOT_LIMIT_S,
) -> dict:
    """Pooled verdict over all repetitions plus the per-repetition count, per level."""
    pooled = slo_verdict([r for rep in reps for r in rep], levels, tpot_limit)
    alone = [slo_verdict(rep, levels, tpot_limit) for rep in reps]
    need = majority(len(reps))
    out = {"reps": len(reps), "need_alone": need, "pooled": pooled,
           "alone": [a["pass"] for a in alone], "pass": {}}  # fmt: skip
    for lvl in levels:
        n_alone = sum(passes_at(a, lvl) for a in alone)
        out["pass"][str(lvl)] = passes_at(pooled, lvl) and n_alone >= need
    return out


def sustained(bracket: Mapping, at_pass: Mapping | None, at_fail: Mapping | None,
              level: float) -> dict:  # fmt: skip
    """One level's bracket with the outcome of its confirmation runs. `at_pass` and `at_fail` are
    None when that end was not run again. `bracket_state` judges the result."""
    return {
        "level_s": level,
        "r_pass": bracket["r_pass"],
        "r_fail": bracket["r_fail"],
        "confirm_pass_rate_passed": None if at_pass is None else passes_at(at_pass, level),
        "confirm_fail_rate_failed": None if at_fail is None else not passes_at(at_fail, level),
    }


def validity(records: Sequence[Mapping]) -> dict:
    """Whether a run counts: at least 99% of its requests returned every token asked for, and
    at least 99% of the answers report the length of the prompt that was sent (an answer
    without a count is no evidence, so it does not match)."""
    ok = [r for r in records if r["ok"]]
    full = sum(r["output_tokens"] == r["max_tokens"] for r in ok)
    same = sum(None not in (r["prompt_tokens"], r["expected_prompt_tokens"])
               and abs(r["prompt_tokens"] - r["expected_prompt_tokens"]) <= PROMPT_TOL
               for r in ok)  # fmt: skip
    out = {"full_length_fraction": full / len(records) if records else 0.0,
           "prompt_match_fraction": same / len(ok) if ok else 0.0}  # fmt: skip
    return {**out, "valid": all(f >= MIN_VALID for f in out.values())}


def invalid_reason(doc: Mapping) -> tuple[float, str] | None:
    """(share of good requests, what was wrong) of a measured rate that is not valid."""
    if doc.get("valid") is not False:
        return None
    full = doc["full_length_fraction"]
    if full < MIN_VALID:
        return full, f"only {100 * full:.0f}% of requests came back full length"
    same = doc["prompt_match_fraction"]
    return same, f"only {100 * same:.0f}% of answers report the prompt length that was sent"


def worst_invalid(docs: Iterable[Mapping]) -> dict[float, str]:
    """{rate: reason} over the runs of one configuration, the worst run of each rate."""
    worst: dict[float, tuple[float, str]] = {}
    for d in docs:
        bad = invalid_reason(d)
        if bad is not None:
            worst[d["rate"]] = min(bad, worst.get(d["rate"], bad))
    return {rate: f"{why} in the worst run" for rate, (_, why) in worst.items()}


def bracket_state(b: Mapping | None, invalid: Mapping[float, str]) -> tuple[str, str]:
    """(state, why) of a bracket. Only `confirmed` is a sustained rate:
    invalid      an end was measured in a run that does not count
    search       an end was never run again
    unconfirmed  an end did not keep its verdict when it was run again
    confirmed    every end the search found kept its verdict (the pass rate is missing when the
                 engine failed at the lowest rate, the fail rate when it never failed)"""
    ends = [(k, b[k]) for k in ("r_pass", "r_fail") if (b or {}).get(k) is not None]
    if not ends:
        return "search", "no rate was measured"
    for _, r in ends:
        if r in invalid:
            return "invalid", f"{invalid[r]} at {r:.3f} req/s (needs {100 * MIN_VALID:.0f}%)"
    kept = {"r_pass": b.get("confirm_pass_rate_passed"),
            "r_fail": b.get("confirm_fail_rate_failed")}  # fmt: skip
    for k, r in ends:
        if kept[k] is None:
            return "search", f"no confirmation runs at {r:.3f} req/s"
    for k, r in ends:
        if not kept[k]:
            p99 = b["confirm"][k]["pooled"]["p99_ttft_s"]
            did = "failed" if k == "r_pass" else "passed"
            note = "" if k == "r_pass" else ", so it is no upper bound"
            return "unconfirmed", (f"{r:.3f} req/s {did} its confirmation runs{note} (pooled p99 "
                                   f"TTFT {'inf' if p99 is None else f'{p99:.2f}'} s)")  # fmt: skip
    return "confirmed", "both ends kept their verdict"


def ratio_interval(a: Mapping, b: Mapping) -> list[float | None]:
    """[r_pass_a / r_fail_b, r_fail_a / r_pass_b]; an end is None when a rate it needs is
    missing (no failing rate found, or no passing rate)."""
    lo = a["r_pass"] / b["r_fail"] if a.get("r_pass") and b.get("r_fail") else None
    hi = a["r_fail"] / b["r_pass"] if a.get("r_fail") and b.get("r_pass") else None
    return [lo, hi]


def overlap(a: Sequence | None, b: Sequence | None) -> bool | None:
    """Whether two ratio intervals overlap. A missing upper end means no upper limit was found;
    a missing lower end means nothing is known, and the answer is None."""
    if not a or not b or a[0] is None or b[0] is None:
        return None
    hi_a, hi_b = (math.inf if x[1] is None else x[1] for x in (a, b))
    return a[0] < hi_b and b[0] < hi_a


def abba(items: Sequence[str], reps: int) -> list[tuple[int, str]]:
    """(rep, item) pairs in ABBA order: forward on even repetitions, reversed on odd."""
    out = []
    for k in range(reps):
        seq = list(items) if k % 2 == 0 else list(reversed(items))
        out += [(k, it) for it in seq]
    return out
