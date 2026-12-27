"""Every table row and every sentence with a number that comes from the follow-up pass, for
README.md, docs/RESULTS.md and the results section of docs/FOLLOWUP.md. Same rules as `claims.py`.

Most values are fields of `results/followup/summary.json`, which `bench/followup_report.py`
computes from the committed runs (a test compares the two); the rest is read from the runs, the
power log or the design in `bench/followup.py`.
"""
# ruff: noqa: E501 (whole sentences of the documents)

from __future__ import annotations

import json
import sys
from pathlib import Path

import figlib as fl
import headline as hl
import ratesearch as rs
from claims import GIB, LOAD_MINUTES, MLX, S, f0, f1, f2, f3, med, say, span

sys.path.insert(0, str(fl.ROOT / "bench"))
import conditions as cond  # noqa: E402
import followup as fu  # noqa: E402

ESTIMATE_H, ESTIMATE_ROUNDS = 8.8, "two"  # the arithmetic of the design, docs/FOLLOWUP.md
US, GATHER = "slipstream-kernel", "slipstream-gather"
LV = rs.HEADLINE_LEVEL_S
FULL = fu.run.SIZES["followup"]
NARROW = 0.05  # the width FOLLOWUP.md calls a small range of ratios


def f0ms(seconds: float) -> str:
    return f0(1000 * seconds)


def hms(t: float) -> str:
    return cond.clock(t).split()[1]


def most_that_pass(requests: int) -> int:
    """How many of `requests` may be over the level before the p99 is."""
    return max(k for k in range(requests)
               if rs.percentile([0.0] * (requests - k) + [LV + 1] * k, 99) <= LV)  # fmt: skip


def batch(shape: str) -> int:
    return int(shape.split()[0][1:])


class Followup:
    """The follow-up's summary, points and power log."""

    def __init__(self, root: Path):
        self.root = root
        s = self.summary = json.loads((root / "summary.json").read_text())
        self.points = fl.all_points(root)
        self.c1, self.cond, self.b7, self.b7m = (s[k] for k in ("c1", "conditions", "b7", "b7m"))
        self.ours = self.c1["rates"][hl.SLIP]
        [self.base] = self.c1["rates"][hl.MLX]
        passed = [r for r in self.ours if r["passes_2s"]]
        self.passed, self.near, self.failed = passed[-1], passed[0], self.ours[-1]
        # what the words of the documents rest on
        assert self.c1["outcome"] == "established" and not s["provisional"]
        assert self.c1["registered"]["outcome"] == "not established"
        assert self.c1["ratio_interval"][1] is None
        assert [r["passes_2s"] for r in self.ours] == [True, True, False]
        assert not self.base["passes_2s"] and min(self.base["p99_ttft_alone_s"]) > LV
        assert self.base["p99_ttft_ci95_s"][0] > LV
        assert all(r["p99_ttft_ci95_s"][0] < LV < r["p99_ttft_ci95_s"][1] for r in passed)
        assert {r["over_2s"] for r in passed} == {most_that_pass(self.passed["requests"])}
        assert all(a < b for a, b in zip(self.failed["p99_ttft_alone_s"],
                                         self.base["p99_ttft_alone_s"], strict=True))  # fmt: skip
        registered = json.loads((fu.ROOT / "results/quiet/full/b3/verdict.json").read_text())
        again = registered["result"]["sustained"][hl.SLIP][str(LV)]
        assert again["r_pass"] == self.passed["rate"]
        self.registered_p99 = again["confirm"]["r_pass"]["pooled"]["p99_ttft_s"]

    def uniform(self, which: str) -> list[float]:
        """Kernel over dense, bfloat16, uniform batches of 8 or more."""
        return [r[which] for r in self.b7 if "above_1.5" in r]

    def steps(self, engine: str, large: bool) -> list[float]:
        """Decode step, follow-up over registered, per shape: batch 1, or batches of 8 or more."""
        rows = [r for r in self.b7m if r["engine"] == engine and (batch(r["shape"]) > 1) == large]
        assert all(r["ranges_overlap"] != large for r in rows)
        return [r["open_over_closed"] for r in rows]


def readme(d: Followup) -> list[str]:
    p, b = d.passed, d.base
    lid = span(d.uniform("lid_open_median"), f2)
    return [
        say("slipstream passed {s} s at {rp} requests per second (p99 {p} s) and mlx_lm.server "
            "failed at {rf} (p99 {q} s), a ratio of at least {x} where the target was {t}. "
            "slipstream had {k} of {n} requests over {s} s, the most that still passes.",
            s=f0(LV), rp=f3(p["rate"]), p=f3(p["p99_ttft_s"]), rf=b["rate"], q=f2(b["p99_ttft_s"]),
            x=f2(d.c1["ratio_interval"][0]), t=hl.C1_MIN, k=p["over_2s"], n=p["requests"]),
        say("started mlx_lm.server with {flag}, which is not its default.", flag=flag(d)),
        say("and about {h} hours more for the follow-up", h=f0(d.cond["wall_h"])),
        say("The {ci}% interval of its p99 at {r} requests per second is {lo} to {hi} s", ci=95,
            r=f3(p["rate"]), lo=f2(p["p99_ttft_ci95_s"][0]), hi=f2(p["p99_ttft_ci95_s"][1])),
        say("Its tokens also came more slowly, {a} ms each against {b} ms for mlx_lm.server at {r}.",
            a=f0ms(p["mean_tpot_s"]), b=f0ms(b["mean_tpot_s"]), r=b["rate"]),
        say("got {a}x to {b}x on uniform batches of {n} or more.", a=lid[0], b=lid[1],
            n=hl.K3_MIN_BATCH),
    ]  # fmt: skip


def flag(d: Followup) -> str:
    """The changed baseline setting, as every measured run of the server was started with it."""
    runs = [json.loads(p.read_text()) for p in d.root.glob("tune/mlx_lm.server/cfg*.json")]
    runs += [p["result"] for n, p in d.points.items() if n.startswith("b3/confirm-mlx_lm")]
    [cmd] = {tuple(r["launch"]["cmd"][-2:]) for r in runs}
    return f"`{' '.join(cmd)}`"


def results(d: Followup) -> list[str]:
    p, b = d.passed, d.base
    was, now = (span(d.uniform(k), f2) for k in ("lid_closed", "lid_open_median"))
    kernel = span(d.steps(US, True), f2)
    ci, base_ci = ([f2(x) for x in r["p99_ttft_ci95_s"]] for r in (p, b))
    small = [x for e in (US, GATHER, MLX) for x in d.steps(e, False)]
    return [
        say("| C1 | mlx_lm.server runs with {flag}; new draws of requests; every rate is judged by the "
            "confirmation rule, without a search before it | not established | established: slipstream "
            "passes at {rp} req/s, mlx_lm.server fails at {rf}, ratio at least {x} (target {t}) |",
            flag=flag(d), rp=f3(p["rate"]), rf=f3(b["rate"]), x=f2(d.c1["ratio_interval"][0]),
            t=hl.C1_MIN),
        say("| C3 | lid open, {n} runs per dtype instead of one | {a}x to {b}x on uniform batches of "
            "{k} or more | {x}x to {y}x; the registered verdict stays |", n=FULL["b7_reps"], a=was[0],
            b=was[1], k=hl.K3_MIN_BATCH, x=now[0], y=now[1]),
        say("At {r} req/s its p99 TTFT is {p} s ({q}% interval {lo} to {hi} s), with {k} of {n} "
            "requests over {s} s, the most that still passes. On the registered draws the same rate "
            "failed with {was} s. mlx_lm.server's fail at {rf} req/s is clear: {bp} s ({blo} to {bhi} "
            "s).", r=f3(p["rate"]), p=f3(p["p99_ttft_s"]), q=95, lo=ci[0], hi=ci[1], k=p["over_2s"],
            n=p["requests"], s=f0(LV), was=f2(d.registered_p99), rf=f3(b["rate"]),
            bp=f2(b["p99_ttft_s"]), blo=base_ci[0], bhi=base_ci[1]),
        say("slipstream's tokens came more slowly, {a} ms each at {r} req/s against {b} ms for "
            "mlx_lm.server at {q}.", a=f0ms(p["mean_tpot_s"]), r=f3(p["rate"]),
            b=f0ms(b["mean_tpot_s"]), q=f3(b["rate"])),
        say("At batch {one} the decode step changed by at most {x}%, and on batches of {k} or more the "
            "kernel's took {a} to {b} of the time above", one=1,
            x=f0(max(abs(100 * x - 100) for x in small)), k=hl.K3_MIN_BATCH, a=kernel[0], b=kernel[1]),
    ]  # fmt: skip


def followup_c1(d: Followup) -> list[str]:
    reps = FULL["walk"]["reps"]
    seeds = [d.points[f"b3/confirm-{hl.SLIP}-{d.passed['rate']:g}-rep{r}"]["seed"] for r in reps]
    p, near, fail, b = d.passed, d.near, d.failed, d.base
    out = [say("| Engine | Rate, req/s | p99 TTFT of {n} requests ({q}% bootstrap) | Each run alone, seeds "
               "{s} | Requests over {t} s | Mean time per token | At {t} s |", n=p["requests"], q=95,
               s=", ".join(map(str, seeds)), t=f0(LV))]  # fmt: skip
    for name, rows in (("slipstream, tuned", d.ours),
                       ("mlx_lm.server, tuned, prompt cache off", [b])):  # fmt: skip
        for r in rows:
            lo, hi = map(f2, r["p99_ttft_ci95_s"])
            out.append(f"| {name} | {r['rate']} | {f3(r['p99_ttft_s'])} s ({lo} to {hi}) | "
                       f"{', '.join(map(f2, r['p99_ttft_alone_s']))} s | {r['over_2s']} | "
                       f"{f0ms(r['mean_tpot_s'])} ms | {'pass' if r['passes_2s'] else 'fail'} |")  # fmt: skip
    twin, inproc = d.c1["in_process_brackets"], d.c1["in_process"]
    needed = min(r for r in FULL["walk"]["ladder"] if r / b["rate"] >= hl.C1_MIN)
    assert needed not in [r["rate"] for r in d.ours]
    assert all(r["valid"] == [True] * 3 and r["full_length_fraction"] == [1.0] * 3
               for r in (*d.ours, b))  # fmt: skip
    tune = d.summary["mlx_lm_tuning"]
    assert all(c["valid"] for c in tune["configs"])
    won, tuned = tune["winner"]["config"], span((c["p99_ttft_s"] for c in tune["configs"]), f2)
    tpot = span((r["mean_tpot_s"] for r in d.ours), f0ms)
    return out + [
        say("All {n} runs are valid: every request came back at full length. slipstream's bracket is [{a}, {b}) "
            "req/s and mlx_lm.server's is [none, {c}). The lower end of the ratio is {r} / {q} = {x}, above the "
            "bar of {t}, and it has no upper end because no lower rate was tried. The in-process search gives "
            "[{lo}, {hi}] (slipstream [{s0}, {s1}), mlx-lm [{m0}, {m1}), not confirmed).",
            n=sum(r["runs"] for r in (*d.ours, b)), a=f3(p["rate"]), b=f3(fail["rate"]),
            c=f3(b["rate"]), r=p["rate"], q=b["rate"], x=f2(d.c1["http"][0]), t=hl.C1_MIN,
            lo=f2(inproc[0]), hi=f2(inproc[1]), s0=f3(twin["slipstream"][0]),
            s1=f3(twin["slipstream"][1]), m0=f3(twin["mlx_lm"][0]), m1=f3(twin["mlx_lm"][1])),
        say("With {n} requests a rate passes with at most {k} of them over {s} s, and both passing rates had "
            "exactly {k}. The margins are {a} ms and {b} ms, and both {q}% intervals contain {s} s. On the "
            "registered draws the same {r} req/s failed with a p99 of {w} s. Between {r0} and {r1} req/s the "
            "p99 moves only from {p0} to {p1} s", n=p["requests"], k=most_that_pass(p["requests"]),
            s=f0(LV), a=f0ms(LV - near["p99_ttft_s"]), b=f0ms(LV - p["p99_ttft_s"]), q=95, r=p["rate"],
            w=f2(d.registered_p99), r0=near["rate"], r1=fail["rate"], p0=f2(near["p99_ttft_s"]),
            p1=f2(fail["p99_ttft_s"])),
        say("The claim needs a pass at {r} req/s or above.", r=needed),
        say("Each of its three runs is above {s} s alone, and so is the whole {q}% interval.", s=f0(LV),
            q=95),
        say("slipstream's p99 at {a} req/s is lower than mlx_lm.server's at {b}. This does not depend on "
            "where the {s} s line is.", a=fail["rate"], b=b["rate"], s=f0(LV)),
        say("{a} to {b} ms per token against {c} ms for mlx_lm.server at its lower rate. Both are inside the "
            "limit of {m} ms.", a=tpot[0], b=tpot[1], c=f0ms(b["mean_tpot_s"]), m=f0ms(rs.TPOT_LIMIT_S)),
        say("All {n} tuning configurations were valid with the cache off, with a p99 of {a} to {b} s at {r} "
            "req/s on the tuning draw. The winner has a prompt concurrency of {p}, a decode concurrency of "
            "{q} and a prefill step of {s}.", n=len(tune["configs"]), a=tuned[0], b=tuned[1],
            r=tune["rate"], p=won["prompt_concurrency"], q=won["decode_concurrency"],
            s=won["prefill_step_size"]),
    ]  # fmt: skip


def followup_c3(d: Followup) -> list[str]:
    out: list[str] = []
    cells: dict[tuple, dict] = {}
    for r in d.b7:
        lo, hi = span(r["lid_open"], f2)
        cells.setdefault((r["dtype"], r["shape"]), {})[r["path"]] = (
            f"{f2(r['lid_closed'])} | {f2(r['lid_open_median'])} ({lo} to {hi}) | "
            f"{'yes' if r['closed_inside_open_range'] else 'no'}")  # fmt: skip
    out += [f"| {t} {shape} | {c['kernel']} | {c['gather']} |" for (t, shape), c in cells.items()]
    steps: dict[str, dict] = {}
    for r in d.b7m:
        steps.setdefault(r["shape"], {})[r["engine"]] = (
            f"{f1(med(r['lid_closed_ms']))} / {f1(med(r['lid_open_ms']))}, "
            f"{f2(r['open_over_closed'])}{', overlap' if r['ranges_overlap'] else ''}")  # fmt: skip
    out += [f"| {shape} | " + " | ".join(c.get(e, "no number") for e in (US, GATHER, MLX)) + " |"
            for shape, c in steps.items()]  # fmt: skip

    was, now = ([f2(x) for x in d.uniform(k)] for k in ("lid_closed", "lid_open_median"))
    assert all(r["above_1.5"] == {"lid_closed": True, "lid_open_median": True}
               for r in d.b7 if "above_1.5" in r)  # fmt: skip
    large = [max(r["lid_open"]) - min(r["lid_open"]) for r in d.b7 if batch(r["shape"]) > 1]
    [wide] = [r for r in d.b7 if (r["dtype"], r["shape"], r["path"]) ==
              ("bfloat16", "B32 2x2048+30x128", "gather")]  # fmt: skip
    [one] = [r for r in d.b7 if (r["dtype"], r["shape"], r["path"]) ==
             ("bfloat16", "B1 T1024", "kernel")]  # fmt: skip
    small = [x for e in (US, GATHER, MLX) for x in d.steps(e, False)]
    assert len(small) == 6
    big = {e: span(d.steps(e, True), f2) for e in (US, GATHER, MLX)}
    over = [p for n, p in d.points.items() if n.startswith("b7m/mlx_lm")]
    peak = span((p["memory"]["max_process_bytes"] / GIB for p in over), f2)
    return out + [
        say("The bfloat16 kernel on uniform batches of {n} or more is above {k} in both sets: {a}, {b} and "
            "{c} registered, {x}, {y} and {z} in the follow-up.", n=hl.K3_MIN_BATCH, k=hl.K3_MAX,
            a=was[0], b=was[1], c=was[2], x=now[0], y=now[1], z=now[2]),
        say("{a} of the {b} registered ratios lie inside the follow-up range. On batches of {n} or more that "
            "range is less than {w} wide in {c} of {e} cases",
            a=sum(r["closed_inside_open_range"] for r in d.b7), b=len(d.b7), n=hl.K3_MIN_BATCH,
            w=NARROW, c=sum(x < NARROW for x in large), e=len(large)),
        say("gather on the bfloat16 batch of {n} with mixed lengths is {a} against {b}.",
            n=batch(wide["shape"]), a=f2(wide["lid_open_median"]), b=f2(wide["lid_closed"])),
        say("At batch {n} the follow-up runs disagree with each other ({a}, {b} and {c} for the bfloat16 "
            "kernel at {t} tokens)", n=1, t=one["shape"].split("T")[1],
            **dict(zip("abc", map(f2, sorted(one["lid_open"])), strict=True))),
        say("At batch {n} nothing changed: all six ratios are {a} to {b} and all ranges overlap.", n=1,
            a=f2(min(small)), b=f2(max(small))),
        say("On batches of {n} or more every follow-up median is lower and no ranges overlap: {a} to {b} of "
            "the registered step for the kernel, {c} to {e} for gather, {g} to {h} for mlx-lm.",
            n=hl.K3_MIN_BATCH, a=big[US][0], b=big[US][1], c=big[GATHER][0], e=big[GATHER][1],
            g=big[MLX][0], h=big[MLX][1]),
        say("went over the memory budget again ({a} to {b} GiB against {c}) and grew swap by up to {m} MB",
            a=peak[0], b=peak[1], c=f2(S["memory_limit"] / GIB),
            m=f0(max(p["environment"]["swap_growth_mb"] for p in over))),
    ]  # fmt: skip


def followup_conditions(d: Followup) -> list[str]:
    c = d.cond
    start, end = c["start"].split(), c["end"].split()
    events = cond.parse_events((d.root / "power_events.txt").read_text())
    first = min(cond.window(p)[0] for p in d.points.values())
    shown = [s for s in cond.display_on_spans(events) if s[1] > first]
    longest = max(shown, key=lambda s: s[1] - s[0])
    tune = d.points["tune/mlx_lm.server"]
    a, b = cond.window(tune)
    # the display was on only between the last B7m run and the end of the tuning
    b7m_end = max(cond.window(p)[1] for n, p in d.points.items() if n.startswith("b7m/"))
    assert b7m_end < shown[0][0] and a < longest[0] and shown[-1][1] < b
    assert c["sleeps"] == c["lid_closed_s"] == c["thermal_limit_readings"] == 0
    assert c["lid_readings"] == {"True": 0, "False": c["points"], "None": 0}
    [coarse] = tune["result"]["coarse"]["verdicts"].values()
    config = fu.run.DEFAULTS["mlx_lm.server"]
    [again] = [x for x in tune["result"]["configs"]
               if all(config[k] == v for k, v in x["config"].items())]  # fmt: skip
    slip = [(p["environment"]["swap_growth_mb"], p) for n, p in d.points.items()
            if n.startswith("b3/confirm") and p["environment"]["swap_growth_mb"] > 0]  # fmt: skip
    [(swap, grew)] = slip
    servers = [p["memory"]["max_process_bytes"] / GIB for n, p in d.points.items()
               if n.startswith(("b3/confirm", "tune/"))]  # fmt: skip
    return [
        say("{n} points at revision {v}, from {t0} on {d0} to {t1} on {d1} (US Eastern): {h} h. The arithmetic "
            "said {e} h for {r} rounds. slipstream passed {p}, so there was a third.", n=c["points"],
            v=c["revisions"][0], t0=start[1], d0=start[0], t1=end[1], d1=end[0], h=f2(c["wall_h"]),
            e=ESTIMATE_H, r=ESTIMATE_ROUNDS, p=d.passed["rate"]),
        say("{a} points waited at the load gate, {b} minutes in total. The {m}-minute load was at most {x} at "
            "the start of a point and at most {y} at the end of one.", a=c["points_that_waited"],
            b=c["waited_min"], m=LOAD_MINUTES, x=f2(c["load_at_start_max"]), y=f2(c["load_at_end_max"])),
        say("The display was on for {a} minutes in all, in short spells between {t0} and {t1}, so something "
            "woke it", a=f0(c["display_on_min"]), t0=hms(shown[0][0])[:5],
            t1=hms(shown[-1][1] + 59)[:5]),
        say("The longest, {a} to {b}, is in the first tuning run, of the default configuration, which the grid "
            "ran again later (p99 {x} s, then {y} s).", a=hms(longest[0]), b=hms(longest[1]),
            x=f2(coarse["p99_ttft_s"]), y=f2(again["p99_ttft_s"])),
        say("Swap grew by {m} MB in one slipstream run at {r} req/s. No server came near the memory budget "
            "(largest {g} GiB).", m=f0(swap), r=grew["result"]["rate"], g=f2(max(servers))),
    ]  # fmt: skip


def claims(root: Path) -> dict[str, list[str]]:
    """{document: texts that must be in it}."""
    d = Followup(root)
    return {"README.md": readme(d), "docs/RESULTS.md": results(d),
            "docs/FOLLOWUP.md": [*followup_c1(d), *followup_c3(d), *followup_conditions(d)]}  # fmt: skip
