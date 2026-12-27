"""Every table row and every sentence with a number of the registered study in README.md and
docs/RESULTS.md, with the numbers filled in from the result files. `claims_followup.py` does the same
for the follow-up, and `check_readme_numbers.py` compares both with the documents.

A number enters a text only as a field of `say` or a cell of `row`, computed here from a named
file, or taken from the benchmark's own settings. A number typed into a template is an error.
Three facts about the setup are in no result file; they are the constants below.
"""
# ruff: noqa: E501 (whole sentences of the documents)

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable, Iterable
from pathlib import Path

import fig_spec
import fig_throughput
import figlib as fl
import headline as hl
import ratesearch as rs
import run
import table_ablation
from numbers_in_text import extract_numbers

GPU_CORES = 10  # `system_profiler SPDisplaysDataType` on the machine of the passes
LOAD_MINUTES = 1  # the first of the three load averages
FIRST_LOAD_LINE = 1.0  # the gate before the amendment of 2026-12-22
LATE_MS = 5  # gate of the load client's timing check (O12)

US, GATHER, MLX, LLAMA = "slipstream-kernel", "slipstream-gather", "mlx_lm", "llama-server"
MIB, GIB = 2.0**20, 2.0**30
S = run.SIZES["full"]
L = S["load"]
B1 = S["b1"]


def say(template: str, **values) -> str:
    """The template with its fields filled in. The template itself may not contain a number."""
    typed = extract_numbers(re.sub(r"\{\w+\}", "x", template))
    if typed:
        raise ValueError(f"number typed into a template: {typed[0].text!r} in {template[:60]!r}")
    return template.format(**values)


def row(label: str, *cells) -> str:
    return "| " + " | ".join([say(label), *map(str, cells)]) + " |"


def f(digits: int) -> Callable[[float], str]:
    return lambda x: f"{x:.{digits}f}"


f0, f1, f2, f3 = map(f, range(4))


def pct(x: float) -> str:
    return "0%" if x == 0 else f"{100 * x:.1f}%"


def med(xs: Iterable[float]) -> float:
    return statistics.median(xs)


def span(xs: Iterable[float], fmt: Callable[[float], str]) -> tuple[str, str]:
    xs = list(xs)
    return fmt(min(xs)), fmt(max(xs))


class Data:
    """The result files of one quiet result set."""

    def __init__(self, results: Path):
        self.root = results
        self.points = fl.all_points(results)
        self.derived = json.loads((results / "derived.json").read_text())
        self.conditions = json.loads((results / "conditions.json").read_text())
        self.suite = json.loads((results / "pytest_report.json").read_text())["counts"]
        self.b1 = fig_throughput.data(results)[0]

    def res(self, name: str) -> dict:
        return self.points[name]["result"]

    def bench(self, name: str) -> dict[str, dict]:
        return {n.split("/")[1]: p for n, p in self.points.items() if n.startswith(name + "/")}

    def speeds(self, engine: str, variant: str) -> list[str]:
        return [f1(x) for _, x in self.b1[variant][engine]]

    def speed(self, engine: str, variant: str, batch: int) -> str:
        return f1(dict(self.b1[variant][engine])[batch])

    def over_budget(self, prefix: str = "") -> list[float]:
        """Process peaks in GiB of the points above the memory limit."""
        return [p["memory"]["max_process_bytes"] / GIB for n, p in self.points.items()
                if n.startswith(prefix) and p["memory"].get("under_limit") is False]  # fmt: skip


def memory(d: Data) -> dict:
    v = d.res("b3i/verdict")
    m = {e: {k: v["memory"][e][f"{k}_bytes"] / MIB for k in ("needed", "held", "footprint_delta")}
         for e in ("slipstream", "mlx_lm")}  # fmt: skip
    return {"ours": m["slipstream"], "theirs": m["mlx_lm"],
            "ratio": v["footprint_ratio_mlx_lm_over_slipstream"]}  # fmt: skip


def paging(d: Data) -> dict:
    """The C3 ratios of the bfloat16 kernel: uniform batches of 8 or more, and mixed batches."""
    r = hl.kernel_ratios(d.points["b7/bfloat16"])
    return {"uniform": [x["kernel_over_dense"] for n, x in r.items() if hl.uniform_b8_plus(n)],
            "mixed": [x["kernel_over_dense"] for n, x in r.items() if "x" in n]}  # fmt: skip


def bracket(d: Data, cfg: str) -> dict:
    return d.res("b3/verdict")["sustained"][cfg][str(rs.HEADLINE_LEVEL_S)]


def slower_from(d: Data) -> dict[str, int]:
    """Smallest batch size from which one engine beats another on every larger one too."""
    def first(variant, fast, slow):
        a, b = (dict(d.b1[variant][e]) for e in (fast, slow))
        good = [n for n in a if all(a[m] > b[m] for m in a if m >= n)]
        return min(good)

    assert first("uniform", MLX, US) == 1
    llama = {first(v, LLAMA, e) for v in ("uniform", "mixed") for e in (US, MLX)}
    return {"us_mixed": first("mixed", US, MLX), "llama": max(llama)}


def best_speedups(d: Data) -> dict[tuple[str, float], dict[int, float]]:
    """{(pair, temperature): {batch: median speed-up of the best K}}."""
    out: dict = {}
    for temp, groups in fig_spec.data(d.root)[0].items():
        for (pair, _), rows in groups.items():
            cell = out.setdefault((pair[:2], temp), {})
            for b, speedup, *_ in rows:
                cell[b] = max(speedup, cell.get(b, 0.0))
    return out


def readme(d: Data) -> list[str]:
    m, c3, ours = memory(d), paging(d), bracket(d, "slipstream-tuned")
    lag = d.derived["http_timing"]["send_lag_ms"]
    static = d.points["b1/slipstream-kernel-mixed-rep0"]["environment"]["static"]
    best = best_speedups(d)
    top = max((x, b) for cell in best.values() for b, x in cell.items())
    lose = [b for b in S["b5"]["batches"] if all(c[b] < 1 for c in best.values())]
    level = f"{rs.HEADLINE_LEVEL_S:g}"
    mib = {"ours": f0(m["ours"]["footprint_delta"]), "theirs": f0(m["theirs"]["footprint_delta"])}
    uni, mix = span(c3["uniform"], f2), [f2(x) for x in c3["mixed"]]
    frm = slower_from(d)
    over = span(d.over_budget("b1/mlx_lm-mixed"), f2)
    out = [
        say("It served the same requests in {ours} MiB of working memory where mlx-lm needed "
            "{theirs} MiB.", **mib),
        say("(MacBook Air, {gpu}-core GPU, {ram} GB, no fan)", gpu=GPU_CORES,
            ram=f0(static["ram_bytes"] / GIB)),
        say("slipstream needs {ours} MiB beyond the loaded model and mlx-lm needs {theirs} MiB, a "
            "ratio of {ratio}. The target was {target}.", **mib, ratio=f2(m["ratio"]),
            target=f"{hl.C2_MIN:g}"),
        say("takes {a}x to {b}x as long through a block table as with a dense contiguous cache on "
            "uniform batches of {n} or more. On two batches that mix long and short contexts it "
            "takes {c}x and {e}x.", a=uni[0], b=uni[1], n=hl.K3_MIN_BATCH, c=mix[0], e=mix[1]),
        say("slipstream passed a p99 time to first token of {s} s at {rp} requests per second in "
            "the rate search and failed at {rf}, but {rp} did not hold when it was run again (p99 "
            "{p99} s).", s=level, rp=f3(ours["r_pass"]), rf=f3(ours["r_fail"]),
            p99=f2(ours["confirm"]["r_pass"]["pooled"]["p99_ttft_s"])),
        say("closed loop, median of {n} runs:", n=S["reps"]),
        say("faster at every mixed batch size from {n} up.", n=frm["us_mixed"]),
        say("memory budget ({a} to {b} GiB against {lim})", a=over[0], b=over[1],
            lim=f2(S["memory_limit"] / GIB)),
        say("llama-server shows the highest numbers from batch {n} up", n=frm["llama"]),
        say("Shaded bands are the {s} s brackets of the rate search", s=level),
        say("has a confirmed request rate at a p99 time to first token of {s} s.", s=level),
        say("The load client sent {p}% of its requests within {p99} ms of their time and the latest "
            "one {max} ms late.", p=99, p99=f2(lag["p99"]), max=f0(lag["max"])),
        say("With the best draft length it gains up to {x}x at {b} sequences and loses at {n} on "
            "every pair and temperature tested.", x=f2(top[0]), b=top[1], n=min(lose)),
    ]  # fmt: skip
    shown = [B1["batches"][0], 8, B1["batches"][-1]]
    head = {"uniform": say("uniform, {n} tokens each", n=B1["prompt"]),
            "mixed": say("mixed, one of {n} tokens, the rest {m}", n=B1["long"],
                         m=run.b1_lens(2, "mixed", S)[1])}  # fmt: skip
    for variant, label in head.items():
        mark = " (over budget)" if d.over_budget(f"b1/{MLX}-{variant}") else ""
        for b in shown:
            us, mlx, llama = (d.speed(e, variant, b) for e in (US, MLX, LLAMA))
            first = f"| {label if b == shown[0] else ''} | "
            out.append(first.replace("|  |", "| |") + f"{b} | {us} | {mlx}{mark} | {llama} |")
    return out


def results_c1(d: Data) -> list[str]:
    levels = [str(x) for x in rs.LEVELS_S]
    sustained = d.res("b3/verdict")["sustained"]
    conf = {c: x["confirm"]["r_pass"] for c in sustained
            if (x := sustained[c][str(rs.HEADLINE_LEVEL_S)])["r_pass"] is not None}  # fmt: skip

    def end(x: float | None, bad: dict) -> str:
        return "none" if x is None else "invalid" if x in bad else f3(x)

    def cells(cfg: str) -> list[str]:
        bad = fl.invalid_rates(d.root, "b3", cfg)
        out = []
        for lv in levels:
            b = sustained[cfg][lv]
            lo, hi = end(b["r_pass"], bad), end(b["r_fail"], bad)
            out.append("invalid" if (lo, hi) == ("none", "invalid") else f"[{lo}, {hi})")
        p99 = conf[cfg]["pooled"]["p99_ttft_s"] if cfg in conf else None
        return [*out, "invalid" if p99 is None else f"{f2(p99)} s"]

    chunk = rs.tuned_config(d.res("tune/slipstream"))[0]["prefill_tokens"]
    labels = {"slipstream-tuned": say("slipstream, tuned ({n}-token chunks)", n=chunk),
              "slipstream-default": "slipstream, default",
              "slipstream-gather-tuned": "slipstream, gather attention, tuned with the kernel",
              "llama-server-tuned": "llama-server, tuned",
              "llama-server-default": "llama-server, default"}  # fmt: skip
    mlx = cells("mlx_lm.server-tuned")
    assert mlx == cells("mlx_lm.server-default")
    one, two, four = (f"{x:g}" for x in rs.LEVELS_S)
    rates = [json.loads(p.read_text()) for b in ("tune", "b3")
             for p in (d.root / "full" / b).glob("*mlx_lm.server*/**/*.json")]  # fmt: skip
    share = span((r["full_length_fraction"] for r in rates), lambda x: f0(100 * x))
    tune = {e: d.res(f"tune/{e}") for e in run.SERVERS}
    slip = tune["slipstream"]
    first = slip["coarse"]["verdicts"][str(slip["rate"])]
    b3i, start = d.res("b3i/verdict"), rs.SearchConfig().start
    in_proc = b3i["search_ratio_slipstream_over_mlx_lm"]
    mlx_low = d.res("b3i/search-mlx_lm")["verdicts"][str(start)]["p99_ttft_s"]
    bad = fl.invalid_rates(d.root, "b3", "llama-server-tuned")
    http = d.derived["http_timing"]
    lag = http["send_lag_ms"]
    late = http["confirmation_from_schedule"]["slipstream-tuned"]
    rate = sustained["slipstream-tuned"][str(rs.HEADLINE_LEVEL_S)]["r_pass"]
    name = f"b3/search-slipstream-tuned/rate-{rate:g}"
    stored = json.loads((d.root / "full" / f"{name}.json").read_text())["summary"]
    assert http["verdicts_changed_from_schedule"] == []
    assert d.derived["prompt_counts"]["largest_difference"] == 0
    assert tune["mlx_lm.server"]["rate"] == slip["rate"] == start
    assert all(c["pooled"]["p99_ttft_s"] > rs.HEADLINE_LEVEL_S for c in conf.values())
    return [
        say("Every search starts at {r} req/s", r=start),
        say("gave the same verdict again in {n} confirmation runs of {m} requests each",
            n=S["reps"], m=L["confirm_requests"]),
        say("| Configuration | p99 TTFT {a} s | {b} s | {c} s | p99 TTFT when the {b} s pass rate was "
            "run again |", a=one, b=two, c=four),
        *(f"| {label} | " + " | ".join(cells(cfg)) + " |" for cfg, label in labels.items()),
        say("**No {b} s bracket is confirmed.** The last column is the p99 over the {n} requests of "
            "the confirmation runs. Each one is above {b} s, so the {b} s brackets are search "
            "results only. The {a} s and {c} s brackets had no confirmation runs at all.", a=one,
            b=two, c=four, n=conf["slipstream-tuned"]["pooled"]["requests"]),
        say("A rate counts only if at least {p}% of its requests", p=f0(100 * rs.MIN_VALID)),
        say("in every one of its runs, all at {r} req/s, and between {a}% and {b}% of the requests "
            "of a run finished. All {n} tuning configurations failed too", r=start, a=share[0],
            b=share[1], n=len(tune["mlx_lm.server"]["configs"])),
        say("passed: {r} req/s for llama-server. slipstream's default missed {b} s at the lowest "
            "rate (p99 {p} s at {s} req/s)", r=tune["llama-server"]["rate"], b=two,
            p=f2(first["p99_ttft_s"]), s=start),
        say("search rate over mlx-lm's is at least {lo} at {b} s, with no upper end because mlx-lm "
            "missed {b} s at the lowest rate (p99 {p} s), and {x} to {y} at {c} s.",
            lo=f2(in_proc[levels[1]][0]), b=two, p=f2(mlx_low), x=f2(in_proc[levels[2]][0]),
            y=f2(in_proc[levels[2]][1]), c=four),
        say("**llama-server, tuned** also has {n} invalid rates, {r} req/s and up, so its {c} s "
            "bracket has no upper end.", n=len(bad), r=f3(min(bad)), c=four),
        say("Over the {n} requests of the {m} valid HTTP runs the delay between the scheduled time "
            "and the send was {p50} ms at the median and {p99} ms at p99; {k} requests were more "
            "than {g} ms late, the latest {max} ms.", n=http["requests"], m=http["valid_runs"],
            p50=f2(lag["p50"]), p99=f2(lag["p99"]), k=lag["over_5ms"], g=LATE_MS,
            max=f0(lag["max"])),
        say("the p99 of slipstream's confirmation runs is {p} s as before",
            p=f2(late["p99_ttft_from_schedule_s"])),
        say("On the {n} requests that more than one engine answered",
            n=d.derived["prompt_counts"]["compared"]),
        say("the {w} warm-up requests. `results/quiet/derived.json` has it with the clock started "
            "at the first timed request: {new} instead of {old} output tokens per second for "
            "slipstream, tuned, at {r} req/s.", w=L["warm"],
            new=f1(d.derived["rates"][name]["output_token_throughput"]),
            old=f1(stored["output_token_throughput"]), r=f3(rate)),
    ]  # fmt: skip


def results_c2_c3(d: Data) -> list[str]:
    m, slip = memory(d), d.points["b3i/memory-slipstream"]
    sized = slip["result"]["right_sized"]
    peak = slip["result"]["generous"]["peak_live_blocks"]
    cfg = rs.tuned_config(d.res("tune/mlx_lm.server"))[0]
    top, short = B1["batches"][-1], run.b1_lens(2, "mixed", S)[1]
    held = {e: med(p["result"]["batches"][str(top)]["held_kv_bytes_peak"] / MIB
                   for n, p in d.bench("b1").items() if n.startswith(f"{e}-mixed"))
            for e in (US, MLX)}  # fmt: skip
    out = [
        say("The same {r} req/s schedule in process, prefix cache off. The peaks cover the whole run, "
            "{w} warm-up requests and {n} timed ones:", r=slip["result"]["rate"], w=L["warm"],
            n=slip["result"]["run"]["verdict"]["requests"]),
        *(row(label, *(f"{f1(m[e][k])} MiB" for e in ("ours", "theirs"))) for label, k in (
            ("needed: live tokens times KV bytes per token, peak", "needed"),
            ("held: live blocks, or the size of the batch cache arrays, peak", "held"),
            ("footprint: peak process memory minus memory after model load", "footprint_delta"))),
        say("{n} blocks, which is {x} times the peak need of a first run, with no preemption. The "
            "slipstream run also grew swap use by {mb} MB.", n=sized["pool_blocks"],
            x=f1(sized["pool_blocks"] / peak), mb=f0(slip["environment"]["swap_growth_mb"])),
        say("a prompt concurrency of {p}, a decode concurrency of {q} and a step of {s}",
            p=cfg["prompt_concurrency"], q=cfg["decode_concurrency"], s=cfg["prefill_step_size"]),
        say("at batch {b} with one {n}-token prompt and the rest at {k} (B1), slipstream holds {x} "
            "MiB and mlx-lm {y} MiB.", b=top, n=B1["long"], k=short, x=f0(held[US]),
            y=f0(held[MLX])),
        say("the same in every column, pull them toward {one}. `B8 T1024` is {b} sequences with {t} "
            "tokens of context.", one=1, b=len(S["b7m"]["shapes"]["B8 T1024"]),
            t=S["b7m"]["shapes"]["B8 T1024"][0]),
    ]  # fmt: skip

    def label(shape: str) -> str:
        """'B8 1x4096+7x256' as the documents write it: 'B8, 1x4096 + 7x256'."""
        return re.sub(r" (\d+x)", r", \1", shape).replace("+", " + ")

    ratios = {t: hl.kernel_ratios(d.points[f"b7/{t}"]) for t in ("bfloat16", "float16")}
    for shape in ratios["bfloat16"]:
        cells = [f2(ratios[t][shape][f"{v}_over_dense"]) for t in ratios
                 for v in ("kernel", "gather")]  # fmt: skip
        out.append(f"| {label(shape)} | " + " | ".join(cells) + " |")
    for shape in S["b7m"]["shapes"]:
        cells = []
        for e in (MLX, US, GATHER):
            steps = [p["result"]["shapes"][shape]["decode"] for n, p in d.bench("b7m").items()
                     if n.startswith(f"{e}-rep")]  # fmt: skip
            cells.append(f2(med(s["median_ms"] for s in steps)) if all(steps) else "not measured")
        out.append(f"| {label(shape)} | " + " | ".join(cells) + " |")
    over = span(d.over_budget("b7m/mlx_lm"), f2)
    return out + [
        say("Decode step inside the real model, ms, median of {n} runs, bf16:", n=S["reps"]),
        say("Since it also has the higher search rate at {s} s", s=f"{rs.HEADLINE_LEVEL_S:g}"),
        say("With {n} output tokens the first sequences finish while the last prompts are still "
            "being read, so only four steps produced a token for all {b}.", n=S["b7m"]["new"],
            b=len(S["b7m"]["shapes"]["B32 T512"])),
        say("The mlx-lm runs of B7m went over the memory budget ({a} to {b} GiB against {c})",
            a=over[0], b=over[1], c=f2(S["memory_limit"] / GIB)),
    ]  # fmt: skip


def results_b1_b2(d: Data) -> list[str]:
    short, n = run.b1_lens(2, "mixed", S)[1], S["reps"]
    frm, over = slower_from(d), span(d.over_budget("b1/mlx_lm-mixed"), f2)
    out = [
        say("Output tokens per second, closed loop, {k} new tokens per request, median of {n} runs.",
            k=B1["new"], n=n),
        say("none of its {n} prompts is one of theirs", n=2 * sum(B1["batches"])),
        say("Uniform prompts of {n} tokens:", n=B1["prompt"]),
        say("One prompt of {n} tokens, the rest at {k}:", n=B1["long"], k=short),
        row("Batch", *B1["batches"]),
        say("faster at every mixed batch size from {n} up.", n=frm["us_mixed"]),
        say("llama-server shows the highest throughput at every batch size from {m} up in both, on "
            "its own prompts. All {n} mixed mlx-lm runs went over the memory budget ({a} to {b} "
            "GiB against {c})", m=frm["llama"], n=len(d.over_budget("b1/mlx_lm-mixed")), a=over[0],
            b=over[1], c=f2(S["memory_limit"] / GIB)),
    ]  # fmt: skip
    names = {US: "slipstream, kernel", GATHER: "slipstream, gather", MLX: "mlx-lm, in process",
             LLAMA: "llama-server (HTTP, other prompts)"}  # fmt: skip
    for variant in ("uniform", "mixed"):
        for e, label in names.items():
            mark = " (over budget)" if d.over_budget(f"b1/{e}-{variant}") else ""
            out.append(row(label + mark, *d.speeds(e, variant)))

    b2, c = d.bench("b2"), S["b2"]
    state = {"idle": "idle", "under_load": f"{c['load_seqs']} decoding"}

    def ttft(engine: str, key: str, conf: str) -> list[float]:
        return [med(p["result"][key][conf][str(k)]["ttft_s"] for q, p in b2.items()
                    if q.startswith(engine)) for k in c["lens"]]  # fmt: skip

    default = run.DEFAULTS["slipstream"]["prefill_tokens"]
    out.append("| Engine | State | " + " | ".join(f"{k} tokens" for k in c["lens"]) + " |")
    for key, chunks in (("idle", [default]), ("under_load", c["prefill_sweep"])):
        for k in chunks:
            note = " (default)" if k == default else ""
            out.append(f"| slipstream, {k}-token chunks{note} | {state[key]} | "
                       + " | ".join(map(f3, ttft("slipstream", key, f"prefill_tokens_{k}")))
                       + " |")  # fmt: skip
        out.append(f"| mlx-lm | {state[key]} | "
                   + " | ".join(map(f3, ttft("mlx_lm", key, "default"))) + " |")  # fmt: skip
    small = c["prefill_sweep"][0]
    lens = c["lens"]
    slow = [k for k, a, b in zip(lens, ttft("slipstream", "under_load", f"prefill_tokens_{small}"),
                                 ttft("mlx_lm", "under_load", "default"), strict=True)
            if round(a, 3) > round(b, 3)]  # fmt: skip
    assert slow == lens[lens.index(slow[0]):]

    def batch(engine: str, shape: str) -> str:
        return f3(med(p["result"]["ragged"][shape]["batch_s"] for q, p in b2.items()
                      if q.startswith(engine)))  # fmt: skip

    (s1, l1), (s2, l2) = c["ragged"].items()
    return out + [
        say("Seconds, median of {n}, by length of the new prompt:", n=n),
        say("with {k}-token chunks slipstream is slower than mlx-lm from {t} tokens up. B2 does not "
            "record what a larger chunk does to the gaps between the tokens of the {q} running "
            "sequences.", k=small, t=slow[0], q=c["load_seqs"]),
        say("For {n} prompts submitted together, all first tokens are out after {a} s against {b} s "
            "for mlx-lm (one prompt of {p} tokens and seven of {k}), and {x} s against {y} s (one of "
            "{q}).", n=len(l1), a=batch("slipstream", s1), b=batch("mlx_lm", s1), p=l1[0], k=l1[1],
            x=batch("slipstream", s2), y=batch("mlx_lm", s2), q=l2[0]),
        say("which read up to {n} prompts together, padded to the longest. A prompt concurrency of "
            "{one} avoids the padding", n=run.DEFAULTS["mlx_lm.server"]["prompt_concurrency"],
            one=1),
    ]  # fmt: skip


def results_b4_b5(d: Data) -> list[str]:
    c, out = S["b4"], []
    for trace in c["traces"]:
        for arm in ("on", "off"):
            r = d.res(f"b4/{trace}")["on_off"][f"cache_{arm}"]
            out.append(f"| {trace} | {arm} | {pct(r['hit_ratio'])} | {r['totals']['computed_tokens']}"
                       f" | {f1(r['ttft_s']['p50'])} s | {f1(r['ttft_s']['p99'])} s |")  # fmt: skip
    sweep = {t: {(r["evict"], r["cache_blocks"]): r for r in d.res(f"b4/{t}")["sweep"]}
             for t in c["traces"]}  # fmt: skip
    conv, tool = sweep["conversation"], sweep["toolagent"]
    assert pct(tool["lru", 1024]["hit_ratio"]) == pct(tool["lru", None]["hit_ratio"])
    [flat] = {pct(r["hit_ratio"]) for (evict, _), r in conv.items() if evict == "lru"}
    small, large = c["cache_blocks"][0], c["cache_blocks"][2]
    out += [
        say("First {n} calls of each", n=c["calls"]),
        say("lengths divided by {k}, one run per arm", k=c["scale"]),
        say("With one call in flight the p50 is {a} s on conversation and {b} s on toolagent (lru, "
            "whole pool). On toolagent, {s} cached blocks give a hit ratio of {x} with lru and {y} "
            "with fifo; {t} blocks with lru reach {z}, the same as the whole pool. On conversation "
            "the cache size does not matter with lru ({f} at every size).",
            a=f2(conv["lru", None]["ttft_s"]["p50"]), b=f2(tool["lru", None]["ttft_s"]["p50"]),
            s=small, x=pct(tool["lru", small]["hit_ratio"]), y=pct(tool["fifo", small]["hit_ratio"]),
            t=large, z=pct(tool["lru", large]["hit_ratio"]), f=flat),
    ]  # fmt: skip

    b5, best = S["b5"], best_speedups(d)
    batches = b5["batches"]
    labels = {"P2": "SmolLM2-135M drafting for SmolLM2-1.7B", "P3": "Qwen3-0.6B drafting for Qwen3-1.7B"}
    out.append(f"| Pair | Temperature | {batches[0]} sequence | "
               + " | ".join(map(str, batches[1:])) + " |")  # fmt: skip
    for pair, label in labels.items():
        for t in b5["temps"]:
            out.append(f"| {'the same' if t else label} | {t:g} | "
                       + " | ".join(f2(best[pair, t][b]) for b in batches) + " |")  # fmt: skip

    def helps(pair: str, temps: list[float]) -> list[int]:
        return [b for b in batches[1:] if all(best[pair, t][b] > 1 for t in temps)]

    def plain(pair: str, b: int) -> str:
        return f1(med(r["tokens_per_s"] for n, p in d.bench("b5").items() if n.startswith(pair)
                      for r in p["result"]["rows"]
                      if r["k"] is None and r["batch"] == b and r["temperature"] == 0))

    both, cold = helps("P3", b5["temps"]), helps("P3", [0.0])
    smol = helps("P2", b5["temps"])
    lose = [b for b in batches if all(x[b] < 1 for x in best.values())]
    assert smol == batches[1:4] and len(both) == 1 and len(cold) == 2 and lose == batches[-1:]
    return out + [
        say("without a draft, median of {n}, best of K = {a}, {b} and {c}:", n=S["reps"],
            a=b5["ks"][0], b=b5["ks"][1], c=b5["ks"][2]),
        say("speculation helps the SmolLM2 pair from {a} to {b} sequences and the Qwen3 pair at {c} "
            "(at temperature {t} also at {e}). With {one} sequence the best is {x}. At {z} sequences "
            "every configuration loses.", a=smol[0], b=smol[-1], c=both[0], t=0, e=cold[1],
            one=batches[0], x=f2(max(x[1] for x in best.values())), z=lose[0]),
        say("Part of the peak at {b} is a slow baseline. Without a draft, {b} sequences produce no "
            "more tokens per second in total than {a} ({w} against {x} for SmolLM2-1.7B, {y} against "
            "{z} for Qwen3-1.7B, greedy).", a=batches[0], b=batches[1], w=plain("P2", 2),
            x=plain("P2", 1), y=plain("P3", 2), z=plain("P3", 1)),
        say("Acceptance rates are equal in all {n} repetitions", n=S["reps"]),
    ]  # fmt: skip


def results_b6(d: Data) -> list[str]:
    b6 = d.bench("b6")
    ref = table_ablation.default_spread(b6)[S["model"], True]
    tok, p99 = (span(ref[k], fmt) for k, fmt in (("tokens_per_s", f1), ("p99_ttft_s", f2)))

    def runs(switch: str, arm: str, key: str = "tokens_per_s") -> list[float]:
        return [r[key] for r in b6[switch]["result"]["runs"][arm]]

    first = {s: next(iter(p["result"]["runs"])) for s, p in b6.items()}
    ref_p99 = [x for s in b6 if s not in ("paged", "speculation")
               for x in runs(s, first[s], "p99_ttft_s")]  # fmt: skip
    assert len(ref_p99) == ref["runs"]
    loops = [s for s in b6 if s != "paged"]
    assert all(runs(s, first[s])[0] > runs(s, first[s])[-1] for s in loops)
    assert sorted({s for s in loops if s != "speculation"},
                  key=lambda s: min(runs(s, first[s])))[:2] == ["weights", "block_size"]
    seen = {p["point"]: p for p in d.conditions["secondary_points"]}
    gather, kernel = runs("attn_mode", "gather"), runs("attn_mode", "kernel")
    limit = f"{rs.HEADLINE_LEVEL_S:g}"
    spec_off = runs("speculation", first["speculation"], "p99_ttft_s")
    return [
        say("which reads prompts in {a}-token chunks where the engine's default is {b}. So on "
            "Qwen3-0.6B the table holds {n} runs of one configuration: {t0} to {t1} output tokens "
            "per second and a p99 TTFT of {p0} to {p1} s. With {r} runs per arm",
            a=b6["attn_mode"]["engine_config"]["prefill_tokens"],
            b=run.DEFAULTS["slipstream"]["prefill_tokens"], n=ref["runs"], t0=tok[0], t1=tok[1],
            p0=p99[0], p1=p99[1], r=S["b6"]["reps"]),
        say("Gather instead of the kernel costs throughput: {a} and {b} against {c} and {e} tok/s.",
            a=f1(gather[0]), b=f1(gather[1]), c=f1(kernel[0]), e=f1(kernel[1])),
        say("a bare loop over a contiguous cache reaches {a} tok/s and the engine {b}.",
            a=f1(med(runs("paged", "contiguous"))), b=f1(med(runs("paged", "paged")))),
        say("Speculation at K = {k} lowers a batch of {b} on Qwen3-1.7B from {x} to {y} tok/s.",
            k=S["b6"]["spec_k"], b=len(S["b6"]["batch"]), x=f1(med(runs("speculation", "off"))),
            y=f1(med(runs("speculation", "on")))),
        say("The open loop runs at {r} req/s, a search result that was never confirmed; {m} of the "
            "{n} reference runs miss {s} s there.", r=f3(b6["attn_mode"]["result"]["rate"]),
            m=sum(x > rs.HEADLINE_LEVEL_S for x in ref_p99), n=ref["runs"], s=limit),
        say("That rate overloads Qwen3-1.7B (p99 {p} s without a draft)", p=f0(med(spec_off))),
        say("the display was on for {a} of the {b} minutes of `block_size` and {c} of the {e} minutes "
            "of `weights`.", a=seen["b6/block_size"]["display_on_min"],
            b=seen["b6/block_size"]["point_min"], c=seen["b6/weights"]["display_on_min"],
            e=seen["b6/weights"]["point_min"]),
        say("In all {n} switches with an open loop", n=len(loops)),
    ]  # fmt: skip


def results_rest(d: Data) -> list[str]:
    c3, m = paging(d), memory(d)
    static = d.points["b1/slipstream-kernel-mixed-rep0"]["environment"]["static"]
    ram = f0(static["ram_bytes"] / GIB)
    level = f"{rs.HEADLINE_LEVEL_S:g}"
    uni, mix = span(c3["uniform"], f2), [f2(x) for x in c3["mixed"]]
    over = d.over_budget()
    own = max(p["memory"]["max_process_bytes"] or 0 for n, p in d.points.items()
              if MLX not in n and "llama" not in n) / GIB  # fmt: skip
    swap = sum((p["environment"].get("swap_growth_mb") or 0) > 0 for p in d.points.values())
    loads = [p["quiet_gate"]["load_at_start"] for p in d.points.values()]
    lag = d.derived["http_timing"]["send_lag_ms"]
    return [
        say("Apple M2, {ram} GB of memory, macOS {os}, [MLX](https://github.com/ml-explore/mlx) "
            "{mlx}, [mlx-lm](https://github.com/ml-explore/mlx-lm) {lm}.", ram=ram,
            os=static["macos"], mlx=static["mlx"], lm=static["mlx_lm"]),
        say("| C1, request rate at p99 time to first token (TTFT) of {s} s, against the tuned mlx-lm "
            "server | at least {x}x | no valid mlx-lm server run, and no engine's {s} s rate "
            "survived confirmation | not established |", s=level, x=hl.C1_MIN),
        say("| C2, KV memory against mlx-lm | at least {t}x less | {a} MiB against {b} MiB, ratio {r} "
            "| fails |", t=f"{hl.C2_MIN:g}", a=f0(m["ours"]["footprint_delta"]),
            b=f0(m["theirs"]["footprint_delta"]), r=f2(m["ratio"])),
        say("| line at {k}x on uniform batches of {n} or more | {a}x to {b}x on uniform batches of "
            "{n} or more; {c}x and {e}x on the two mixed batches | above the line |", k=hl.K3_MAX,
            n=hl.K3_MIN_BATCH, a=uni[0], b=uni[1], c=mix[0], e=mix[1]),
        say("logits of this size are spaced {x} apart", x=2.0 ** (4 - 7)),  # bf16 in [16, 32)
        say("had {p} tests passed, {q} failed and {s} skipped.", p=d.suite["passed"],
            q=d.suite["failed"], s=d.suite["skipped"]),
        say("The runner's limit is {a} GB ({b} GiB) per process, a budget chosen before the pass for "
            "a {ram} GB machine. A point above it is flagged; nothing is stopped, dropped or rerun. "
            "{n} points crossed it, at {lo} to {hi} GiB", a=f0(S["memory_limit"] / 1e9),
            b=f2(S["memory_limit"] / GIB), ram=ram, n=len(over), lo=f2(min(over)),
            hi=f2(max(over))),
        say("No slipstream point did (largest {a} GiB). Swap use grew during {b} of the {n} points.",
            a=f2(own), b=swap, n=len(d.points)),
        say("later than the {g} ms gate allows, by less than another {g} ms.", g=LATE_MS),
        say("the latest request was sent {x} ms after its time", x=f0(lag["max"])),
        say("The gate was first set at a {m}-minute load average of {a}, which the idle machine never "
            "reached. It was raised to {b} before any quiet point was measured. {k} of the {n} "
            "points started above {a}.", m=LOAD_MINUTES, a=FIRST_LOAD_LINE, b=run.QUIET_MAX_LOAD,
            k=sum(x > FIRST_LOAD_LINE for x in loads), n=len(loads)),
    ]  # fmt: skip


def claims(results: Path) -> dict[str, list[str]]:
    """{document: texts that must be in it}."""
    d = Data(results)
    parts = (results_rest, results_c1, results_c2_c3, results_b1_b2, results_b4_b5, results_b6)
    return {"README.md": readme(d), "docs/RESULTS.md": [t for part in parts for t in part(d)]}
