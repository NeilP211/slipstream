"""Print claims C1, C2 and C3 and the state of kill criteria K1 to K4 from the result JSON alone.

    uv run python bench/figures/headline.py --results results/provisional

Inputs: b3/verdict.json and the b3 search points (C1, K1), b3i/verdict.json and
b3i/memory-slipstream.json (C1 cross-check, C2, K2), b7 and b7m points (C3, K3), and
checkpoint.json at the top of the results folder (K4). The rules are those fixed in the spec
before any measurement: C1 needs the conservative end of the ratio interval against tuned
mlx-lm to reach 1.2; if the HTTP and in-process intervals do not overlap the lower one is used;
the headline SLO is p99 TTFT 2 s unless no engine meets it at the lowest searched rate, then 4 s.
The HTTP ratio exists only between two confirmed brackets (ratesearch.bracket_state): every run
valid, and both ends of each bracket with the same verdict when they were run again. Without it,
or without the in-process check, C1 is not established.

For `results/quiet` one line on the follow-up of docs/FOLLOWUP.md comes after C1. It is read from
results/followup/summary.json and changes nothing here; bench/followup_report.py prints the rest.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import fig_throughput
import figlib as fl
import ratesearch as rs

C1_MIN = 1.2
C2_MIN = 2.0
K3_MAX = 1.5
K3_MIN_BATCH = 8
K4_DECODE_MAX = 1.3
SLIP, MLX = "slipstream-tuned", "mlx_lm.server-tuned"
QUIET, FOLLOWUP = fl.ROOT / "results" / "quiet", fl.ROOT / "results" / "followup"
GATHER = "slipstream-gather-tuned"


def _lvl(level: float) -> str:
    return str(float(level))


def _iv(iv) -> str:
    if not iv:
        return "[n/a, n/a]"
    return f"[{fl.fmt(iv[0])}, {fl.fmt(iv[1])}]"


def _br(b: dict | None) -> str:
    if not b:
        return "not run"
    rp = fl.fmt(b.get("r_pass"), 3) if b.get("r_pass") is not None else "none"
    rf = fl.fmt(b.get("r_fail"), 3) if b.get("r_fail") is not None else "none"
    return f"[{rp}, {rf}) req/s"


def headline_level(sustained: dict) -> tuple[float, str]:
    """2 s unless no engine configuration has an r_pass at 2 s, then 4 s."""
    if any((cfg.get(_lvl(2.0)) or {}).get("r_pass") is not None for cfg in sustained.values()):
        return 2.0, "p99 TTFT 2 s (the fixed headline level)"
    return 4.0, "p99 TTFT 4 s (no engine met 2 s at the lowest searched rate)"


def pick_c1_interval(http, inproc) -> tuple[list | None, str]:
    """The HTTP interval if the in-process one overlaps it, the lower of the two if not, and
    none if either is missing."""
    ov = rs.overlap(http, inproc)
    if ov is None:
        return None, "one of the two intervals is missing"
    if ov is False:
        return min(http, inproc, key=lambda iv: iv[0]), ("the intervals do not overlap, so the "
                                                         "lower one is used")  # fmt: skip
    return http, "the intervals overlap; HTTP (B3) is used"


def c1_verdict(iv, problems: list[str]) -> tuple[bool, str]:
    if problems or not iv or iv[0] is None:
        return False, "not established: " + ("; ".join(problems) or "no lower end")
    if iv[0] >= C1_MIN:
        return True, f"holds: lower end {fl.fmt(iv[0])} >= {C1_MIN}"
    return False, f"fails: lower end {fl.fmt(iv[0])} < {C1_MIN}"


def kernel_ratios(b7_point: dict) -> dict[str, dict]:
    """Shape name -> attention path ratios of medians (kernel, gather, hybrid over dense)."""
    return {d["name"]: d.get("attention_only_ratio_of_medians", {})
            for d in b7_point["result"]["decode"]}  # fmt: skip


def uniform_b8_plus(name: str) -> bool:
    """'B8 T1024' and 'B32 T512' are uniform batches of 8 or more; ragged shapes ('B8
    1x4096+7x256') and batch 1 are not."""
    m = re.fullmatch(r"B(\d+) T\d+", name)
    return bool(m) and int(m.group(1)) >= K3_MIN_BATCH


def k3_state(ratios: dict[str, dict], pool_dtype: str) -> tuple[str, str]:
    sel = {n: r.get("kernel_over_dense") for n, r in ratios.items() if uniform_b8_plus(n)}
    sel = {n: v for n, v in sel.items() if v is not None}
    if not sel:
        return "undetermined", f"no uniform batch of 8 or more in the {pool_dtype} B7 results"
    worst = max(sel, key=sel.get)
    detail = ", ".join(f"{n} {fl.fmt(v)}" for n, v in sel.items())
    if sel[worst] > K3_MAX:
        return "fires", f"kernel / dense in {pool_dtype}: {detail} (above {K3_MAX} at {worst})"
    return "does not fire", f"kernel / dense in {pool_dtype}: {detail} (all at most {K3_MAX})"


def k4_state(checkpoint: dict | None) -> tuple[str, str]:
    if not checkpoint or "k4" not in checkpoint:
        return "undetermined", ("no checkpoint.json here; K4 was an early warning, judged on the "
                                "development run: use --results results/provisional")  # fmt: skip
    k = checkpoint["k4"]
    detail = (f"{k['decode_shape']} decode step ratio {fl.fmt(k['decode_ratio'])} (limit "
              f"{K4_DECODE_MAX}); {k['ttft_shape']} batch TTFT slipstream "
              f"{fl.fmt(k['ttft_s_slipstream'])} s against mlx-lm default "
              f"{fl.fmt(k['ttft_s_mlx_lm'])} s")  # fmt: skip
    trips = k["decode_ratio"] > K4_DECODE_MAX or not k["ttft_s_slipstream"] < k["ttft_s_mlx_lm"]
    return ("fires" if trips else "does not fire"), detail


def _load(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def c1(results: Path, b3: dict[str, dict], b3i: dict[str, dict]) -> dict:
    """C1 from the B3 and B3i points: the ratio interval that counts (None unless both brackets
    are valid and confirmed), whether the claim holds, the reason, and the report lines."""
    v3 = (b3.get("verdict") or {}).get("result", {})
    sustained = v3.get("sustained", {})
    level, level_note = headline_level(sustained) if sustained else (2.0, "p99 TTFT 2 s")
    L = _lvl(level)
    v3i = (b3i.get("verdict") or {}).get("result", {})
    ours, base = ((sustained.get(c) or {}).get(L) or {} for c in (SLIP, MLX))
    problems = []
    for name, b in ((MLX, base), (SLIP, ours)):
        state, why = rs.bracket_state(b, fl.invalid_rates(results, "b3", name))
        if state != "confirmed":
            problems.append(f"{name} {state}: {why}")
    http = None if problems else rs.ratio_interval(ours, base)
    if http and base.get("r_fail") is None:
        problems.append(f"{MLX} passed at every searched rate, so the lower end is unknown")
    brackets_i = v3i.get("brackets") or {}
    ratios_i = {lv: rs.ratio_interval(brackets_i["slipstream"][lv], b)
                for lv, b in (brackets_i.get("mlx_lm") or {}).items()}  # fmt: skip
    bad_i = [e for e in brackets_i
             if rs.bracket_state(brackets_i[e].get(L),
                                 fl.invalid_rates(results, "b3i", e))[0] == "invalid"]  # fmt: skip
    inproc = None if bad_i else ratios_i.get(L)
    if not inproc or inproc[0] is None:
        problems.append("no valid in-process check (B3i)")
    iv, pick_note = pick_c1_interval(http, inproc)
    c1_ok, c1_note = c1_verdict(iv, problems)
    out = [f"SLO level: {level_note}",
           f"C1 rate: {SLIP} {_br(ours)}, {MLX} {_br(base)} (search brackets); ratio HTTP "
           f"{_iv(http) if http else 'none'}, in process {_iv(inproc)} (a search result, not "
           f"confirmed); {pick_note}",
           f"C1 verdict: {c1_note} (needs >= {C1_MIN})"]  # fmt: skip
    if ratios_i:
        out.append("C1 cross-check, in-process ratio per level (search brackets, no confirmation "
                   "runs): " + ", ".join(f"{lv} s {_iv(r)}" for lv, r in ratios_i.items()))
    for name, t in fl.load_points(results, "tune").items():
        cfgs = t["result"]["configs"]
        if not any(c["valid"] for c in cfgs):
            out.append(f"C1 caveat: tune/{name}: all {len(cfgs)} configurations were invalid, so "
                       f"its tuned configuration is only the first of the grid")  # fmt: skip
    return {"level_s": level, "sustained": sustained, "interval": iv, "http": http,
            "in_process": inproc, "ok": c1_ok, "note": c1_note, "lines": out}  # fmt: skip


def followup_line(summary: dict) -> str:
    """The outcome of the follow-up of C1, to stand next to the registered one."""
    c1 = summary["c1"]
    return (f"Follow-up, not part of the registered study, with --prompt-cache-size 0 on "
            f"mlx_lm.server: C1 {c1['outcome']} ({c1['note']}); see docs/FOLLOWUP.md")  # fmt: skip


def report(results: Path) -> list[str]:
    b3 = fl.load_points(results, "b3")
    b3i = fl.load_points(results, "b3i")
    b7 = fl.load_points(results, "b7")
    b7m = fl.load_points(results, "b7m")
    b1 = fl.load_points(results, "b1")
    checkpoint = _load(results / "checkpoint.json")
    used = [*b3.values(), *b3i.values(), *b7.values(), *b7m.values()]
    out = [f"results: {results} ({fl.size_dir(results).name})",
           "status: " + ("PROVISIONAL (not final numbers)" if fl.provisional(used) else
                         "final (every input point has provisional false)")]  # fmt: skip
    if results.resolve() == FOLLOWUP:
        out.append("status: follow-up, not part of the registered study")

    # C1 rate
    rate = c1(results, b3, b3i)
    c1_ok, c1_note, sustained, level = (rate[k] for k in ("ok", "note", "sustained", "level_s"))
    L = _lvl(level)
    out += rate["lines"]
    if results.resolve() == QUIET and (summary := _load(FOLLOWUP / "summary.json")):
        out.append(followup_line(summary))
    v3i = (b3i.get("verdict") or {}).get("result", {})

    # C2 memory
    mem = v3i.get("memory", {})
    ratio = v3i.get("footprint_ratio_mlx_lm_over_slipstream")
    ms = (b3i.get("memory-slipstream") or {}).get("result", {})
    sized = ms.get("right_sized", {})
    if mem.get("slipstream") and mem.get("mlx_lm"):
        s, m = mem["slipstream"], mem["mlx_lm"]
        mib = 2.0**20
        out.append(
            f"C2 memory (B3i at {fl.fmt(ms.get('rate'))} req/s, prefix cache off): footprint "
            f"delta slipstream {fl.fmt(s['footprint_delta_bytes'] / mib, 1)} MiB (pool "
            f"{sized.get('pool_blocks')} blocks, {sized.get('rule')}; zero preemptions "
            f"{sized.get('zero_preemptions')}, same verdict {sized.get('same_verdict')}), mlx-lm "
            f"{fl.fmt(m['footprint_delta_bytes'] / mib, 1)} MiB, ratio {fl.fmt(ratio)}; held "
            f"{fl.fmt(s['held_bytes'] / mib, 1)} against {fl.fmt(m['held_bytes'] / mib, 1)} MiB; "
            f"needed {fl.fmt(s['needed_bytes'] / mib, 1)} against "
            f"{fl.fmt(m['needed_bytes'] / mib, 1)} MiB")  # fmt: skip
        c2_ok = ratio is not None and ratio >= C2_MIN and sized.get("ok") is True
        why2 = ("holds" if c2_ok else "fails") + f": ratio {fl.fmt(ratio)} (needs >= {C2_MIN})"
        if sized.get("ok") is not True:
            why2 += "; the right-sized pool check did not pass"
        out.append(f"C2 verdict: {why2}")
    else:
        c2_ok = None
        out.append("C2 memory: no B3i memory result")

    # C3 cost of paging
    slip_points = [p for n, p in [*b7m.items(), *b1.items()] if n.startswith("slipstream")]
    pool_dtype = next((p["pool_dtype"] for p in slip_points if p.get("pool_dtype")), "bfloat16")
    for dtype, pt in sorted(b7.items()):
        rr = kernel_ratios(pt)
        parts = [f"{n} kernel {fl.fmt(r.get('kernel_over_dense'))}, gather "
                 f"{fl.fmt(r.get('gather_over_dense'))}" for n, r in rr.items()]  # fmt: skip
        out.append(f"C3 B7 attention path (K and V projection, cache write, read) over dense, "
                   f"{dtype}: " + "; ".join(parts))  # fmt: skip
    if b7m:
        shapes = next(iter(b7m.values()))["result"]["shapes"]
        for shape in shapes:
            cells = []
            for name in sorted(b7m):
                # None when too few steps emitted a token for the whole batch: slipstream on B32
                # T512 has 4 of them, so 3 gaps, and the first 4 gaps are dropped as warm-up
                d = b7m[name]["result"]["shapes"].get(shape, {}).get("decode") or {}
                cells.append(f"{b7m[name]['result']['engine']} {fl.fmt(d.get('median_ms'))}")
            out.append(f"C3 B7m decode step ms, {shape}: " + ", ".join(cells))
    if not b7 and not b7m:
        out.append("C3: no B7 or B7m results")

    # B1, no claim rests on it
    over = {p["result"]["engine"] for p in b1.values()
            if p["result"]["variant"] == "mixed"
            and (p.get("memory") or {}).get("under_limit") is False}  # fmt: skip
    for variant, engines in fig_throughput.data(results)[0].items():
        for e, series in sorted(engines.items()):
            flag = " (over the memory limit)" if variant == "mixed" and e in over else ""
            other = f" ({fl.llama_note(b1)})" if e == "llama-server" else ""
            out.append(f"B1 {variant}, output tokens per second by batch size, {e}{other}{flag}: "
                       + ", ".join(f"{b}: {fl.fmt(x, 1)}" for b, x in series))

    # Kill criteria
    if not sustained:
        k1 = ("undetermined", "no B3 verdict")
    else:
        k1 = ("does not fire", c1_note) if c1_ok else ("fires", c1_note)
    if c2_ok is None:
        k2 = ("undetermined", "no B3i memory result")
    else:
        k2 = ("does not fire" if c2_ok else "fires", f"footprint ratio {fl.fmt(ratio)}")
    k3 = (k3_state(kernel_ratios(b7[pool_dtype]), pool_dtype) if pool_dtype in b7
          else ("undetermined", f"no B7 results in the pool dtype {pool_dtype}"))  # fmt: skip
    k3_rule = (f"; attn_mode by B3 r_pass at {level:g} s: kernel "
               f"{_br((sustained.get(SLIP) or {}).get(L))}, gather "
               f"{_br((sustained.get(GATHER) or {}).get(L))}")  # fmt: skip
    k4 = k4_state(checkpoint)
    out += [f"K1 {k1[0]}: {k1[1]}",
            f"K2 {k2[0]}: {k2[1]}",
            f"K3 {k3[0]}: {k3[1]}{k3_rule if k3[0] == 'fires' else ''}"
            + ("" if not fl.provisional(b7.values()) else " (K3 is judged on the quiet pass)"),
            f"K4 {k4[0]}: {k4[1]}"]  # fmt: skip
    out += [f"flag {line}" for line in fl.run_flags(fl.all_points(results))]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=fl.ROOT / "results" / "quiet")
    a = ap.parse_args()
    for line in report(a.results):
        print(line)


if __name__ == "__main__":
    main()
