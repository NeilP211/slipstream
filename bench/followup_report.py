"""Report of the follow-up pass (docs/FOLLOWUP.md), next to the registered results.

    uv run python bench/followup_report.py --power-log     # once, soon after the pass
    uv run python bench/followup_report.py

The first form also saves the lid, sleep, display and power source entries of macOS's log for the
time of the pass (the log goes back about a week) as `power_events.txt`. Both write `summary.json`
next to it and print the same content. Nothing is measured and no registered file is changed. C1 is
computed by the code that judged the registered pass (`c1` in figures/headline.py);
`outcome` only names its result as the design does.
"""

from __future__ import annotations

import argparse
import math
import re
import statistics
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench", ROOT / "bench" / "figures"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import conditions as cond  # noqa: E402
import figlib as fl  # noqa: E402
import followup as fu  # noqa: E402
import headline as hl  # noqa: E402
import ratesearch as rs  # noqa: E402

REGISTERED = ROOT / "results" / "quiet"
STAMP = r"\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [-+]\d{4}"


# C1
def outcome(c1: dict) -> str:
    """The word docs/FOLLOWUP.md gives to a result of the C1 code."""
    iv = c1["interval"]
    if c1["ok"]:
        return "established"
    if iv and iv[1] is not None and iv[1] < hl.C1_MIN:
        return "refuted"
    return "not established"


def rates(root: Path, cfg: str, reps: Sequence[int]) -> list[dict]:
    """Every rate one configuration ran at: the pooled verdict of its runs and each run alone."""
    runs: dict[float, list[dict]] = {}
    for rep in reps:
        for d in fl.load_rates(root, "b3", f"confirm-{cfg}-rep{rep}"):
            runs.setdefault(d["rate"], []).append(d)
    out = []
    for rate, docs in sorted(runs.items()):
        c = rs.confirm_rate([d["records"] for d in docs])
        ttft = [r["ttft_s"] if r["ok"] else math.inf for d in docs for r in d["records"]]
        ci = fl.bootstrap_ci(ttft, 99)
        out.append({"rate": rate, "runs": len(docs), "passes_2s": rs.passes_at(c, fu.LEVEL),
                    "p99_ttft_s": c["pooled"]["p99_ttft_s"],
                    "requests": len(ttft), "over_2s": sum(x > fu.LEVEL for x in ttft),
                    "p99_ttft_ci95_s": [None if math.isinf(x) else x for x in ci],
                    "p99_ttft_alone_s": [d["verdict"]["p99_ttft_s"] for d in docs],
                    "mean_tpot_s": c["pooled"]["mean_tpot_s"],
                    "valid": [d["valid"] for d in docs],
                    "full_length_fraction": [d["full_length_fraction"] for d in docs]})  # fmt: skip
    return out


# B7 and B7m
def b7_rows(registered: dict[str, dict], runs: dict[str, dict]) -> list[dict]:
    """The attention path over dense: the registered lid-closed run against the lid-open runs."""
    rows = []
    for dtype, reg in sorted(registered.items()):
        now = [hl.kernel_ratios(p) for p in runs.values() if p["params"]["dtype"] == dtype]
        for shape, paths in hl.kernel_ratios(reg).items():
            for path in ("kernel", "gather"):
                key = f"{path}_over_dense"
                was, xs = paths[key], [r[shape][key] for r in now if shape in r]
                if not xs:
                    continue
                row = {"dtype": dtype, "shape": shape, "path": path, "lid_closed": was,
                       "lid_open": xs, "lid_open_median": statistics.median(xs),
                       "closed_inside_open_range": min(xs) <= was <= max(xs)}  # fmt: skip
                if path == "kernel" and dtype == "bfloat16" and hl.uniform_b8_plus(shape):
                    row["above_1.5"] = {"lid_closed": was > hl.K3_MAX,
                                        "lid_open_median": row["lid_open_median"] > hl.K3_MAX}
                rows.append(row)
    return rows


def b7m_rows(registered: dict[str, dict], runs: dict[str, dict]) -> list[dict]:
    """Decode step in the real model, ms: three lid-closed runs against the lid-open runs."""

    def steps(points: dict[str, dict], engine: str, shape: str) -> list[float]:
        ds = [(p["result"]["shapes"].get(shape) or {}).get("decode") for p in points.values()
              if p["result"]["engine"] == engine]  # fmt: skip
        return [d["median_ms"] for d in ds if d]

    rows = []
    engines = dict.fromkeys(p["result"]["engine"] for p in runs.values())
    shapes = dict.fromkeys(s for p in runs.values() for s in p["result"]["shapes"])
    for shape in shapes:
        for e in engines:
            a, b = steps(registered, e, shape), steps(runs, e, shape)
            if a and b:
                rows.append({"shape": shape, "engine": e, "lid_closed_ms": a, "lid_open_ms": b,
                             "open_over_closed": statistics.median(b) / statistics.median(a),
                             "ranges_overlap": min(a) <= max(b) and min(b) <= max(a)})  # fmt: skip
    return rows


# conditions
def power_events(log: str, start: float, end: float) -> list[str]:
    """The lines of `pmset -g log` between two times that say something about sleep, the lid or the
    display, and a line `Source AC|BATT` at the start and at every change of the power source."""
    out, source = [], None
    for raw in log.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        event = cond.parse_events(line)
        if not event or not start <= event[0][0] <= end or " Wake Requests " in line:
            continue
        stamp = re.match(STAMP, line)
        if event[0][1] in ("Sleep", "Wake", "DarkWake") or "Display is turned" in line:
            out.append(line)
        using = re.search(r"Using (AC|Batt)", line, re.IGNORECASE)
        if using and using[1].upper() != source:
            source = using[1].upper()
            out.append(f"{stamp[0]} Source {source}")
    return out


def conditions(points: dict[str, dict], events: list[cond.Event]) -> dict:
    """What the Mac did during the pass. The log's lid spans are cut at the end of the pass, and
    the lid state read at the start and end of each point is counted next to them."""
    spans = {n: cond.window(p) for n, p in points.items()}
    start, end = min(a for a, _ in spans.values()), max(b for _, b in spans.values())
    past = [e for e in events if e[0] <= end]
    lid = cond.lid_closed_spans([*past, (end, "Wake", "")])
    shown = [e for e in past if "Display is turned" in e[2]]
    if shown and "turned off" in shown[0][2]:  # it was on when the log starts
        shown.insert(0, (start, "", "turned on"))
    display = cond.display_on_spans([*shown, (end, "", "turned off")])
    read = {n: [p["environment"][k].get("lid_closed") for k in ("start", "end")]
            for n, p in points.items()}  # fmt: skip
    env = [p["environment"][k] for p in points.values() for k in ("start", "end")]
    gates = [p["quiet_gate"] or {} for p in points.values()]
    return {
        "start": cond.clock(start), "end": cond.clock(end),
        "wall_h": round((end - start) / 3600, 2), "points": len(points),
        "waited_min": round(sum(g.get("waited_s", 0) for g in gates) / 60, 1),
        "points_that_waited": sum(g.get("waited_s", 0) > 0 for g in gates),
        "load_at_start_max": max((g["load_at_start"] for g in gates if g), default=None),
        "load_at_end_max": max(p["environment"]["end"]["loadavg"][0] for p in points.values()),
        "lid_closed_s": round(cond.overlap(lid, start, end)),
        "lid_closed_points": [n for n, (a, b) in spans.items()
                              if cond.overlap(lid, a, b) > 0 or True in read[n]],
        "lid_readings": {str(k): sum(k in r for r in read.values()) for k in (True, False, None)},
        "sleeps": cond.sleeps(events, start, end),
        # None: the log has no display entry, so the display stayed as it was
        "display_on_min": round(cond.overlap(display, start, end) / 60, 1) if shown else None,
        "power_sources_in_points": sorted({str((e.get("power") or {}).get("source")) for e in env}),
        "power_sources_in_log": sorted({m for _, kind, m in events if kind == "Source"}),
        "thermal_limit_readings": sum(bool((e.get("therm") or {}).get("throttled")) for e in env),
        "revisions": sorted({f"{s['git_sha']}{' dirty' if s['git_dirty'] else ''}" for s in
                             (p["environment"]["static"] for p in points.values())}),
        "flags": fl.run_flags(points),
    }  # fmt: skip


def build(root: Path, registered: Path = REGISTERED) -> dict:
    points = fl.all_points(root)
    f = root / "power_events.txt"
    c = conditions(points, cond.parse_events(f.read_text()) if f.is_file() else [])
    c["power_log"] = f.is_file()

    def lid_open(bench: str) -> dict[str, dict]:
        return {n: p for n, p in fl.load_points(root, bench).items()
                if f"{bench}/{n}" not in c["lid_closed_points"]}  # fmt: skip

    c1 = hl.c1(root, fl.load_points(root, "b3"), fl.load_points(root, "b3i"))
    # the shared code calls every bracket a search bracket; these come from the walks
    lines = [x.replace("(search brackets)", "(brackets of the walks)") for x in c1["lines"]]
    was = hl.c1(registered, fl.load_points(registered, "b3"), fl.load_points(registered, "b3i"))
    reps = sorted({p["params"]["rep"] for n, p in points.items() if n.startswith("b3/confirm")})
    twin = points.get("b3i/verdict", {}).get("result", {}).get("brackets", {})
    tune = points.get("tune/mlx_lm.server", {}).get("result", {})
    return {
        "label": "follow-up, not part of the registered study",
        "provisional": fl.provisional(points.values()),
        "c1": {"outcome": outcome(c1), "ratio_interval": c1["interval"], "http": c1["http"],
               "in_process": c1["in_process"], "note": c1["note"], "lines": lines,
               "in_process_brackets": {e: [b[k] for k in ("r_pass", "r_fail")] for e, lv in
                                       twin.items() if (b := lv.get(str(fu.LEVEL)))},
               "walks": points.get("b3/verdict", {}).get("result", {}).get("walks"),
               "rates": {cfg: rates(root, cfg, reps) for cfg in (hl.SLIP, hl.MLX)},
               "registered": {"outcome": outcome(was), "note": was["note"]}},
        "mlx_lm_tuning": {k: tune.get(k) for k in ("rate", "winner", "configs")},
        "b7": b7_rows(fl.load_points(registered, "b7"), lid_open("b7")),
        "b7m": b7m_rows(fl.load_points(registered, "b7m"), lid_open("b7m")),
        "conditions": c,
    }  # fmt: skip


def show(doc: dict) -> list[str]:
    c1, f = doc["c1"], fl.fmt
    out = [f"FOLLOW-UP ({doc['label']})" + ("  PROVISIONAL" if doc["provisional"] else ""),
           f"C1 registered: {c1['registered']['note']}",
           f"C1 follow-up: {c1['outcome']}, walks {c1['walks']}", *c1["lines"]]  # fmt: skip
    out.append(f"  in-process search brackets at 2 s: {c1['in_process_brackets']}")
    for cfg, rows in c1["rates"].items():
        for r in rows:
            alone, ci = (", ".join(f(x) for x in r[k]) for k in ("p99_ttft_alone_s",
                                                                 "p99_ttft_ci95_s"))  # fmt: skip
            out.append(f"  {cfg} at {r['rate']} req/s: {'pass' if r['passes_2s'] else 'fail'}, p99 "
                       f"TTFT {f(r['p99_ttft_s'], 3)} s (95% bootstrap {ci}), {r['over_2s']} of "
                       f"{r['requests']} requests over 2 s, runs {alone}, mean time per token "
                       f"{f(r['mean_tpot_s'], 4)} s, valid {r['valid']}")  # fmt: skip
    for c in doc["mlx_lm_tuning"]["configs"] or []:
        out.append(f"  mlx_lm.server tuning {c['config']}: p99 {f(c['p99_ttft_s'])} s, valid "
                   f"{c['valid']}")  # fmt: skip
    out.append(f"  winner: {doc['mlx_lm_tuning']['winner']}")
    out.append("B7, attention path over dense, registered (lid closed) against follow-up (open)")
    for r in doc["b7"]:
        line = f", above 1.5: {r['above_1.5']}" if "above_1.5" in r else ""
        out.append(f"  {r['dtype']} {r['shape']} {r['path']}: {f(r['lid_closed'])} against median "
                   f"{f(r['lid_open_median'])} of {', '.join(f(x) for x in r['lid_open'])}; inside "
                   f"their range: {r['closed_inside_open_range']}{line}")  # fmt: skip
    out.append("B7m, decode step in ms, registered (lid closed) against follow-up (lid open)")
    for r in doc["b7m"]:
        a, b = (", ".join(f(x) for x in r[k]) for k in ("lid_closed_ms", "lid_open_ms"))
        ratio = f(r["open_over_closed"], 3)
        out.append(f"  {r['shape']} {r['engine']}: {a} against {b}; open / closed {ratio}, "
                   f"ranges overlap: {r['ranges_overlap']}")  # fmt: skip
    out += [f"{k}: {v}" for k, v in doc["conditions"].items()]
    return out


def save_power_log(root: Path) -> None:
    spans = [cond.window(p) for p in fl.all_points(root).values()]
    start, end = min(a for a, _ in spans), max(b for _, b in spans)
    log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, check=True).stdout
    head = ["# Sleep, lid, display and power source during the follow-up pass, from pmset -g log:",
            f"# {cond.clock(start)} to {cond.clock(end)} and 10 minutes on both sides. Written by",
            "# bench/followup_report.py --power-log. 'Clamshell Sleep' means the lid was closed."]
    lines = power_events(log, start - 600, end + 600)
    (root / "power_events.txt").write_text("\n".join(head + lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "followup")
    ap.add_argument("--power-log", action="store_true", help="read macOS's power log first")
    a = ap.parse_args()
    if a.power_log:
        save_power_log(a.results)
    doc = build(a.results)
    fu.Store.write_json(a.results / "summary.json", doc)
    print("\n".join(show(doc)))


if __name__ == "__main__":
    main()
