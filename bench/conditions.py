"""Conditions of the quiet passes: wall time, gate waits, and which points ran with the lid closed
or the display on, with two checks of whether the closed lid changed the timings.

    uv run python bench/conditions.py --results results/quiet

Reads the point JSONs and `power_events.txt` (entries of `pmset -g log`), writes
`conditions.json` next to them and prints a summary. The two checks are the only places where the
passes measured the same thing with the lid open and with it closed:
  paired_requests  the mlx-lm memory run (B3i) had the lid closed for its last minutes; the same
                   requests ran on the same schedule in the rate search with the lid open
  same_shape       one prompt of 1,024 tokens, slipstream kernel: B7m (lid closed) and the paged
                   arm of B6 (lid open)
Neither isolates the lid. In the first, the time at which the lid closed is placed on the run's
clock by assuming that its last request ended when the point did. In the second, the two runs also
differ in what `differs_in` lists.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench", ROOT / "bench" / "figures"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import figlib as fl  # noqa: E402
from run import PASSES  # noqa: E402

EASTERN = timezone(timedelta(hours=-5))  # the zone of power_events.txt
Event = tuple[float, str, str]
Span = tuple[float, float]


def parse_events(text: str) -> list[Event]:
    """[(unix time, entry type, message)] of the log lines."""
    out = []
    for line in text.splitlines():
        m = re.match(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4}) (\S+) (.*)", line)
        if m:
            t = datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S %z").timestamp()
            out.append((t, m[2], m[3]))
    return out


def _spans(events: list[Event], opens, closes) -> list[Span]:
    spans, start = [], None
    for e in events:
        if start is None and opens(e):
            start = e[0]
        elif start is not None and closes(e):
            spans.append((start, e[0]))
            start = None
    return spans


def lid_closed_spans(events: list[Event]) -> list[Span]:
    """From a 'Clamshell Sleep' entry to the next full wake."""
    return _spans(events, lambda e: "Clamshell Sleep" in e[2], lambda e: e[1] == "Wake")


def display_on_spans(events: list[Event]) -> list[Span]:
    return _spans(events, lambda e: "turned on" in e[2], lambda e: "turned off" in e[2])


def sleeps(events: list[Event], start: float, end: float) -> int:
    """Entries into real sleep in a window (DarkWake keeps processes running and is not one)."""
    return sum(start <= t <= end and "Entering Sleep state" in msg for t, _, msg in events)


def overlap(spans: list[Span], start: float, end: float) -> float:
    return sum(max(0.0, min(end, b) - max(start, a)) for a, b in spans)


def window(p: dict) -> Span:
    e = p["environment"]
    return e["start"]["time_unix"], e["end"]["time_unix"]


def clock(t: float) -> str:
    return datetime.fromtimestamp(t, EASTERN).strftime("%Y-%m-%d %H:%M:%S")


def pass_summary(points: dict[str, dict], name: str) -> dict:
    pts = [p for n, p in points.items() if n.split("/")[0] in PASSES[name]]
    start = min(window(p)[0] for p in pts)
    end = max(window(p)[1] for p in pts)
    gates = [p["quiet_gate"] for p in pts]
    minutes = round((end - start) / 60)
    return {
        "start": clock(start), "end": clock(end), "wall_h": minutes // 60,
        "wall_min": minutes % 60, "points": len(pts),
        "points_that_waited": sum(g["polls"] > 0 for g in gates),
        "waits": sum(g["polls"] for g in gates),
        "waited_min": round(sum(g["waited_s"] for g in gates) / 60, 1),
    }  # fmt: skip


def lid_closed_points(points: dict[str, dict], lid: list[Span]) -> list[dict]:
    rows = []
    for name, p in sorted(points.items(), key=lambda kv: window(kv[1])):
        a, b = window(p)
        closed = overlap(lid, a, b)
        if closed > 0:
            group = re.sub(r"-rep\d+$", "", name)
            reps = [n for n, q in points.items()
                    if n != name and re.sub(r"-rep\d+$", "", n) == group]  # fmt: skip
            lid_open = [n for n in reps if overlap(lid, *window(points[n])) == 0]
            rows.append({"point": name, "start": clock(a), "end": clock(b),
                         "point_s": round(b - a), "lid_closed_s": round(closed),
                         "lid_open_repetitions": lid_open})  # fmt: skip
    return rows


def paired_requests(run: list[dict], ref: list[dict], cut: float) -> dict:
    """Ratios run / ref of the same requests, over those scheduled at or after `cut` seconds."""
    a, b = ({r["i"]: r for r in recs} for recs in (run, ref))
    keys = ("scheduled_s", "prompt_tokens", "output_tokens")
    if a.keys() != b.keys() or any(a[i][k] != b[i][k] for i in a for k in keys):
        raise ValueError("the two runs do not share one schedule")
    sel = [i for i in a if a[i]["scheduled_s"] >= cut]
    out: dict = {"requests": len(sel)}
    for key in ("ttft", "tpot"):
        ratios = [a[i][f"{key}_s"] / b[i][f"{key}_s"] for i in sel if b[i][f"{key}_s"]]
        q = statistics.quantiles(ratios, n=4)
        out[f"{key}_ratio_median"] = round(statistics.median(ratios), 3)
        out[f"{key}_ratio_quartiles"] = [round(q[0], 3), round(q[2], 3)]
    return out


def same_shape_differences(points: dict[str, dict]) -> dict:
    """{what: [B7m, B6]} for everything but the lid that differs between the two runs."""
    m, b = points["b7m/slipstream-kernel-rep0"], points["b6/paged"]
    ma, bb = m["result"]["shapes"]["B1 T1024"], b["result"]["runs"]["paged"][0]["batch1"]
    cm, cb = m["engine_config"], b["engine_config"]
    return {"timed_decode_gaps": [ma["decode"]["steps"], bb["decode"]["steps"]],
            "prefill_tokens": [cm["prefill_tokens_per_step"], cb["prefill_tokens"]],
            "prefix_cache": [cm["evict"], cb["evict"]],
            "prompt": ["first window of the text", "a window 100,000 tokens in"],
            "day": [clock(window(p)[0])[:10] for p in (m, b)]}  # fmt: skip


def build(results: Path) -> dict:
    points = fl.all_points(results)
    events = parse_events((results / "power_events.txt").read_text())
    lid, display = lid_closed_spans(events), display_on_spans(events)
    passes = {}
    for name in PASSES:
        s = pass_summary(points, name)
        a, b = (datetime.fromisoformat(s[k]).replace(tzinfo=EASTERN).timestamp()
                for k in ("start", "end"))  # fmt: skip
        passes[name] = {**s, "sleeps": sleeps(events, a, b),
                        "lid_closed_s": round(overlap(lid, a, b))}  # fmt: skip

    mem = points["b3i/memory-mlx_lm"]
    recs = mem["result"]["run"]["records"]
    # The run's clock starts after the model load; its last request finishes at the point's end.
    run_start = window(mem)[1] - max(r["scheduled_s"] + r["e2e_s"] for r in recs)
    closed_at = next(a for a, b in lid if overlap([(a, b)], *window(mem)) > 0)
    ref = fl.load_rates(results, "b3i", "search-mlx_lm")
    ref = next(r for r in ref if r["rate"] == mem["result"]["rate"])

    def decode_ms(x: dict) -> float:
        return x["decode"]["median_ms"]

    return {
        "passes": passes,
        "lid_closed_points": lid_closed_points(points, lid),
        "paired_requests": paired_requests(recs, ref["records"], closed_at - run_start),
        "same_shape": {
            "shape": "B1 T1024",
            "b7m_lid_closed_decode_ms": [decode_ms(points[f"b7m/slipstream-kernel-rep{i}"]
                                                   ["result"]["shapes"]["B1 T1024"])
                                         for i in range(3)],
            "b6_paged_lid_open_decode_ms": [decode_ms(r["batch1"]) for r in
                                            points["b6/paged"]["result"]["runs"]["paged"]],
            "differs_in": same_shape_differences(points),
        },
        "secondary_points": [
            {"point": n, "load_at_start": p["quiet_gate"]["load_at_start"],
             "load_at_end": p["environment"]["end"]["loadavg"][0],
             "display_on_min": round(overlap(display, *window(p)) / 60, 1),
             "point_min": round((window(p)[1] - window(p)[0]) / 60, 1)}
            for n, p in sorted(points.items(), key=lambda kv: window(kv[1]))
            if n.split("/")[0] in PASSES["secondary"]
        ],
    }  # fmt: skip


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "quiet")
    a = ap.parse_args()
    doc = build(a.results)
    (a.results / "conditions.json").write_text(json.dumps(doc, indent=1) + "\n")
    for name, s in doc["passes"].items():
        print(f"{name}: {s}")
    for r in doc["lid_closed_points"]:
        print(f"lid closed: {r['point']} {r['start']} to {r['end']}, {r['lid_closed_s']} of "
              f"{r['point_s']} s, repetitions with the lid open: "
              f"{r['lid_open_repetitions'] or 'none'}")  # fmt: skip
    print(f"paired requests: {doc['paired_requests']}")
    print(f"same shape: {doc['same_shape']}")
    for r in doc["secondary_points"]:
        print(f"{r['point']}: load {r['load_at_start']:.2f} to {r['load_at_end']:.2f}, display on "
              f"{r['display_on_min']} of {r['point_min']} min")  # fmt: skip


if __name__ == "__main__":
    main()
