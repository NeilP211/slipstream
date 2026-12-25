"""Recompute what is derived from the committed measurements, without measuring anything.

    uv run python bench/recompute.py --results results/quiet

Rewrites the `result` of b3/verdict.json and b3i/verdict.json from the rate files next to them
(`bench/run.py` computes them the same way at the end of a pass). Their other fields still
describe the run that first wrote them. The rate files themselves are never changed.

Also writes `derived.json` at the top of the results folder:
  rates          per rate file, throughput with the clock started at the first timed request (the
                 `summary` inside the rate files of the first pass counts the warm-up time too),
                 how late requests were sent, and the p99 time to first token counted from the
                 scheduled arrival instead of the send
  http_timing    the same over all valid HTTP runs, and every SLO verdict that would change
  prompt_counts  the largest difference in prompt length between engines on the same request
  corrections    fields of committed points that are wrong as stored
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT / "bench", ROOT / "bench" / "load"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import client  # noqa: E402
import ratesearch as rs  # noqa: E402
import run  # noqa: E402

LATE_MS = 5.0  # the gate of the load client's own timing check (O12)
VERDICTS = {"b3": run.pt_b3_verdict, "b3i": run.pt_b3i_verdict}


def open_store(results: Path) -> run.Store:
    return run.Store(results, "full" if (results / "full").is_dir() else "smoke")


def verdicts(store: run.Store) -> dict[str, dict]:
    """The point documents of both verdicts, recomputed. B3i reads the B3 one, so it is second."""
    out = {}
    for bench, fn in VERDICTS.items():
        p = run.Point(bench, "verdict")
        result, _ = fn(p, store, run.SIZES[store.size])
        out[bench] = {**store.read(p), "result": result, "recomputed_by": "bench/recompute.py"}
        store.write(p, out[bench])
    return out


def rate_summary(doc: dict, http: bool) -> dict:
    """The derived numbers of one rate file. In-process latencies count from the schedule."""
    recs = [r | {"end_s": None if r["e2e_s"] is None else
                 r["scheduled_s"] + r["e2e_s"] + (r["send_lag_s"] if http else 0.0)}
            for r in doc["records"]]  # fmt: skip
    s = client.summarize(recs)
    out = {"valid": doc["valid"], "requests": s["requests"], "p99_ttft_s": s["ttft_s"]["p99"],
           "pass": doc["verdict"]["pass"],
           **{k: s[k] for k in ("duration_s", "offered_rate", "request_throughput",
                                "output_token_throughput")}}  # fmt: skip
    if http:
        late = [r | {"ttft_s": r["ttft_s"] + r["send_lag_s"]} if r["ok"] else r for r in recs]
        v = rs.slo_verdict(late, [float(k) for k in doc["verdict"]["pass"]])
        out |= {"send_lag_ms": lag_ms(recs), "p99_ttft_from_schedule_s": v["p99_ttft_s"],
                "pass_from_schedule": v["pass"]}  # fmt: skip
    return out


def lag_ms(recs: Iterable[dict]) -> dict:
    xs = [1e3 * r["send_lag_s"] for r in recs if r["send_lag_s"] is not None]
    return {**{f"p{q}": round(rs.percentile(xs, q), 2) for q in (50, 99)},
            "max": round(max(xs), 2), "over_5ms": sum(x > LATE_MS for x in xs)}  # fmt: skip


def prompt_counts(docs: dict[str, list[dict]]) -> dict:
    """Every answered request of the same workload (seed and size) reports the same prompt length
    on every engine."""
    seen: dict[tuple, set[int]] = defaultdict(set)
    engines: dict[tuple, set[str]] = defaultdict(set)
    missing = 0
    for engine, ds in docs.items():
        for d in ds:
            for r in d["records"]:
                if not r["ok"]:
                    continue
                key = (d["seed"], d["requests"], r["i"])
                missing += r["prompt_tokens"] is None
                seen[key].add(r["prompt_tokens"] or 0)
                engines[key].add(engine)
    both = [k for k in seen if len(engines[k]) > 1]
    return {"compared": len(both), "answers_without_a_count": missing,
            "largest_difference": max((max(seen[k]) - min(seen[k]) for k in both), default=None)}


def corrections(store: run.Store) -> dict:
    out = {}
    llama = store.read_id("tune", "llama-server")
    if llama and llama["weight_dtype"] != run._wdtype("llama-server"):
        out["tune/llama-server"] = {"weight_dtype": run._wdtype("llama-server")}
    mlx = store.read_id("tune", "mlx_lm.server")
    if mlx and not rs.tuned_config(mlx["result"])[1]:
        out["tune/mlx_lm.server"] = {"result.winner": None}
        out["b3i/search-mlx_lm"] = out["b3i/memory-mlx_lm"] = {
            "result.config_from": run.inproc_cfg(store, "mlx_lm")[1]}  # fmt: skip
    return out


def derive(store: run.Store) -> dict:
    rates, valid_http, engines = {}, [], defaultdict(list)
    changed = []
    for bench in ("tune", "b3", "b3i"):
        for f in sorted((store.root / bench).glob("*/**/*.json")):
            doc = json.loads(f.read_text())
            name, http = str(f.relative_to(store.root).with_suffix("")), bench != "b3i"
            rates[name] = r = rate_summary(doc, http)
            engine = re.sub("^mlx_lm.server$", "mlx_lm", doc["engine"])
            engines[engine].append(doc)
            if http and doc["valid"]:
                valid_http += doc["records"]
                changed += [f"{name} at {lvl} s" for lvl, ok in r["pass"].items()
                            if ok != r["pass_from_schedule"][lvl]]  # fmt: skip
    return {
        "http_timing": {"valid_runs": sum(r["valid"] and "send_lag_ms" in r
                                          for r in rates.values()),
                        "requests": len(valid_http), "send_lag_ms": lag_ms(valid_http),
                        "verdicts_changed_from_schedule": changed,
                        "confirmation_from_schedule": confirmation_from_schedule(store)},
        "prompt_counts": prompt_counts(engines),
        "corrections": corrections(store),
        "rates": rates,
    }  # fmt: skip


def confirmation_from_schedule(store: run.Store) -> dict:
    """{configuration: pooled p99 TTFT of its confirmed pass rate, from the send and from the
    scheduled arrival}, for the configurations whose 2 s search found a pass rate."""
    out, lvl, S = {}, str(rs.HEADLINE_LEVEL_S), run.SIZES[store.size]
    for cfg, levels in store.read_id("b3", "verdict")["result"]["sustained"].items():
        rate = levels[lvl]["r_pass"]
        if rate is None:
            continue
        reps = []
        for rep in range(S["reps"]):
            d = store.subdir(run.Point("b3", f"confirm-{cfg}-rep{rep}"))
            recs = json.loads(run.rate_file(d, rate).read_text())["records"]
            reps.append([r | {"ttft_s": r["ttft_s"] + r["send_lag_s"]} if r["ok"] else r
                         for r in recs])  # fmt: skip
        c = rs.confirm_rate(reps)
        out[cfg] = {"rate": rate, "p99_ttft_s": levels[lvl]["confirm"]["r_pass"]["pooled"]
                    ["p99_ttft_s"], "p99_ttft_from_schedule_s": c["pooled"]["p99_ttft_s"],
                    "pass_from_schedule": c["pass"][lvl]}  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "quiet")
    a = ap.parse_args()
    store = open_store(a.results)
    for bench, doc in verdicts(store).items():
        ratios = doc["result"]["ratios"] if bench == "b3" else {"http": doc["result"]["http_ratio"]}
        known = [k for k, r in ratios.items() if any(iv != [None, None] for iv in r.values())]
        print(f"{bench}/verdict.json: rate ratios between confirmed brackets: {known or 'none'}")
    d = derive(store)
    run.Store.write_json(a.results / "derived.json", d)
    print(f"derived.json: {len(d['rates'])} rate files; HTTP timing {d['http_timing']}; prompt "
          f"counts {d['prompt_counts']}; corrections {d['corrections']}")  # fmt: skip


if __name__ == "__main__":
    main()
