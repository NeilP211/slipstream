"""Diagnostic: does mlx_lm.server survive the B3 load without its prompt cache?

In quiet pass 1 the generation thread of mlx_lm.server died with a Metal out-of-memory error in
every run. This probe repeats the first tuning run (configuration 0, tuning seed, 0.25 requests
per second, 20 warm-ups plus 200 requests) in two arms that differ in one flag: the server's
default prompt cache (10 entries), and `--prompt-cache-size 0`. A thread inside the server
process writes, once per second, MLX's active and cached Metal memory and the size the prompt
cache reports for itself. mlx-lm's code is not changed.

It was written after the pass, is not part of the registered plan, and runs each arm once, in a
fixed order. It can show that the failure happens with the cache and not without it. It cannot
show where the memory is held. It gives no timing result and feeds no headline number.

    uv run python bench/baselines/probe_prompt_cache.py --out results/diagnostic/mlx_server_prompt_cache.json
"""  # noqa: E501

from __future__ import annotations

import argparse
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT / "bench" / "baselines", ROOT / "bench" / "load", ROOT / "bench"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import env as benv  # noqa: E402
import run  # noqa: E402

RATE = 0.25
DIED = "generation thread died"

# argv: samples file, MLX buffer cache limit in MB, then the flags of mlx_lm.server.
WATCHED_SERVER = """
import json, sys, threading, time
import mlx.core as mx
import mlx_lm.server as srv
out = open(sys.argv.pop(1), "w")
mx.set_cache_limit(int(sys.argv.pop(1)) * 2**20)
made = []
class Watched(srv.LRUPromptCache):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        made.append(self)
srv.LRUPromptCache = Watched
def watch():
    while True:
        pc = made[-1] if made else None
        out.write(json.dumps({
            "t": time.time(), "active_bytes": mx.get_active_memory(),
            "buffer_cache_bytes": mx.get_cache_memory(),
            "entries": None if pc is None else len(pc),
            "prompt_cache_bytes": None if pc is None else pc.nbytes}) + "\\n")
        out.flush()
        time.sleep(1.0)
threading.Thread(target=watch, daemon=True).start()
sys.argv[0] = "mlx_lm.server"
sys.exit(srv.main())
"""


def peaks(rows: list[dict]) -> dict:
    return {k: max((r[k] for r in rows if r[k] is not None), default=None)
            for k in ("active_bytes", "entries", "prompt_cache_bytes")}  # fmt: skip


PREVENTED = "without the prompt cache the failure did not happen (one run per arm)"


def verdict(default: dict, no_cache: dict) -> str:
    """The failure to reproduce is a server that died of insufficient Metal memory."""
    if not (default["server_died"] and default["metal_out_of_memory"]):
        return "failure not reproduced"
    if no_cache["server_died"]:
        return "not the prompt cache alone"
    return PREVENTED if no_cache["full_length_fraction"] >= 0.99 else "cause not determined"


def run_arm(cache_size: int | None, reqs: list[dict], S: dict) -> dict:
    import mem
    import sanity

    model, L = S["model"], S["load"]
    cfg = run.SIZES["full"]["tune"]["mlx_lm.server"][0]
    mdir = run._model_dir(model)
    eng = sanity.engines_config(model, mdir, {e: run.PORT for e in run.SERVERS})["mlx_lm.server"]
    if not sanity._port_free(run.PORT):
        raise RuntimeError(f"port {run.PORT} is in use")
    flags = ["--prompt-concurrency", str(cfg["prompt_concurrency"]), "--decode-concurrency",
             str(cfg["decode_concurrency"]), "--prefill-step-size",
             str(cfg["prefill_step_size"])]  # fmt: skip
    if cache_size is not None:
        flags += ["--prompt-cache-size", str(cache_size)]
    scratch = ROOT / ".scratch" / "bench-logs"
    scratch.mkdir(parents=True, exist_ok=True)
    tag = "default" if cache_size is None else str(cache_size)
    samples, logfile = scratch / f"probe-cache-{tag}.jsonl", scratch / f"probe-cache-{tag}.log"
    cmd = [str(run.VENV_BIN / "python"), "-c", WATCHED_SERVER, str(samples),
           str(run.MLX_CACHE_MB), "--model", str(mdir), "--host", "127.0.0.1", "--port",
           str(run.PORT), "--log-level", "WARNING", *flags]  # fmt: skip
    env0 = benv.snapshot()
    with open(logfile, "w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
        fp = mem.Sampler(proc.pid).start()
        rss = mem.Sampler(proc.pid, read=mem.resident_size).start()
        srv = run.Server("mlx_lm.server", f"http://127.0.0.1:{run.PORT}", eng["model_field"],
                         eng["extra"], fp, rss, {})  # fmt: skip
        try:
            sanity._wait_health(srv.base_url, proc, 300)
            body = {"model": srv.model_field, "prompt": "Hello", "max_tokens": 1,
                    "temperature": 0.0, "stream": True, **srv.extra}  # fmt: skip
            asyncio.run(sanity.closed_loop(srv.base_url, [body],
                                           [{"prompt": "Hello", "max_tokens": 1}], 1))  # fmt: skip
            fp.mark("loaded")
            t0 = time.time()
            doc = run.http_rate(srv, reqs, RATE, run.TUNING_SEED, L["warm"],
                                (run.rs.HEADLINE_LEVEL_S,), L["timeout"])  # fmt: skip
        finally:
            fp.stop()
            rss.stop()
            sanity._stop(proc)
    text = logfile.read_text()
    rows = [json.loads(x) for x in samples.read_text().splitlines()]
    bad = [r for r in doc["records"] if not r["ok"] or r["output_tokens"] != r["max_tokens"]]
    return {
        "prompt_cache_size": cache_size, "flags": flags, "rate": RATE,
        "requests": doc["requests"], "full_length": doc["requests"] - len(bad),
        "full_length_fraction": doc["full_length_fraction"],
        "first_incomplete_s": bad[0]["scheduled_s"] if bad else None,
        "server_died": DIED in text, "metal_out_of_memory": "Insufficient Memory" in text,
        "footprint_loaded_bytes": fp.marks.get("loaded"),
        "footprint_peak_bytes": fp.summary()["peak_bytes"],
        "peak": peaks(rows),
        "samples": [{**r, "t": round(r["t"] - t0, 1)} for r in rows],
        "env_start": env0, "env_end": benv.snapshot(),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    S = run.SIZES["full"]
    L = S["load"]
    reqs, workload = run.load_requests(S["model"], L["tune_requests"] + L["warm"],
                                       run.TUNING_SEED, L)  # fmt: skip
    arms = {}
    for name, size in (("default", None), ("no_cache", 0)):
        arms[name] = run_arm(size, reqs, S)
        a = arms[name]
        print(f"{name}: died {a['server_died']}, {a['full_length']}/{a['requests']} full length, "
              f"footprint peak {a['footprint_peak_bytes'] / 2**30:.2f} GiB, "
              f"MLX active peak {a['peak']['active_bytes'] / 2**30:.2f} GiB, prompt cache reports "
              f"{a['peak']['prompt_cache_bytes'] / 2**30:.2f} GiB", flush=True)  # fmt: skip
    doc = {
        "diagnostic": True, "registered": False,
        "note": "cause of the mlx_lm.server failure in quiet pass 1; no timing claim",
        "verdict": verdict(arms["default"], arms["no_cache"]),
        "environment": benv.static_info(),
        "model": run.model_meta(S["model"]), "workload": workload, "arms": arms,
    }  # fmt: skip
    run.Store.write_json(args.out, doc)
    print(f"verdict: {doc['verdict']}; wrote {os.path.relpath(args.out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
