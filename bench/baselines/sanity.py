"""Oracle O13, baseline sanity: slipstream, mlx_lm.server and llama-server through one client.

Each engine is started from its launch command (one at a time, so one model is in memory),
waited on until /health answers, warmed up, then sent the same requests closed loop at
concurrency 1 and at concurrency 8 with the load client's `send_one` (bench/load/client.py):
streaming, greedy, no `seed`, EOS suppressed per engine. The server's physical footprint is
sampled at 5 Hz the whole time (bench/mem.py) and the server is stopped before the next one
starts.

Gates (SPEC section 6, O13):
  batching   output tokens per second at concurrency 8 is at least 2x that at concurrency 1
  prompts    `usage.prompt_tokens` equal across engines within 1 token on every request
  lengths    output tokens equal `max_tokens` on at least 99% of requests per engine

The JSON also records how EOS was suppressed on each engine and each engine's tuning flags,
confirmed from its `--help` (name present, default as printed; where `--help` prints no
default, the default is read from the installed source with `ast` and labelled so).

    uv run python bench/baselines/sanity.py --out results/provisional/baseline_sanity.json
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import re
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "load"))
sys.path.insert(0, str(ROOT / "bench"))
import client  # noqa: E402

VENV_BIN = ROOT / ".venv" / "bin"
BASE = ROOT / "bench" / "baselines"
ENGINES = ("slipstream", "mlx_lm.server", "llama-server")
LEVELS = (1, 8)
MIN_SPEEDUP = 2.0
MIN_FULL_LENGTH = 0.99
MAX_PROMPT_SPREAD = 1


# --help and source parsing
_FLAG_LINE = re.compile(r"^\s*-")


def flag_help(text: str, flag: str) -> dict:
    """Find `flag` in argparse or llama.cpp style help text: whether it is listed, its help
    block (the flag's line plus continuation lines), and the default the block prints."""
    lines = text.splitlines()
    pat = re.compile(rf"(^|[\s,]){re.escape(flag)}([\s,=\[]|$)")
    for k, line in enumerate(lines):
        if _FLAG_LINE.match(line) and pat.search(line):
            block = [line.strip()]
            for nxt in lines[k + 1 :]:
                if _FLAG_LINE.match(nxt) or not nxt.strip():
                    break
                block.append(nxt.strip())
            joined = " ".join(block)
            m = re.search(r"\(default:\s*([^,)]*)", joined)
            return {"present": True, "default": m.group(1).strip() if m else None,
                    "help": joined}  # fmt: skip
    return {"present": False, "default": None, "help": None}


def source_defaults(source: str) -> dict[str, object]:
    """`default=` of every `add_argument("--flag", ..., default=...)` call in Python source."""
    out: dict[str, object] = {}
    for node in ast.walk(ast.parse(source)):
        if not (isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "add_argument"):
            continue
        names = [a.value for a in node.args if isinstance(a, ast.Constant)]
        for kw in node.keywords:
            if kw.arg == "default":
                try:
                    value = ast.literal_eval(kw.value)
                except ValueError:
                    value = ast.unparse(kw.value)
                for n in names:
                    if isinstance(n, str) and n.startswith("--"):
                        out[n] = value
    return out


def confirm_flags(help_text: str, flags: list[str], source: str | None) -> dict:
    src = source_defaults(source) if source else {}
    out = {}
    for f in flags:
        h = flag_help(help_text, f)
        if h["default"] is not None:
            h["default_from"] = "--help"
        elif f in src:
            h["default"], h["default_from"] = src[f], "source (ast); --help prints no default"
        out[f] = h
    return out


# gates
def o13_verdict(engines: dict[str, dict]) -> dict:
    """Apply the three O13 gates. `engines[name]["levels"][c]` holds `records` and `wall_s`."""
    out: dict = {"engines": {}, "prompt_tokens": {}}
    for name, e in engines.items():
        tps = {}
        recs_all = []
        for c, lv in e["levels"].items():
            ok = [r for r in lv["records"] if r["ok"]]
            tps[c] = sum(r["output_tokens"] for r in ok) / lv["wall_s"]
            recs_all += lv["records"]
        full = sum(1 for r in recs_all if r["ok"] and r["output_tokens"] == r["max_tokens"])
        speedup = tps[8] / tps[1] if tps[1] else 0.0
        out["engines"][name] = {
            "output_tokens_per_s": {str(c): round(v, 2) for c, v in tps.items()},
            "speedup_8_over_1": round(speedup, 3),
            "batching_pass": speedup >= MIN_SPEEDUP,
            "full_length": {"requests": len(recs_all), "full": full,
                            "fraction": full / len(recs_all) if recs_all else 0.0},
        }  # fmt: skip
        fl = out["engines"][name]["full_length"]
        fl["pass"] = fl["fraction"] >= MIN_FULL_LENGTH
    per_req: dict[int, dict[str, set]] = {}
    for name, e in engines.items():
        for lv in e["levels"].values():
            for r in lv["records"]:
                per_req.setdefault(r["i"], {}).setdefault(name, set()).add(r["prompt_tokens"])
    spreads, missing = [], 0
    for _i, by_engine in sorted(per_req.items()):
        vals = [v for s in by_engine.values() for v in s]
        if any(v is None for v in vals) or len(by_engine) < len(engines):
            missing += 1
            continue
        spreads.append(max(vals) - min(vals))
    out["prompt_tokens"] = {
        "requests": len(per_req), "missing": missing, "max_spread": max(spreads, default=None),
        "pass": missing == 0 and bool(spreads) and max(spreads) <= MAX_PROMPT_SPREAD,
    }  # fmt: skip
    out["pass"] = out["prompt_tokens"]["pass"] and all(
        v["batching_pass"] and v["full_length"]["pass"] for v in out["engines"].values()
    )
    return out


# closed-loop runs
async def closed_loop(base_url: str, bodies: list[dict], reqs: list[dict], concurrency: int,
                      timeout: float = 600.0) -> tuple[list[dict], float]:  # fmt: skip
    """`concurrency` workers each send the next unsent request as soon as their last one
    finished. Returns the records (client.send_one format) and the wall time of the run."""
    url = base_url.rstrip("/") + "/v1/completions"
    recs = [client.new_record(k, 0.0, r) for k, r in enumerate(reqs)]
    todo = list(range(len(reqs)))
    limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
    async with httpx.AsyncClient(timeout=None, limits=limits) as c:
        t0 = time.perf_counter()

        async def worker():
            while todo:
                k = todo.pop(0)
                await client.send_one(c, url, bodies[k], recs[k], t0, timeout)

        await asyncio.gather(*(worker() for _ in range(concurrency)))
        wall = time.perf_counter() - t0
    return recs, wall


def make_requests(model: str, n: int, max_tokens: int, seed: int) -> list[dict]:
    """n wikitext prompts with lengths spread evenly over 64 to 256 tokens of `model`."""
    import workloads

    tok, _ = workloads.load_tokenizer(model)
    lengths = [workloads.Sampled(row=-1, prompt=64 + (192 * k) // max(1, n - 1), output=max_tokens)
               for k in range(n)]  # fmt: skip
    return workloads.text_requests(lengths, workloads.wikitext_ids(tok), tok, seed)


def eos_ids(model_dir: Path) -> list[int]:
    """The ids mlx_lm.server stops on (mlx-lm loads them from config.json) together with the
    generation_config.json ids slipstream stops on, so the bias covers every EOS token."""
    from mlx_lm.utils import load_tokenizer

    from slipstream.tokenizer import read_eos_ids

    cfg = json.loads((model_dir / "config.json").read_text())
    mlx = load_tokenizer(model_dir, eos_token_ids=cfg.get("eos_token_id")).eos_token_ids
    return sorted({int(t) for t in mlx} | set(read_eos_ids(model_dir)))


def engines_config(model: str, model_dir: Path, ports: dict[str, int]) -> dict[str, dict]:
    eos = eos_ids(model_dir)
    return {
        "slipstream": {
            "cmd": [str(VENV_BIN / "slipstream"), "serve", "--model", model,
                    "--port", str(ports["slipstream"]), "--kv-blocks", "256"],
            "model_field": model,
            "extra": {"ignore_eos": True},
            "eos_suppression": "request field ignore_eos: true",
            "help_cmd": [str(VENV_BIN / "slipstream"), "serve", "--help"],
            "source": ROOT / "src" / "slipstream" / "cli.py",
            "tuning_flags": ["--prefill-tokens", "--max-prefill-segments", "--max-seqs"],
        },
        "mlx_lm.server": {
            "cmd": ["bash", str(BASE / "mlx_lm_server.sh"), model, str(ports["mlx_lm.server"])],
            "model_field": "default_model",
            "extra": {"logit_bias": {str(t): -100 for t in eos}},
            "eos_suppression": f"request field logit_bias -100 on EOS ids {eos} (no ignore_eos "
                               "field; mlx-lm ignores unknown fields)",
            "help_cmd": [str(VENV_BIN / "mlx_lm.server"), "--help"],
            "source": _mlx_lm_server_py(),
            "tuning_flags": ["--prompt-concurrency", "--decode-concurrency",
                             "--prefill-step-size"],
        },
        "llama-server": {
            "cmd": ["bash", str(BASE / "llama_server.sh"), model, str(ports["llama-server"])],
            "model_field": model,
            "extra": {"ignore_eos": True},
            "eos_suppression": "request field ignore_eos: true",
            "help_cmd": ["llama-server", "--help"],
            "source": None,
            "tuning_flags": ["--parallel", "--ctx-size", "--cont-batching", "--cache-prompt"],
        },
    }  # fmt: skip


def _mlx_lm_server_py() -> Path:
    import mlx_lm

    return Path(mlx_lm.__file__).parent / "server.py"


def _port_free(port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


def _wait_health(base_url: str, proc: subprocess.Popen, limit_s: float) -> float:
    t = time.monotonic()
    while time.monotonic() - t < limit_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode} before /health answered")
        try:
            if httpx.get(base_url + "/health", timeout=2).status_code == 200:
                return time.monotonic() - t
        except httpx.HTTPError:
            pass
        time.sleep(0.25)
    raise RuntimeError(f"/health did not answer within {limit_s} s")


def _stop(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.send_signal(signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=10)


def _trace(sampler) -> list[list[float]]:
    """Every footprint sample as [seconds since the first sample, MiB]."""
    if not sampler.samples:
        return []
    t0 = sampler.samples[0][0]
    return [[round(t - t0, 2), round(b / 2**20, 1)] for t, b in sampler.samples]


def _compact(r: dict) -> dict:
    keys = ("i", "ok", "error", "prompt_tokens", "target_prompt_tokens", "output_tokens",
            "output_tokens_source", "max_tokens", "finish_reason", "ttft_s", "e2e_s", "tpot_s")
    return {k: r[k] for k in keys}  # fmt: skip


def run_engine(name: str, cfg: dict, reqs: list[dict], port: int, logdir: Path) -> dict:
    import mem

    if not _port_free(port):
        raise RuntimeError(f"port {port} is in use; stop whatever listens there first")
    help_text = subprocess.run(cfg["help_cmd"], capture_output=True, text=True).stdout
    source = Path(cfg["source"]).read_text() if cfg["source"] else None
    flags = confirm_flags(help_text, cfg["tuning_flags"], source)
    base_url = f"http://127.0.0.1:{port}"
    bodies = [client.request_body(r, cfg["model_field"], False, cfg["extra"]) for r in reqs]
    log = open(logdir / f"{name}.log", "w")  # noqa: SIM115
    proc = subprocess.Popen(cfg["cmd"], stdout=log, stderr=subprocess.STDOUT, cwd=ROOT)
    sampler = mem.Sampler(proc.pid).start()
    levels = {}
    try:
        up_s = _wait_health(base_url, proc, 300)
        # mlx_lm.server answers /health before its generation thread has loaded the weights,
        # so the "loaded" footprint is taken after one single-token request has completed.
        asyncio.run(closed_loop(base_url, [{**bodies[0], "max_tokens": 1}], reqs[:1], 1))
        sampler.mark("loaded")
        warm = [{**b, "max_tokens": 8} for b in bodies[:8]]
        asyncio.run(closed_loop(base_url, warm, reqs[:8], 8))
        for c in LEVELS:
            sampler.mark(f"start_c{c}")
            recs, wall = asyncio.run(closed_loop(base_url, bodies, reqs, c))
            sampler.mark(f"end_c{c}")
            levels[c] = {"records": recs, "wall_s": wall}
            ok = sum(r["ok"] for r in recs)
            toks = sum(r["output_tokens"] for r in recs if r["ok"])
            print(f"sanity {name}: concurrency {c}: {ok}/{len(recs)} ok, {toks} output tokens "
                  f"in {wall:.2f} s ({toks / wall:.1f} tok/s)", flush=True)  # fmt: skip
    finally:
        sampler.stop()
        _stop(proc)
        log.close()
    return {
        "cmd": cfg["cmd"], "model_field": cfg["model_field"], "request_extra": cfg["extra"],
        "eos_suppression": cfg["eos_suppression"], "tuning_flags": flags,
        "startup_s": round(up_s, 2), "memory": sampler.summary(base="loaded"), "levels": levels,
        "memory_trace_mib": _trace(sampler),
    }  # fmt: skip


def _versions(model: str) -> dict:
    llama = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
    from slipstream import fetch

    meta_file = fetch.cache_root() / "gguf" / f"{model}-f16.gguf.json"
    return {
        "llama_server_version": (llama.stdout + llama.stderr).strip(),
        "gguf": json.loads(meta_file.read_text()) if meta_file.is_file() else None,
    }


def main(argv: list[str] | None = None) -> int:
    import env

    from slipstream import fetch

    p = argparse.ArgumentParser(description="O13 baseline sanity over three servers")
    p.add_argument("--model", default="qwen3-0.6b")
    p.add_argument("--requests", type=int, default=16)
    p.add_argument("--max-tokens", type=int, default=64)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--engines", default=",".join(ENGINES))
    p.add_argument("--port-base", type=int, default=8090)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    names = args.engines.split(",")
    model_dir = fetch.cache_root() / "models" / args.model
    ports = {n: args.port_base + k for k, n in enumerate(ENGINES)}
    cfgs = engines_config(args.model, model_dir, ports)
    reqs = make_requests(args.model, args.requests, args.max_tokens, args.seed)
    logdir = ROOT / ".scratch" / "sanity"
    logdir.mkdir(parents=True, exist_ok=True)
    snap0 = env.snapshot()
    results = {n: run_engine(n, cfgs[n], reqs, ports[n], logdir) for n in names}
    snap1 = env.snapshot()

    verdict = o13_verdict(results)
    for r in results.values():
        r["levels"] = {str(c): {"wall_s": round(lv["wall_s"], 3),
                                "records": [_compact(x) for x in lv["records"]]}
                       for c, lv in r["levels"].items()}  # fmt: skip
    out = {
        "oracle": "O13", "provisional": True, "model": args.model,
        "workload": {"requests": len(reqs), "max_tokens": args.max_tokens, "seed": args.seed,
                     "prompt": "wikitext-2 test windows, 64 to 256 tokens of the model tokenizer",
                     "local_prompt_tokens": [r["prompt_tokens"] for r in reqs],
                     "levels": list(LEVELS), "temperature": 0.0, "stream": True,
                     "seed_field": None},
        "gates": {"min_speedup_8_over_1": MIN_SPEEDUP, "min_full_length": MIN_FULL_LENGTH,
                  "max_prompt_token_spread": MAX_PROMPT_SPREAD},
        "verdict": verdict, "engines": results,
        "env": {"static": env.static_info(), "before": snap0, "after": snap1,
                "swap_growth_mb": env.swap_growth_mb(snap0, snap1), **_versions(args.model)},
    }  # fmt: skip
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    for n, v in verdict["engines"].items():
        m = results[n]["memory"]
        print(f"O13 {n}: {v['output_tokens_per_s']['1']} -> {v['output_tokens_per_s']['8']} tok/s "
              f"(x{v['speedup_8_over_1']}, batching {'pass' if v['batching_pass'] else 'FAIL'}); "
              f"full length {v['full_length']['full']}/{v['full_length']['requests']}; "
              f"footprint peak {m['peak_bytes'] / 2**30:.2f} GiB, loaded "
              f"{m['marks']['loaded'] / 2**30:.2f} GiB")  # fmt: skip
    pt = verdict["prompt_tokens"]
    print(f"O13 prompt tokens: {pt['requests']} requests, max spread across engines "
          f"{pt['max_spread']}, missing {pt['missing']}: {'pass' if pt['pass'] else 'FAIL'}")
    print(f"O13: {'pass' if verdict['pass'] else 'FAIL'} -> {path}")
    return 0 if verdict["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
