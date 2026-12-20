r"""Interleaved A/B tests of the decode-path performance options (performance pass A).

    uv run python bench/micro/perf_ab.py --model qwen3-0.6b --out results/provisional/perf_ab.json

Rule for every item: arms alternate in ABBA order over 5 alternations (AB, BA, AB, BA, AB);
each run gives one number (the median step or call time of that run); the candidate B wins
only if its median over the 5 runs is lower than A's and the interquartile ranges do not
overlap (B's third quartile below A's first). A candidate that does not win leaves the default
unchanged. The defaults live in src/slipstream/core/tuning.py; this script only measures and
writes the decision, and a default is changed by hand after `make test` passes with it.

Item 2, lookahead: synchronous steps (A) against `Engine` lookahead (B). Each run builds a
fresh engine, prefills `--batch` wikitext prompts of `--prompt` tokens, drops 4 decode steps
and times the next `--steps` (bench/micro/step_profile.py). Both arms must produce the same
greedy tokens; that is checked on the first pair of runs.

Item 3, kernel tuning, in two parts:
  (a) SPAN and threadgroup sizes, inside one engine decoding `--batch` x `--kernel-prompt`
      tokens (the K4 shape B8 T1024): a one-at-a-time sweep from the default over SPAN
      {2, 4, 8, 16}, scores threadgroup {32, 64, 128, 256} and weighted-sum threadgroup
      {32, 64, 128}, blocks of 6 steps round-robin over 3 rounds; the candidate takes each
      parameter's fastest value (median); then the A/B of default against candidate in blocks
      of 12 steps on the same engine (the context grows by a few hundred tokens over the
      whole item, and the alternation spreads that over both arms).
  (b) kernel_max_q: the block-table kernel against the batched gather for QN query rows per
      sequence, QN in {2, 3, 4, 5}, attention calls alone at B8 T1024 on a bfloat16 pool with
      the qwen3-0.6b geometry, 20 calls per run. kernel_max_q becomes the largest QN up to
      which the kernel wins every QN above the current value; it drops to 1 if the gather wins
      at QN 2. Plain decode never uses rows above 1, so this only matters for speculation.

Everything written on a machine doing other work is provisional and says so.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench"))
sys.path.insert(0, str(ROOT / "bench" / "micro"))

import env as benv  # noqa: E402
import step_profile as sp  # noqa: E402

ALTERNATIONS = 5
SPANS = (2, 4, 8, 16)
TG_SCORES = (32, 64, 128, 256)
TG_WSUM = (32, 64, 128)
QNS = (2, 3, 4, 5)


# pure helpers (no MLX; tested on Linux)
def abba(n: int = ALTERNATIONS) -> list[tuple[str, str]]:
    return [("A", "B") if i % 2 == 0 else ("B", "A") for i in range(n)]


def decide(a: list[float], b: list[float]) -> dict:
    """Lower is better. B wins if median(B) < median(A) and q3(B) < q1(A)."""
    qa, qb = sp.quartiles(a), sp.quartiles(b)
    wins = qb["median"] < qa["median"] and qb["q3"] < qa["q1"]
    return {
        "A": {"runs": a, **qa}, "B": {"runs": b, **qb},
        "ratio_b_over_a": qb["median"] / qa["median"],
        "iqr_overlap": not (qb["q3"] < qa["q1"] or qa["q3"] < qb["q1"]),
        "b_wins": wins,
    }  # fmt: skip


def pick_kernel_max_q(current: int, per_qn: dict[int, dict]) -> int:
    """`per_qn[q]` is a `decide` result with A = gather and B = kernel at q rows."""
    if 2 in per_qn and per_qn[2]["iqr_overlap"] is False and not per_qn[2]["b_wins"]:
        return 1  # the gather wins clearly already at 2 rows
    best = current
    for q in sorted(per_qn):
        if q <= current:
            continue
        if not per_qn[q]["b_wins"]:
            break
        best = q
    return best


def best_value(rows: dict, key: str) -> object:
    """The value of `key` with the lowest median among the sweep rows that vary it."""
    cand = [r for r in rows.values() if r["vary"] == key]
    return min(cand, key=lambda r: r["median_ms"])["config"][key]


# item 2
def item_lookahead(lm, prompts, steps: int) -> dict:
    runs = {"A": [], "B": []}
    tokens_equal = None
    for order in abba():
        toks = {}
        for arm in order:
            res = sp.profile(lm, prompts, steps, 4, lookahead=arm == "B")
            runs[arm].append(res["summary"]["step_ms"]["median"])
            toks[arm] = res["tokens"]
        if tokens_equal is None:
            tokens_equal = toks["A"] == toks["B"]
    d = decide(runs["A"], runs["B"])
    return {
        "item": 2, "name": "lookahead pipelining of pure decode steps (mx.async_eval)",
        "metric": "median decode step ms per run",
        "arms": {"A": "synchronous (lookahead off)", "B": "lookahead on"},
        "shape": {"batch": len(prompts), "prompt": len(prompts[0]), "steps": steps},
        "greedy_tokens_equal": tokens_equal,
        **d,
        "decision": "lookahead on" if d["b_wins"] and tokens_equal else "lookahead off",
    }  # fmt: skip


# item 3a
def _block(eng, cfg: dict, n: int) -> float:
    rn = eng.runner
    rn.span, rn.tg_scores, rn.tg_wsum = cfg["span"], cfg["tg_scores"], cfg["tg_wsum"]
    rows = sp.timed_steps(eng, n)
    return sp.quartiles([r["step_s"] * 1e3 for r in rows])["median"]


def item_kernel_tuning(lm, prompts, default: dict) -> dict:
    sweep_cfgs = {}
    for key, values in (("span", SPANS), ("tg_scores", TG_SCORES), ("tg_wsum", TG_WSUM)):
        for v in values:
            cfg = {**default, key: v}
            sweep_cfgs[f"{key}={v}"] = {"config": cfg, "vary": key}
    rounds, block, ab_block = 3, 6, 12
    new = 4 + rounds * block * len(sweep_cfgs) + 2 * ALTERNATIONS * ab_block + 8
    eng = sp.decoding_engine(lm, prompts, new)
    ctx0 = len(eng.seq(0).tokens)
    sp.timed_steps(eng, 4)
    samples: dict[str, list[float]] = {k: [] for k in sweep_cfgs}
    failed = {}
    for r in range(rounds):
        names = list(sweep_cfgs) if r % 2 == 0 else list(reversed(sweep_cfgs))
        for name in names:
            if name in failed:
                continue
            try:
                samples[name].append(_block(eng, sweep_cfgs[name]["config"], block))
            except Exception as e:  # noqa: BLE001 - a config the device refuses is recorded
                failed[name] = f"{type(e).__name__}: {e}"
    rows = {}
    for name, row in sweep_cfgs.items():
        if name in failed:
            continue
        rows[name] = {**row, "blocks_ms": samples[name], "median_ms": sp.quartiles(
            samples[name])["median"]}  # fmt: skip
    cand = {k: best_value(rows, k) for k in ("span", "tg_scores", "tg_wsum")}
    runs = {"A": [], "B": []}
    for order in abba():
        for arm in order:
            runs[arm].append(_block(eng, default if arm == "A" else cand, ab_block))
    _block(eng, default, 1)
    ctx1 = len(eng.seq(0).tokens)
    del eng
    d = decide(runs["A"], runs["B"])
    same = cand == default
    return {
        "name": "SPAN and threadgroup sizes of the block-table kernel",
        "metric": "median decode step ms per block of steps",
        "shape": {"batch": len(prompts), "prompt": len(prompts[0]), "context_range": [ctx0,
                  ctx1]},  # fmt: skip
        "sweep": {"rounds": rounds, "block_steps": block, "rows": rows, "failed": failed},
        "arms": {"A": default, "B": cand},
        "candidate_equals_default": same,
        **d,
        "decision": cand if (d["b_wins"] and not same) else default,
    }


# item 3b
def item_kernel_max_q(current: int, calls: int = 20) -> dict:
    import mlx.core as mx

    from slipstream.backend_mlx.attention import gather_attention, paged_attention
    from slipstream.core import tuning

    hq, nkv, d, bs, b, t = 16, 8, 128, 16, 8, 1024
    rng = mx.random.key(0)
    nblocks = b * t // bs + 8
    k1, k2, k3 = mx.random.split(rng, 3)
    kpool = mx.random.normal((nkv, nblocks * bs, d), key=k1).astype(mx.bfloat16)
    vpool = mx.random.normal((nkv, nblocks * bs, d), key=k2).astype(mx.bfloat16)
    perm = mx.random.permutation(nblocks, key=k3)[: b * t // bs].reshape(b, t // bs)
    table = perm.astype(mx.int32)
    lens = mx.full((b,), t, dtype=mx.int32)
    mx.eval(kpool, vpool, table)
    scale = d**-0.5
    tune = {"span": tuning.KERNEL_SPAN, "tg_scores": tuning.KERNEL_TG_SCORES,
            "tg_wsum": tuning.KERNEL_TG_WSUM}  # fmt: skip

    def run(arm: str, q: mx.array) -> float:
        times = []
        for _ in range(calls):
            t0 = time.perf_counter()
            if arm == "B":
                o = paged_attention(q, kpool, vpool, table, lens, block_size=bs, scale=scale,
                                    **tune)  # fmt: skip
            else:
                o = gather_attention(q, kpool, vpool, table, lens, block_size=bs, scale=scale)
            mx.eval(o)
            times.append((time.perf_counter() - t0) * 1e3)
        return sp.quartiles(times)["median"]

    per_qn = {}
    for qn in QNS:
        q = mx.random.normal((b, qn, hq, d), key=mx.random.key(qn)).astype(mx.bfloat16)
        mx.eval(q)
        run("A", q), run("B", q)  # compile and warm both
        runs = {"A": [], "B": []}
        for order in abba():
            for arm in order:
                runs[arm].append(run(arm, q))
        per_qn[qn] = decide(runs["A"], runs["B"])
    new = pick_kernel_max_q(current, per_qn)
    return {
        "name": "kernel_max_q (bfloat16 pool)",
        "metric": "median attention call ms per run of 20 calls (eval each call)",
        "arms": {"A": "batched gather plus SDPA", "B": "block-table kernel"},
        "shape": {"batch": b, "context": t, "heads": [hq, nkv], "head_dim": d, "block_size": bs},
        "per_qn": {str(k): v for k, v in per_qn.items()},
        "current": current,
        "decision": new,
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=256, help="item 2 prompt tokens")
    ap.add_argument("--steps", type=int, default=32, help="item 2 timed steps per run")
    ap.add_argument("--kernel-prompt", type=int, default=1024, help="item 3a prompt tokens")
    ap.add_argument("--only", default="2,3", help="items to run")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    only = set(args.only.split(","))

    import mlx.core as mx

    from slipstream.backend_mlx.attention import default_kernel_max_q
    from slipstream.backend_mlx.loader import load_model
    from slipstream.core import tuning

    start = benv.snapshot()
    t0 = time.perf_counter()
    lm = load_model(args.model)
    out: dict = {
        "bench": "perf_ab", "provisional": True, "date": date.today().isoformat(),
        "model": args.model, "weight_dtype": str(lm.dtype).replace("mlx.core.", ""),
        "rule": "ABBA over 5 alternations; B wins if its median is lower and the IQRs do not "
                "overlap",
        "item1_step_profile": "results/provisional/step_profile.json",
        "items": {},
    }  # fmt: skip
    if "2" in only:
        prompts = sp.batch_prompts(args.model, args.batch, args.prompt)
        sp.profile(lm, prompts[:2], 6, 2, lookahead=True)  # compile
        out["items"]["2"] = item_lookahead(lm, prompts, args.steps)
        print_item2(out["items"]["2"])
        mx.clear_cache()
    if "3" in only:
        default = {"span": tuning.KERNEL_SPAN, "tg_scores": tuning.KERNEL_TG_SCORES,
                   "tg_wsum": tuning.KERNEL_TG_WSUM}  # fmt: skip
        prompts = sp.batch_prompts(args.model, args.batch, args.kernel_prompt)
        a = item_kernel_tuning(lm, prompts, default)
        mx.clear_cache()
        b = item_kernel_max_q(default_kernel_max_q(mx.bfloat16))
        out["items"]["3"] = {"item": 3, "span_threadgroup": a, "kernel_max_q": b,
                             "decision": {**a["decision"], "kernel_max_q_bfloat16":
                                          b["decision"]}}  # fmt: skip
        print_item3(out["items"]["3"])
    out["mlx_peak_bytes"] = int(mx.get_peak_memory())
    out["wall_s"] = time.perf_counter() - t0
    out["env"] = {"static": benv.static_info(), "start": start, "end": benv.snapshot()}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out} (PROVISIONAL)")
    return 0


def _arm_line(d: dict) -> str:
    a, b = d["A"], d["B"]
    return (f"A median {a['median']:.3f} IQR [{a['q1']:.3f}, {a['q3']:.3f}]; "
            f"B median {b['median']:.3f} IQR [{b['q1']:.3f}, {b['q3']:.3f}]; "
            f"B/A {d['ratio_b_over_a']:.3f}, overlap {d['iqr_overlap']}, B wins {d['b_wins']}")


def print_item2(it: dict) -> None:
    print(f"item 2 lookahead ({it['metric']}): {_arm_line(it)}; tokens equal "
          f"{it['greedy_tokens_equal']} -> {it['decision']}")  # fmt: skip


def print_item3(it: dict) -> None:
    a, b = it["span_threadgroup"], it["kernel_max_q"]
    for name, row in a["sweep"]["rows"].items():
        print(f"  sweep {name:14s} median step {row['median_ms']:.3f} ms")
    for name, err in a["sweep"]["failed"].items():
        print(f"  sweep {name:14s} failed: {err}")
    print(f"item 3a span/threadgroups default {a['arms']['A']} vs candidate {a['arms']['B']}: "
          f"{_arm_line(a)} -> {a['decision']}")  # fmt: skip
    for qn, d in b["per_qn"].items():
        print(f"item 3b QN {qn} gather (A) vs kernel (B): {_arm_line(d)}")
    print(f"item 3b kernel_max_q bfloat16: {b['current']} -> {b['decision']}")


if __name__ == "__main__":
    raise SystemExit(main())
