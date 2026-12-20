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

Performance pass B (`--only 4,5`, written into the same JSON, keeping items already there):

Item 4, fused speculative iteration: the step-by-step iteration (A: K draft evals, one verify
eval, one accept eval for sampled rows) against a fused one (B). Each run builds a fresh
speculative engine (`--target` with `--draft`, K = `--spec-k`), prefills `--batch` wikitext
prompts of `--prompt` tokens, drops 4 iterations and times the next `--spec-iters`; the metric
is the median iteration ms. Candidate `tail` (the last draft step, verify and accept in one
graph) runs greedy and at temperature 0.8; `full` (the whole iteration in one graph) runs
greedy only, because it fails the pool guard (tests/metal/test_spec_one_graph.py: MLX copies
the draft pool when it is written K times in one eval), so it is recorded but cannot be
adopted. A candidate is adopted only if it wins at every temperature it ran and passes the
guard. Both arms must give the same tokens (checked on the first pair of runs).

Item 5, float16 weights: the checkpoint's bfloat16 weights (A, bfloat16 pool) against the
same weights cast to float16 (B, float16 pool, its default), decode steps as in item 2. The
models are loaded one at a time (reloaded when the arm changes) to stay under the memory
budget. Overflow check first: the float16 model runs the 8 wikitext prompts of the logits
oracle (64 to 512 tokens) through the contiguous reference path, and the largest absolute
value of every intermediate of each layer (projections, attention output, residual stream,
MLP gate, up, product and down) must stay below 3e4, all finite. float16 is adopted only if
it wins the A/B and passes the overflow check.

Item 6, `--spec-k auto`: not built (the first thing to cut); recorded as skipped.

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
sys.path.insert(0, str(ROOT / "tools"))

import env as benv  # noqa: E402
import step_profile as sp  # noqa: E402

ALTERNATIONS = 5
SPANS = (2, 4, 8, 16)
TG_SCORES = (32, 64, 128, 256)
TG_WSUM = (32, 64, 128)
QNS = (2, 3, 4, 5)
OVERFLOW_LIMIT = 3e4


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


def overflow_verdict(per_layer: list[float], finite: bool, limit: float = OVERFLOW_LIMIT) -> dict:
    worst = max(range(len(per_layer)), key=lambda i: per_layer[i])
    m = per_layer[worst]
    return {"limit": limit, "max": m, "worst_layer": worst, "finite": finite,
            "passed": finite and m < limit}  # fmt: skip


def fp16_decision(ab: dict, overflow: dict) -> str:
    return "float16 weights" if ab["b_wins"] and overflow["passed"] else "bfloat16 weights"


def spec_graph_decision(candidate: str, abs_: list[dict], guard_passed: bool) -> str:
    return candidate if guard_passed and all(d["b_wins"] for d in abs_) else "steps"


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


# item 4
def spec_run(target, draft, prompts, k: int, graph: str, temperature: float, iters: int,
             warmup: int = 4) -> dict:  # fmt: skip
    import inproc
    import mlx.core as mx

    from slipstream.backend_mlx.loader import build_engine
    from slipstream.core.scheduler import Request

    new = (warmup + iters + 4) * (k + 1)
    nblocks = inproc.pool_blocks([len(p) for p in prompts], new + k + 1, inproc.BLOCK_SIZE)
    eng = build_engine(target, nblocks, block_size=inproc.BLOCK_SIZE, evict="none",
                       cache_mb=inproc.CACHE_MB, draft=draft, spec_k=k, spec_graph=graph,
                       max_prefill_segments=len(prompts))  # fmt: skip
    kw = {"temperature": temperature, "seed": 7} if temperature > 0 else {}
    for i, p in enumerate(prompts):
        eng.submit(Request(i, p, new, eos_ids=target.eos_ids, ignore_eos=True, **kw))
    while not all((s := eng.seq(i)) is not None and s.generated for i in range(len(prompts))):
        eng.step()
    sp.timed_steps(eng, warmup)
    rows = sp.timed_steps(eng, iters)
    res = {"median_ms": sp.quartiles([r["step_s"] * 1e3 for r in rows])["median"],
           "tokens": [list(eng.seq(i).generated) for i in range(len(prompts))],
           "fused_iterations": eng.spec.one_graph_iterations,
           "accepted": eng.spec.accepted, "proposed": eng.spec.proposed}  # fmt: skip
    del eng
    mx.clear_cache()
    return res


def spec_ab(target, draft, prompts, k: int, graph: str, temperature: float, iters: int) -> dict:
    runs = {"A": [], "B": []}
    tokens_equal = None
    acc = {}
    for order in abba():
        toks = {}
        for arm in order:
            r = spec_run(target, draft, prompts, k, "steps" if arm == "A" else graph,
                         temperature, iters)  # fmt: skip
            runs[arm].append(r["median_ms"])
            toks[arm] = r["tokens"]
            acc[arm] = (r["accepted"], r["proposed"], r["fused_iterations"])
        if tokens_equal is None:
            tokens_equal = toks["A"] == toks["B"]
    d = decide(runs["A"], runs["B"])
    return {"temperature": temperature, "greedy" if temperature == 0 else "sampled": True,
            "tokens_equal": tokens_equal, "accepted_proposed_fused_last_run": acc,
            **d}  # fmt: skip


def item_spec_graph(target, draft, prompts, k: int, iters: int) -> dict:
    spec_run(target, draft, prompts[:2], k, "tail", 0.8, 3)  # compile every path
    spec_run(target, draft, prompts[:2], k, "full", 0.0, 3)
    tail = [spec_ab(target, draft, prompts, k, "tail", t, iters) for t in (0.0, 0.8)]
    full = [spec_ab(target, draft, prompts, k, "full", 0.0, iters)]
    tail_ok = all(d["tokens_equal"] for d in tail)
    dec = spec_graph_decision("tail", tail, guard_passed=True) if tail_ok else "steps"
    return {
        "item": 4, "name": "fused speculative iteration (one graph, one eval)",
        "metric": "median speculative iteration ms per run",
        "arms": {"A": "steps: K draft evals, verify eval, accept eval",
                 "B_tail": "tail: K-1 draft evals, then last draft step + verify + accept in "
                           "one graph",
                 "B_full": "full: whole iteration in one graph"},
        "shape": {"target": target.name, "draft": draft.name, "spec_k": k,
                  "weight_dtype": str(target.dtype).replace("mlx.core.", ""),
                  "batch": len(prompts), "prompt": len(prompts[0]), "iterations": iters},
        "pool_guard": {"tail": "passes (tests/metal/test_spec_one_graph.py)",
                       "full": "fails: the draft pool is copied when written K times in one "
                               "eval (tests/metal/test_spec_one_graph.py)"},
        "tail": tail, "full": full,
        "decision": dec,
    }  # fmt: skip


# item 5
def layer_maxabs(model, tokens: list[int]) -> tuple[list[float], bool]:
    """Largest absolute value of every intermediate of each layer for one prompt run through
    the contiguous reference path (the same ops as the paged path, batch 1)."""
    import mlx.core as mx

    from slipstream.backend_mlx.attention import contiguous_attention
    from slipstream.backend_mlx.model import _linear, _swiglu

    c = model.cfg
    kv = model.new_cache()
    x = model.embed[mx.array(tokens, dtype=mx.int32)]
    pos = mx.arange(len(tokens), dtype=mx.int32)
    out, finite = [], True
    for i, L in enumerate(model.layers):
        h = mx.fast.rms_norm(x, L["input_layernorm.weight"], c.rms_norm_eps)
        raw = [_linear(h, L[f"self_attn.{n}_proj.weight"], L.get(f"self_attn.{n}_proj.bias"))
               for n in "qkv"]  # fmt: skip
        q, k, v = model._qkv(L, x, pos)
        kk, vv = kv.append(i, k, v)
        o = contiguous_attention(q, kk, vv, model.scale)
        a = _linear(o, L["self_attn.o_proj.weight"])
        x1 = x + a
        h2 = mx.fast.rms_norm(x1, L["post_attention_layernorm.weight"], c.rms_norm_eps)
        g = _linear(h2, L["mlp.gate_proj.weight"])
        u = _linear(h2, L["mlp.up_proj.weight"])
        m = _swiglu(g, u)
        dn = _linear(m, L["mlp.down_proj.weight"])
        x = x1 + dn
        ts = [*raw, q, k, v, o, a, x1, g, u, m, dn, x]
        mx_abs = mx.max(mx.stack([mx.max(mx.abs(t.astype(mx.float32))) for t in ts]))
        fin = mx.all(mx.stack([mx.all(mx.isfinite(t)) for t in ts]))
        mx.eval(mx_abs, fin, x, *kv.arrays())
        out.append(float(mx_abs.item()))
        finite = finite and bool(fin.item())
    return out, finite


def item_fp16(model_name: str, prompts, steps: int) -> dict:
    import inproc
    import make_oracle
    import mlx.core as mx

    from slipstream.backend_mlx.loader import load_model

    lm = load_model(model_name, "float16")
    oracle_prompts = make_oracle.prompt_windows(inproc.wikitext_ids(model_name))
    per_prompt = [layer_maxabs(lm.model, p) for p in oracle_prompts]
    per_layer = [max(pp[0][i] for pp in per_prompt) for i in range(len(per_prompt[0][0]))]
    overflow = overflow_verdict(per_layer, all(pp[1] for pp in per_prompt))
    overflow.update(per_layer=per_layer, prompt_lengths=[len(p) for p in oracle_prompts])
    del lm
    mx.clear_cache()
    runs = {"A": [], "B": []}
    toks: dict[str, list] = {}
    cur = None
    for order in abba():
        for arm in order:
            want = "bfloat16" if arm == "A" else "float16"
            if cur is None or cur[0] != want:
                cur = None
                mx.clear_cache()
                cur = (want, load_model(model_name, want))
                sp.profile(cur[1], prompts[:2], 4, 2)  # compile for this dtype
            res = sp.profile(cur[1], prompts, steps, 4)
            runs[arm].append(res["summary"]["step_ms"]["median"])
            toks.setdefault(arm, res["tokens"])
    cur = None
    mx.clear_cache()
    d = decide(runs["A"], runs["B"])
    a, b = toks["A"], toks["B"]
    same = sum(x == y for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True))
    total = sum(len(r) for r in a)
    first = [next((i for i, (x, y) in enumerate(zip(ra, rb, strict=True)) if x != y), None)
             for ra, rb in zip(a, b, strict=True)]  # fmt: skip
    return {
        "item": 5, "name": "float16 weight cast with an overflow check",
        "metric": "median decode step ms per run",
        "arms": {"A": "bfloat16 weights, bfloat16 pool", "B": "float16 weights, float16 pool"},
        "shape": {"batch": len(prompts), "prompt": len(prompts[0]), "steps": steps},
        "overflow": overflow,
        "greedy_tokens": {"equal": same, "total": total, "first_difference_per_request": first},
        **d,
        "decision": fp16_decision(d, overflow),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default="qwen3-0.6b")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--prompt", type=int, default=256, help="item 2 prompt tokens")
    ap.add_argument("--steps", type=int, default=32, help="item 2 timed steps per run")
    ap.add_argument("--kernel-prompt", type=int, default=1024, help="item 3a prompt tokens")
    ap.add_argument("--target", default="smol360", help="item 4 target model")
    ap.add_argument("--draft", default="smol135", help="item 4 draft model")
    ap.add_argument("--spec-k", type=int, default=4, help="item 4 draft tokens per iteration")
    ap.add_argument("--spec-iters", type=int, default=24, help="item 4 timed iterations per run")
    ap.add_argument("--only", default="2,3", help="items to run (2, 3, 4, 5)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    only = set(args.only.split(","))

    import mlx.core as mx

    from slipstream.backend_mlx.attention import default_kernel_max_q
    from slipstream.backend_mlx.loader import load_model
    from slipstream.core import tuning

    start = benv.snapshot()
    t0 = time.perf_counter()
    if only <= {"4", "5"}:
        return main_pass_b(args, only, start, t0)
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


def main_pass_b(args, only: set[str], start: dict, t0: float) -> int:
    """Items 4 and 5, added to the JSON at `--out` (items already there are kept)."""
    import mlx.core as mx

    from slipstream.backend_mlx.loader import load_model

    path = Path(args.out)
    out = json.loads(path.read_text()) if path.exists() else {
        "bench": "perf_ab", "provisional": True, "items": {}}  # fmt: skip
    pass_b: dict = {"date": date.today().isoformat(), "provisional": True}
    if "4" in only:
        target, draft = load_model(args.target), load_model(args.draft)
        prompts = sp.batch_prompts(args.target, args.batch, args.prompt)
        out["items"]["4"] = item_spec_graph(target, draft, prompts, args.spec_k, args.spec_iters)
        print_item4(out["items"]["4"])
        del target, draft
        mx.clear_cache()
    if "5" in only:
        prompts = sp.batch_prompts(args.model, args.batch, args.prompt)
        out["items"]["5"] = item_fp16(args.model, prompts, args.steps)
        print_item5(out["items"]["5"])
    out["items"]["6"] = {
        "item": 6, "name": "--spec-k auto", "skipped": True,
        "reason": "stretch item, first to cut; not built in this pass",
    }  # fmt: skip
    pass_b["mlx_peak_bytes"] = int(mx.get_peak_memory())
    pass_b["wall_s"] = time.perf_counter() - t0
    pass_b["env"] = {"static": benv.static_info(), "start": start, "end": benv.snapshot()}
    out["pass_b"] = pass_b
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {args.out} (PROVISIONAL)")
    return 0


def print_item4(it: dict) -> None:
    for name in ("tail", "full"):
        for d in it[name]:
            print(f"item 4 {name} T={d['temperature']} steps (A) vs {name} (B): {_arm_line(d)}; "
                  f"tokens equal {d['tokens_equal']}")  # fmt: skip
    print(f"item 4 decision: spec_graph {it['decision']}")


def print_item5(it: dict) -> None:
    o = it["overflow"]
    print("item 5 float16 overflow check, largest |activation| per layer over 8 wikitext "
          "prompts: " + ", ".join(f"{v:.0f}" for v in o["per_layer"]))  # fmt: skip
    print(f"item 5 overflow: max {o['max']:.1f} at layer {o['worst_layer']} (limit "
          f"{o['limit']:.0f}), finite {o['finite']} -> passed {o['passed']}")  # fmt: skip
    g = it["greedy_tokens"]
    print(f"item 5 bf16 (A) vs fp16 (B) weights: {_arm_line(it)}; greedy tokens equal "
          f"{g['equal']}/{g['total']} -> {it['decision']}")  # fmt: skip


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
