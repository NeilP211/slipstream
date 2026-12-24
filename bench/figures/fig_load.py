"""F3: TTFT and time per output token against request rate on the B3 open-loop workload.

    uv run python bench/figures/fig_load.py --results results/provisional --out DIR

p50 and p99 come from each rate's request records (failures count as misses), with bootstrap
95% intervals of 1,000 resamples. Horizontal lines are the SLO levels; the shaded span is each
configuration's sustained-rate bracket [r_pass, r_fail) at the headline level from the verdict.
Rates measured on an invalid run (fewer than 99% full-length outputs) are not drawn; the small
print lists them, the brackets that failed confirmation, and the memory and swap flags.
"""

from __future__ import annotations

import math
from pathlib import Path

import figlib as fl

SLO_TTFT = (1.0, 2.0, 4.0)
SLO_TPOT = 0.1
HEADLINE = "2.0"


def color_of(cfg: str) -> str:
    if cfg.startswith("slipstream-gather"):
        return fl.COLORS["slipstream-gather"]
    if cfg.startswith("slipstream"):
        return fl.COLORS["slipstream-kernel"]
    if cfg.startswith("mlx_lm"):
        return fl.COLORS["mlx_lm"]
    return fl.COLORS["llama-server"]


def rate_stats(rate_file: dict) -> dict:
    recs = rate_file["records"]
    ttft = [r["ttft_s"] if r["ok"] and r["ttft_s"] is not None else math.inf for r in recs]
    tpot = [r["tpot_s"] for r in recs if r["ok"] and r.get("tpot_s") is not None]
    out = {"rate": rate_file["rate"], "n": len(recs)}
    for name, xs in (("ttft", ttft), ("tpot", tpot)):
        for q in (50, 99):
            out[f"{name}_p{q}"] = fl.percentile(xs, q)
            out[f"{name}_p{q}_ci"] = fl.bootstrap_ci(xs, q)
    return out


def data(results: Path) -> tuple[dict, dict, dict[str, dict]]:
    pts = fl.load_points(results, "b3")
    series = {}
    for name in sorted(pts):
        if name.startswith("search-"):
            rates = fl.load_rates(results, "b3", name)
            series[name[len("search-"):]] = [rate_stats(r) for r in rates
                                             if r.get("valid") is not False]  # fmt: skip
    sustained = (pts.get("verdict") or {}).get("result", {}).get("sustained", {})
    return series, sustained, pts


def small_print(results: Path, series: dict, sustained: dict, pts: dict[str, dict]) -> list[str]:
    out = []
    for cfg in series:
        bad = fl.invalid_rates(results, "b3", cfg)
        if bad:
            out.append(f"Not drawn, {cfg}: under 99% full-length outputs at "
                       + ", ".join(f"{r:g} req/s ({100 * f:.0f}%)" for r, f in sorted(bad.items())))
        problem = fl.bracket_problem((sustained.get(cfg) or {}).get(HEADLINE), bad)
        if problem and problem.startswith("unconfirmed"):
            out.append(f"{cfg} {problem}")
    return out + [f"Flag, {line}" for line in fl.run_flags(pts)]


def _err(st: dict, key: str) -> tuple[float, float]:
    v, ci = st[key], st[f"{key}_ci"]
    if v is None or ci is None or math.isinf(v):
        return 0.0, 0.0
    hi = ci[1] if not math.isinf(ci[1]) else v
    return max(0.0, v - ci[0]), max(0.0, hi - v)


def make(results: Path, out: Path) -> list[Path]:
    series, sustained, pts = data(results)
    fig, axes = fl.new_figure(ncols=2, w=5.4)
    ax_t, ax_p = axes[0]
    if not series:
        fl.no_data(ax_t, "no B3 rate searches")
        fl.no_data(ax_p, "no B3 rate searches")
    for cfg, stats in series.items():
        if not stats:
            continue
        c = color_of(cfg)
        ls = ":" if cfg.endswith("default") else "-"
        rates = [s["rate"] for s in stats]
        for ax, metric in ((ax_t, "ttft"), (ax_p, "tpot")):
            for q, alpha, mk in ((99, 1.0, "o"), (50, 0.5, "s")):
                key = f"{metric}_p{q}"
                ys = [s[key] if s[key] is not None and not math.isinf(s[key]) else math.nan
                      for s in stats]  # fmt: skip
                errs = list(zip(*[_err(s, key) for s in stats], strict=True))
                ax.errorbar(rates, ys, yerr=errs, color=c, ls=ls, marker=mk, ms=3, capsize=2,
                            alpha=alpha, label=f"{cfg} p{q}")  # fmt: skip
        br = (sustained.get(cfg) or {}).get(HEADLINE) or {}
        if br.get("r_pass") is not None:
            right = br["r_fail"] if br.get("r_fail") is not None else br["r_pass"] * 1.05
            ax_t.axvspan(br["r_pass"], right, color=c, alpha=0.12)
    for s in SLO_TTFT:
        ax_t.axhline(s, color=fl.COLORS["grey"], lw=0.8, ls="--")
    ax_p.axhline(SLO_TPOT, color=fl.COLORS["grey"], lw=0.8, ls="--")
    for ax, ylabel in ((ax_t, "time to first token (s)"),
                       (ax_p, "time per output token (s)")):  # fmt: skip
        ax.set_xscale("log", base=2)
        ax.get_xaxis().set_major_formatter("{x:g}")
        ax.set_xlabel("offered request rate (req/s)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
    if series:
        ax_t.set_yscale("log")
        ax_t.set_ylim(top=2000)  # room for the legend above the curves
        ax_t.legend(fontsize=6, ncol=2, loc="upper left")
    wl = next((p["result"]["workload"] for p in pts.values()
               if "workload" in p.get("result", {})), {})  # fmt: skip
    note = (f"BurstGPT conversation-log lengths (GPT token counts used as lengths in "
             f"the model tokenizer), prompts clipped to {wl.get('prompt_clip')}, outputs to "
             f"{wl.get('output_clip')}, seed {wl.get('seed')}; dashed lines: SLO levels; shaded: "
             f"sustained bracket at p99 TTFT 2 s")  # fmt: skip
    fl.footer(fig, [note, *small_print(results, series, sustained, pts)])
    return fl.save_figure(fig, out, "F3_load", "F3 latency against request rate (B3, HTTP)",
                          fl.provisional(pts.values()))  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
