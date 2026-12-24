"""Shared helpers for the figure and table scripts: finding and loading result points,
bootstrap intervals, the PROVISIONAL stamp, colours, and file writing.

Result layout (bench/run.py): `<results>/<size>/<bench>/<point>.json`, with per-rate files
of a rate search in `<results>/<size>/<bench>/<point>/rate-<r>.json`. `<size>` is `full` for
the quiet passes and `smoke` during development; `full` wins when both exist.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections.abc import Callable, Iterable
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]

# Okabe-Ito, a colourblind-safe set; one colour per engine everywhere.
COLORS = {
    "slipstream-kernel": "#0072B2",
    "slipstream-gather": "#56B4E9",
    "mlx_lm": "#D55E00",
    "llama-server": "#009E73",
    "other": "#CC79A7",
    "grey": "#999999",
    "yellow": "#E69F00",
}
ENGINE_LABELS = {
    "slipstream-kernel": "slipstream (kernel)",
    "slipstream-gather": "slipstream (gather)",
    "mlx_lm": "mlx-lm",
    "llama-server": "llama.cpp server",
}
STAMP = "PROVISIONAL"
STAMP_NOTE = ("PROVISIONAL: measured while other work shared the machine; not a final number.")


def size_dir(results: Path) -> Path:
    for size in ("full", "smoke"):
        if (results / size).is_dir():
            return results / size
    return results


def load_points(results: Path, bench: str) -> dict[str, dict]:
    """Point JSONs of one benchmark, keyed by point name (files only, not rate folders)."""
    d = size_dir(results) / bench
    if not d.is_dir():
        return {}
    return {p.stem: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}


def all_points(results: Path) -> dict[str, dict]:
    """Every point JSON of every benchmark, keyed by `<bench>/<point>`."""
    sd = size_dir(results)
    benches = sorted(d.name for d in sd.iterdir() if d.is_dir()) if sd.is_dir() else []
    return {f"{b}/{n}": p for b in benches for n, p in load_points(results, b).items()}


def load_rates(results: Path, bench: str, point: str) -> list[dict]:
    """Per-rate files of one rate search, sorted by rate."""
    d = size_dir(results) / bench / point
    files = [json.loads(p.read_text()) for p in d.glob("rate-*.json")] if d.is_dir() else []
    return sorted(files, key=lambda r: r["rate"])


def invalid_rates(results: Path, bench: str, cfg: str) -> dict[float, float]:
    """{rate: lowest full-length fraction} of the rates of one configuration that the validity
    rule excludes (fewer than 99% of requests with full-length output), over its rate search and
    its confirmation runs."""
    d = size_dir(results) / bench
    out: dict[float, float] = {}
    for name in [f"search-{cfg}", *(p.name for p in sorted(d.glob(f"confirm-{cfg}-rep*")))]:
        for r in load_rates(results, bench, name):
            if r.get("valid") is False:
                f = r["full_length_fraction"]
                out[r["rate"]] = min(f, out.get(r["rate"], f))
    return out


def bracket_problem(b: dict | None, invalid: dict[float, float]) -> str | None:
    """Why a sustained-rate bracket is not a result: `invalid: ...` when an end was measured on
    an invalid run, `unconfirmed: ...` when its pass rate failed the confirmation runs."""
    b = b or {}
    for r in (b.get("r_pass"), b.get("r_fail")):
        if r in invalid:
            return (f"invalid: only {100 * invalid[r]:.0f}% of requests came back full length in "
                    f"the worst run at {r:.3f} req/s (needs 99%)")  # fmt: skip
    if b.get("confirm_pass_rate_passed") is False:
        p99 = b["confirm"]["r_pass"]["pooled"]["p99_ttft_s"]
        return (f"unconfirmed: {b['r_pass']:.3f} req/s failed its confirmation runs (pooled p99 "
                f"TTFT {fmt(p99)} s)")  # fmt: skip
    return None


def run_flags(points: dict[str, dict]) -> list[str]:
    """One line per configuration (repetitions, search and confirmation together) that has a
    point above its process memory limit or a point during which swap use grew."""
    groups: dict[str, list[dict]] = {}
    for name, p in points.items():
        groups.setdefault(re.sub(r"(search|confirm)-|-rep\d+$", "", name), []).append(p)
    lines = []
    for name, pts in sorted(groups.items()):
        parts = []
        over = [p["memory"] for p in pts if (p.get("memory") or {}).get("under_limit") is False]
        if over:
            gib = [m["max_process_bytes"] / 2**30 for m in over]
            parts.append(f"over the {over[0]['limit_bytes'] / 2**30:.2f} GiB process limit in "
                         f"{len(over)} of {len(pts)} points ({min(gib):.2f} to {max(gib):.2f} "
                         f"GiB)")  # fmt: skip
        swap = [(p.get("environment") or {}).get("swap_growth_mb") or 0 for p in pts]
        if max(swap) > 0:
            parts.append(f"swap grew in {sum(x > 0 for x in swap)} of {len(pts)} points (up to "
                         f"{max(swap):.0f} MB)")  # fmt: skip
        if parts:
            lines.append(f"{name}: " + ", ".join(parts))
    return lines


def provisional(points: Iterable[dict]) -> bool:
    """True unless every input point says `provisional: false` (an empty input counts as
    provisional, so a figure without data is never presented as final)."""
    pts = list(points)
    return not pts or any(p.get("provisional", True) is not False for p in pts)


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile, the load client's definition; inf (a miss) sorts last."""
    if not xs:
        return None
    s = sorted(xs)
    return s[max(0, math.ceil(q / 100 * len(s)) - 1)]


def bootstrap_ci(xs: list[float], q: float, n: int = 1000, seed: int = 0,
                 level: float = 0.95) -> tuple[float, float] | None:  # fmt: skip
    """Percentile bootstrap interval of the nearest-rank q-th percentile (section 7: 1,000
    resamples). Misses stay in as inf, so an interval end can be inf."""
    if not xs:
        return None
    a = np.asarray(xs, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    s = np.sort(a[idx], axis=1)
    k = max(0, math.ceil(q / 100 * len(a)) - 1)
    stats = np.sort(s[:, k])
    lo = stats[int(math.floor((1 - level) / 2 * n))]
    hi = stats[min(n - 1, int(math.ceil((1 + level) / 2 * n)) - 1)]
    return float(lo), float(hi)


def median(xs: Iterable[float]) -> float | None:
    v = [x for x in xs if x is not None]
    return float(np.median(v)) if v else None


def fmt(x: float | None, digits: int = 2, pct: bool = False) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    if pct:
        return f"{100 * x:+.{digits}f}%"
    return f"{x:.{digits}f}"


def md_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def write_table(out: Path, name: str, title: str, body: str, is_prov: bool,
                notes: list[str] = ()) -> Path:  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    if is_prov:
        parts.append(f"**{STAMP_NOTE}**\n")
    parts.append(f"## {title}\n")
    parts.append(body + "\n")
    parts += [f"- {n}" for n in notes]
    path = out / f"{name}.md"
    path.write_text("\n".join(parts).rstrip() + "\n")
    return path


def new_figure(ncols: int = 1, nrows: int = 1, w: float = 5.0, h: float = 3.6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(nrows, ncols, figsize=(w * ncols, h * nrows), squeeze=False)
    return fig, axes


def save_figure(fig, out: Path, name: str, title: str, is_prov: bool) -> list[Path]:
    """Writes `<name>.pdf` and `<name>.png`. A provisional figure carries the stamp in its
    title and as a large light watermark, so it cannot be mistaken for a final one."""
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"{STAMP}: {title}" if is_prov else title, fontsize=11)
    if is_prov:
        fig.text(0.5, 0.5, STAMP, fontsize=60, color="#bbbbbb", alpha=0.35, ha="center",
                 va="center", rotation=25, zorder=0)  # fmt: skip
    fig.tight_layout()
    paths = [out / f"{name}.pdf", out / f"{name}.png"]
    fig.savefig(paths[0], metadata={"CreationDate": None, "Creator": None, "Producer": None})
    fig.savefig(paths[1], dpi=150, metadata={"Software": None})
    plt.close(fig)
    return paths


def footer(fig, lines: list[str]) -> None:
    """Small print under the axes, one entry per line, growing the figure to make room."""
    if lines:
        w, h = fig.get_size_inches()
        fig.set_size_inches(w, h + 0.12 * len(lines))
        fig.supxlabel("\n".join(lines), fontsize=6, x=0.01, ha="left")


def no_data(ax, msg: str) -> None:
    ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=9, wrap=True,
            transform=ax.transAxes)  # fmt: skip
    ax.set_xticks([])
    ax.set_yticks([])


def cli(make: Callable[[Path, Path], list[Path]], doc: str) -> None:
    ap = argparse.ArgumentParser(description=doc.splitlines()[0])
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "provisional")
    ap.add_argument("--out", type=Path, default=ROOT / ".scratch" / "figs")
    a = ap.parse_args()
    for p in make(a.results, a.out):
        print(p)
