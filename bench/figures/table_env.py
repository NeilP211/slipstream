"""T3: environment of a result set: hardware, OS, versions, power, thermal, load, swap, and the
pinned model and data revisions with their checksums.

    uv run python bench/figures/table_env.py --results results/provisional --out DIR

Machine rows come from the environment block of every point JSON (values that differ between
points are listed together); revisions and sha256 come from models.toml.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import figlib as fl


def _set(vals) -> str:
    v = sorted({str(x) for x in vals if x is not None})
    return ", ".join(v) if v else "n/a"


def machine_rows(points: dict[str, dict]) -> list[list[str]]:
    envs = [p["environment"] for p in points.values() if p.get("environment")]
    st = [e.get("static", {}) for e in envs]
    snaps = [e[k] for e in envs for k in ("start", "end") if e.get(k)]
    load1 = [s["loadavg"][0] for s in (e.get("start") for e in envs) if s and s.get("loadavg")]
    gib = [x["ram_bytes"] / 2**30 for x in st if x.get("ram_bytes")]
    throttled = sum(1 for s in snaps if (s.get("therm") or {}).get("throttled"))
    swap_up = sum(1 for e in envs if (e.get("swap_growth_mb") or 0) > 0)
    quiet = [p.get("quiet_gate") for p in points.values()]
    gated = [q for q in quiet if q]
    above = sum(1 for q in gated if (q.get("load_at_start") or 0) > 1.0)
    return [
        ["Chip", _set(x.get("chip") for x in st)],
        ["RAM (GiB)", _set(f"{g:g}" for g in gib)],
        ["CPU cores", _set(x.get("cpu_count") for x in st)],
        ["macOS", _set(x.get("macos") for x in st)],
        ["Python", _set(x.get("python") for x in st)],
        ["MLX", _set(x.get("mlx") for x in st)],
        ["mlx-lm", _set(x.get("mlx_lm") for x in st)],
        ["Git commit of the runs", _set(x.get("git_sha") for x in st)],
        ["Points run from a tree with uncommitted changes",
         f"{sum(1 for x in st if x.get('git_dirty'))} of {len(st)}"],
        ["Power source", _set((s.get("power") or {}).get("source") for s in snaps)],
        ["Low power mode", _set((s.get("power") or {}).get("low_power_mode") for s in snaps)],
        ["Thermal readings with a limit (start or end)", f"{throttled} of {len(snaps)}"],
        ["1-minute load average at point start",
         f"{min(load1):.2f} to {max(load1):.2f}" if load1 else "n/a"],
        ["Points with swap growth", f"{swap_up} of {len(envs)}"],
        ["Points passed through the quiet gate", f"{len(gated)} of {len(quiet)}"],
        ["Quiet gate load line", _set(f"{q['max_load']:g}" for q in gated if "max_load" in q)],
        ["Gated points that started above the original 1.0 load line",
         f"{above} of {len(gated)}"],
    ]  # fmt: skip


def artifact_rows(models_toml: Path) -> list[list[str]]:
    arts = tomllib.loads(models_toml.read_text()).get("artifact", [])
    rows = []
    for a in arts:
        for f in a.get("files", []):
            if f["path"].endswith((".safetensors", ".csv", ".jsonl", ".parquet")):
                rows.append([a["name"], a.get("kind", ""), a.get("repo", ""),
                             a.get("revision", ""), f["path"], str(f.get("size", "")),
                             f.get("sha256") or "n/a"])  # fmt: skip
    return rows


def make(results: Path, out: Path) -> list[Path]:
    pts = fl.all_points(results)
    body = fl.md_table(["Item", "Value"], machine_rows(pts))
    body += "\n\n" + fl.md_table(["Name", "Kind", "Repository", "Revision", "File", "Bytes",
                                  "sha256"], artifact_rows(fl.ROOT / "models.toml"))  # fmt: skip
    notes = [f"{len(pts)} point JSONs under {fl.size_dir(results)}.",
             "The llama.cpp GGUF is converted locally; its sha256 is recorded in "
             "baseline_sanity.json.",
             *(f"Flag: {line}." for line in fl.run_flags(pts))]  # fmt: skip
    return [fl.write_table(out, "T3_environment", "T3 Environment", body,
                           fl.provisional(pts.values()), notes)]  # fmt: skip


if __name__ == "__main__":
    fl.cli(make, __doc__)
