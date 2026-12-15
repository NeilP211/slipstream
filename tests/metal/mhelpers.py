"""Helpers shared by the Metal tests."""

import subprocess
import sys
from pathlib import Path

import pytest

from slipstream.backend_mlx import weights

DEV_MODELS = ("smol135", "smol360", "qwen3-0.6b")
ROOT = Path(__file__).resolve().parents[2]


def need_model(name: str) -> Path:
    d = weights.model_dir(name)
    if not any(d.glob("*.safetensors")):
        pytest.skip(f"{name} not fetched (run: uv run slipstream fetch --set dev)")
    return d


def oracle_file(name: str, dtype: str) -> Path:
    """Path of the cached mlx-lm reference for a model (tokens of the 8 wikitext prompts,
    logits, greedy continuations), built by tools/make_oracle.py in a subprocess if missing."""
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "make_oracle.py"), "--model", name, "--dtype", dtype],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stderr[-2000:]
    last = r.stdout.strip().splitlines()[-1]
    assert last.startswith("oracle: "), r.stdout
    return Path(last.removeprefix("oracle: "))
