"""Helpers shared by the Metal tests."""

from pathlib import Path

import pytest

from slipstream.backend_mlx import weights

DEV_MODELS = ("smol135", "smol360", "qwen3-0.6b")


def need_model(name: str) -> Path:
    d = weights.model_dir(name)
    if not any(d.glob("*.safetensors")):
        pytest.skip(f"{name} not fetched (run: uv run slipstream fetch --set dev)")
    return d
