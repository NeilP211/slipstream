"""`slipstream replay --runner mlx` on a real model, and `slipstream generate` through the engine.

Replay: with `--timing closed --concurrency 1` the token columns of every call
(`cached_tokens`, `computed_tokens`, `output_tokens`) must equal the fake runner's with the same
knobs, on `examples/trace_small.jsonl`, and the report must say `simulated: false`.

Generate: the engine's greedy output equals the batch-1 contiguous reference path.
"""

import json
from pathlib import Path

import pytest
from mhelpers import need_model

from slipstream import cli
from slipstream.core import trace

pytestmark = [pytest.mark.metal, pytest.mark.weights]

EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "trace_small.jsonl"
COLUMNS = ("cached_tokens", "computed_tokens", "output_tokens")


def replay(tmp_path: Path, runner: str, *extra: str) -> tuple[int, list[dict], dict]:
    out, summary = tmp_path / f"{runner}.jsonl", tmp_path / f"{runner}.json"
    code = cli.main([
        "replay", "--trace", str(EXAMPLE), "--runner", runner, "--model", "smol135",
        "--kv-blocks", "256", "--timing", "closed", "--concurrency", "1",
        "--out", str(out), "--summary", str(summary), *extra,
    ])  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
    return code, rows, json.loads(summary.read_text()) if summary.exists() else {}


def test_replay_mlx_matches_fake_token_columns(tmp_path, report):
    need_model("smol135")
    code_f, fake, _ = replay(tmp_path, "fake")
    code_m, real, summary = replay(tmp_path, "mlx")
    assert code_f == 0 and code_m == 0
    assert len(real) == len(fake) == 12
    assert trace.validate_report_rows(real, block_size=16, simulated=False) == []
    for f, m in zip(fake, real, strict=True):
        assert m["call_id"] == f["call_id"]
        assert [m[k] for k in COLUMNS] == [f[k] for k in COLUMNS], m["call_id"]
        assert m["simulated"] is False and f["simulated"] is True
        assert m["error"] is None and m["ttft_s"] > 0 and m["total_s"] >= m["ttft_s"]
    assert summary["simulated"] is False and summary["model"] == "smol135"
    assert summary["totals"]["cached_tokens"] > 0
    t = summary["totals"]
    report(
        f"replay mlx smol135 closed c1: 12/12 calls equal the fake runner in {COLUMNS}; "
        f"prompt {t['prompt_tokens']}, cached {t['cached_tokens']}, computed "
        f"{t['computed_tokens']}, output {t['output_tokens']}, hit ratio "
        f"{summary['hit_ratio']:.4f}, simulated false"
    )


def test_replay_mlx_rejects_a_foreign_tokenizer_before_loading(tmp_path, capsys):
    other = tmp_path / "qwen.jsonl"
    other.write_text(
        EXAMPLE.read_text().replace("HuggingFaceTB/SmolLM2-135M-Instruct", "Qwen/Qwen3-0.6B")
    )
    code = cli.main([
        "replay", "--trace", str(other), "--runner", "mlx", "--model", "smol135",
        "--out", str(tmp_path / "r.jsonl"),
    ])  # fmt: skip
    assert code == 1 and not (tmp_path / "r.jsonl").exists()
    assert "does not match model 'smol135'" in capsys.readouterr().err


def test_generate_through_the_engine_equals_the_reference_path(capsys):
    need_model("smol135")
    args = ["generate", "--model", "smol135", "--prompt", "The capital of France is",
            "--max-tokens", "12", "--dtype", "float32", "--print-ids"]  # fmt: skip
    assert cli.main(args) == 0
    engine_out = capsys.readouterr().out
    assert cli.main([*args, "--reference"]) == 0
    reference_out = capsys.readouterr().out
    assert engine_out.startswith("ids: ") and engine_out == reference_out
