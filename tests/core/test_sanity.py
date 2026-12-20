"""bench/baselines/sanity.py (O13): help parsing, source defaults, the three gates, and the
closed-loop runner against the scripted mock server. Runs on Linux CI (no MLX, no engines)."""

import asyncio
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "bench" / "baselines"))
import sanity  # noqa: E402

LLAMA_HELP = """\
-c,    --ctx-size N                     size of the prompt context (default: 0, 0 = from model)
                                        (env: LLAMA_ARG_CTX_SIZE)
-np,   --parallel N                     number of server slots (default: -1, -1 = auto)
                                        (env: LLAMA_ARG_N_PARALLEL)
-cb,   --cont-batching, -nocb, --no-cont-batching
                                        whether to enable continuous batching (a.k.a dynamic
                                        batching) (default: enabled)
--cache-prompt, --no-cache-prompt       whether to enable prompt caching (default: enabled)
"""

ARGPARSE_HELP = """\
options:
  --decode-concurrency DECODE_CONCURRENCY
                        When a request is batchable then decode that many
                        requests in parallel
  --prefill-step-size PREFILL_STEP_SIZE
                        Step size for prefill processing (default: 2048)
  --prompt-cache-size PROMPT_CACHE_SIZE
                        Maximum number of distinct KV caches to hold
"""

SOURCE = """
parser.add_argument("--decode-concurrency", type=int, default=32, help="x")
parser.add_argument("--prefill-step-size", type=int, default=2048)
parser.add_argument("--log-level", default=os.environ.get("X"))
parser.add_argument("--flag", action="store_true")
"""


def test_flag_help_reads_llama_style_defaults():
    assert sanity.flag_help(LLAMA_HELP, "--parallel")["default"] == "-1"
    assert sanity.flag_help(LLAMA_HELP, "-np")["default"] == "-1"
    assert sanity.flag_help(LLAMA_HELP, "--ctx-size")["default"] == "0"
    cb = sanity.flag_help(LLAMA_HELP, "--cont-batching")
    assert cb["present"] and cb["default"] == "enabled"
    assert sanity.flag_help(LLAMA_HELP, "--cache-prompt")["default"] == "enabled"


def test_flag_help_reads_argparse_continuation_lines_and_misses():
    h = sanity.flag_help(ARGPARSE_HELP, "--prefill-step-size")
    assert h["present"] and h["default"] == "2048"
    d = sanity.flag_help(ARGPARSE_HELP, "--decode-concurrency")
    assert d["present"] and d["default"] is None and "in parallel" in d["help"]
    assert not sanity.flag_help(ARGPARSE_HELP, "--prompt-cache")["present"]
    assert not sanity.flag_help(ARGPARSE_HELP, "--max-prefill-segments")["present"]


def test_source_defaults_and_confirm_flags():
    src = sanity.source_defaults(SOURCE)
    assert src["--decode-concurrency"] == 32 and src["--prefill-step-size"] == 2048
    assert src["--log-level"] == "os.environ.get('X')"
    assert "--flag" not in src
    flags = sanity.confirm_flags(ARGPARSE_HELP, ["--decode-concurrency", "--prefill-step-size"],
                                 SOURCE)  # fmt: skip
    assert flags["--decode-concurrency"]["default"] == 32
    assert flags["--decode-concurrency"]["default_from"].startswith("source")
    assert flags["--prefill-step-size"]["default_from"] == "--help"


def _recs(n, prompt_tokens=10, out=64, short=()):
    return [{"i": k, "ok": True, "prompt_tokens": prompt_tokens,
             "output_tokens": out - (5 if k in short else 0), "max_tokens": out}
            for k in range(n)]  # fmt: skip


def _engine(wall1, wall8, **kw):
    return {"levels": {1: {"records": _recs(16, **kw), "wall_s": wall1},
                       8: {"records": _recs(16, **kw), "wall_s": wall8}}}  # fmt: skip


def test_verdict_passes_batching_engines_and_fails_a_serial_one():
    v = sanity.o13_verdict({"a": _engine(10.0, 2.5), "b": _engine(10.0, 4.9)})
    assert v["pass"] and v["engines"]["a"]["speedup_8_over_1"] == 4.0
    serial = sanity.o13_verdict({"a": _engine(10.0, 2.5), "b": _engine(10.0, 5.1)})
    assert not serial["pass"] and not serial["engines"]["b"]["batching_pass"]


def test_verdict_prompt_spread_and_full_length_gates():
    off_by_one = sanity.o13_verdict({"a": _engine(10, 2), "b": _engine(10, 2, prompt_tokens=11)})
    assert off_by_one["pass"] and off_by_one["prompt_tokens"]["max_spread"] == 1
    off_by_two = sanity.o13_verdict({"a": _engine(10, 2), "b": _engine(10, 2, prompt_tokens=12)})
    assert not off_by_two["pass"] and not off_by_two["prompt_tokens"]["pass"]
    short = sanity.o13_verdict({"a": _engine(10, 2, short=(3,))})
    fl = short["engines"]["a"]["full_length"]
    assert (fl["full"], fl["requests"]) == (30, 32) and not fl["pass"] and not short["pass"]
    no_usage = sanity.o13_verdict({"a": _engine(10, 2, prompt_tokens=None)})
    assert no_usage["prompt_tokens"]["missing"] == 16 and not no_usage["pass"]


@pytest.fixture
def mock_url():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    script = ROOT / "bench" / "load" / "mock_server.py"
    proc = subprocess.Popen([sys.executable, str(script), "--port", str(port),
                             "--ttft", "0.05", "--tpot", "0.005"])  # fmt: skip
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.05)
    yield url
    proc.kill()
    proc.wait(timeout=10)


def test_closed_loop_keeps_c_requests_in_flight(mock_url):
    reqs = [{"prompt": f"p{k}", "max_tokens": 8} for k in range(16)]
    bodies = [{"model": "mock", "stream": True, **r} for r in reqs]
    walls = {}
    for c in (1, 8):
        recs, walls[c] = asyncio.run(sanity.closed_loop(mock_url, bodies, reqs, c))
        assert all(r["ok"] and r["output_tokens"] == 8 for r in recs)
        assert sorted(r["i"] for r in recs) == list(range(16))
    print(f"closed loop on the mock: c1 {walls[1]:.3f} s, c8 {walls[8]:.3f} s")
    # The mock never slows down with concurrency, so 8 workers finish about 8x sooner.
    assert walls[1] / walls[8] > 4
