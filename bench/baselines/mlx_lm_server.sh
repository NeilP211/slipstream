#!/usr/bin/env bash
# Start mlx_lm.server (mlx-lm 0.32.2 from the project's dev environment) on a model from the
# slipstream cache, the same safetensors slipstream loads.
#
#   bash bench/baselines/mlx_lm_server.sh qwen3-0.6b [port] [mlx_lm.server flags...]
#   bash bench/baselines/mlx_lm_server.sh qwen3-0.6b 8081 --prompt-concurrency 1 --decode-concurrency 8
#
# Tuning flags (names and defaults checked by bench/baselines/sanity.py from --help and the
# installed server.py): --prompt-concurrency (8), --decode-concurrency (32),
# --prefill-step-size (2048). Requests must use "model": "default_model" (any other name makes
# the server try to load that model) and must not carry "seed" (a seeded request is served
# alone, outside the batch). The server has no ignore_eos field; clients suppress EOS with
# logit_bias -100 on the EOS ids instead.
#
# The binary is exec'd directly (not through `uv run`), so the pid of this script is the pid
# of the server and bench/mem.py samples the right process.
#
# MLX_CACHE_MB=<n> sets MLX's buffer cache limit (mx.set_cache_limit) before the server starts,
# the same limit slipstream serve sets from --mlx-cache-mb (default 512). mlx_lm.server sets
# none, and on varied prompt lengths its freed buffers pile up in the cache: the physical
# footprint reached 6.6 to 7.2 GB on a 10-request BurstGPT smoke run. Unset, the server runs
# unchanged.
set -euo pipefail

name="${1:?usage: mlx_lm_server.sh <model name> [port] [flags...]}"
port="${2:-8081}"
shift $(( $# < 2 ? $# : 2 ))
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cache="${SLIPSTREAM_CACHE:-$HOME/.cache/slipstream}"
model="$cache/models/$name"
bin="$root/.venv/bin/mlx_lm.server"

[[ -f "$model/config.json" ]] || { echo "mlx_lm_server: no model at $model" >&2; exit 1; }
[[ -x "$bin" ]] || { echo "mlx_lm_server: $bin missing; run: uv sync" >&2; exit 1; }

if [[ -n "${MLX_CACHE_MB:-}" ]]; then
  exec "$root/.venv/bin/python" -c 'import sys
import mlx.core as mx
mx.set_cache_limit(int(sys.argv.pop(1)) * 2**20)
sys.argv[0] = "mlx_lm.server"
from mlx_lm.server import main
sys.exit(main())' "$MLX_CACHE_MB" --model "$model" --host 127.0.0.1 --port "$port" --log-level WARNING "$@"
fi
exec "$bin" --model "$model" --host 127.0.0.1 --port "$port" --log-level WARNING "$@"
