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

exec "$bin" --model "$model" --host 127.0.0.1 --port "$port" --log-level WARNING "$@"
