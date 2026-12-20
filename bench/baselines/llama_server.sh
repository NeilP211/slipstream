#!/usr/bin/env bash
# Start llama-server (Homebrew llama.cpp) on the GGUF that convert_gguf.sh made from the same
# safetensors slipstream loads.
#
#   bash bench/baselines/llama_server.sh qwen3-0.6b [port] [llama-server flags...]
#   bash bench/baselines/llama_server.sh qwen3-0.6b 8082 -np 16 -c 16384
#
# Fixed here: all layers on the GPU, continuous batching and the prompt cache on, metrics on,
# and the served model name set to <name> so /v1/models matches the slipstream name. Slots
# (-np, the tuning flag) and the total context (-c, shared by the slots) default to 8 and
# 8192; flags given after the port are appended and override them. EOS is ignored per request
# with "ignore_eos": true (a llama-server request field; --ignore-eos would do it for all).
# GGUF_TYPE picks the file (default f16; the Q8_0 fallback would be labelled separately).
#
# llama-server is exec'd, so the pid of this script is the pid of the server (bench/mem.py).
set -euo pipefail

name="${1:?usage: llama_server.sh <model name> [port] [flags...]}"
port="${2:-8082}"
shift $(( $# < 2 ? $# : 2 ))
cache="${SLIPSTREAM_CACHE:-$HOME/.cache/slipstream}"
gguf="$cache/gguf/$name-${GGUF_TYPE:-f16}.gguf"

command -v llama-server >/dev/null || { echo "llama_server: llama-server not found (brew install llama.cpp)" >&2; exit 1; }
[[ -f "$gguf" ]] || { echo "llama_server: no $gguf; run: bash bench/baselines/convert_gguf.sh $name" >&2; exit 1; }

exec llama-server -m "$gguf" --alias "$name" --host 127.0.0.1 --port "$port" \
  -ngl 999 -cb --cache-prompt --metrics -np 8 -c 8192 "$@"
