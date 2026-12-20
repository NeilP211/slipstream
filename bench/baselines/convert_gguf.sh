#!/usr/bin/env bash
# Convert a checkpoint from the slipstream cache to a GGUF file for llama-server.
#
#   bash bench/baselines/convert_gguf.sh qwen3-0.6b          # f16 (default)
#   bash bench/baselines/convert_gguf.sh qwen3-0.6b bf16
#
# The converter is llama.cpp's convert_hf_to_gguf.py from the same release as the installed
# llama-server (`llama-server --version` gives the build number; release tags are b<build>),
# so the file format matches the binary that reads it. It runs in a throwaway uv environment
# under $CACHE/gguf/convert-<tag>/ (a sparse checkout of the converter plus gguf-py, and a venv
# with torch and transformers), which never touches the project environment and can be deleted
# after the run. Output: $CACHE/gguf/<name>-<outtype>.gguf and <name>-<outtype>.gguf.sha256.
# $CACHE is $SLIPSTREAM_CACHE or ~/.cache/slipstream, the same root `slipstream fetch` uses.
#
# If the conversion fails, the fallback in the benchmark plan is the official Q8_0 GGUF of the
# same model, labelled "not same quantization"; this script does not download it.
set -euo pipefail

name="${1:?usage: convert_gguf.sh <model name from models.toml> [f16|bf16|f32]}"
outtype="${2:-f16}"
cache="${SLIPSTREAM_CACHE:-$HOME/.cache/slipstream}"
src="$cache/models/$name"
if [[ ! -f "$src/config.json" ]]; then
  echo "convert_gguf: $src has no config.json; run: uv run slipstream fetch --set dev" >&2
  exit 1
fi

command -v llama-server >/dev/null || { echo "convert_gguf: llama-server not found (brew install llama.cpp)" >&2; exit 1; }
version="$(llama-server --version 2>&1)"
build="$(sed -n 's/^version: .*(build \([0-9][0-9]*\),.*/\1/p' <<<"$version" | head -1)"
commit="$(sed -n 's/^version: .*commit \([0-9a-f][0-9a-f]*\)).*/\1/p' <<<"$version" | head -1)"
[[ -n "$build" ]] || { echo "convert_gguf: cannot read the build number from: $version" >&2; exit 1; }
tag="b$build"

work="$cache/gguf/convert-$tag"
repo="$work/llama.cpp"
venv="$work/venv"
out="$cache/gguf/$name-$outtype.gguf"
mkdir -p "$work"

if [[ ! -d "$repo/conversion" ]]; then
  rm -rf "$repo"
  git -c advice.detachedHead=false clone --quiet --depth 1 --branch "$tag" --filter=blob:none \
    --sparse https://github.com/ggml-org/llama.cpp "$repo"
  git -C "$repo" sparse-checkout set --no-cone \
    /convert_hf_to_gguf.py /conversion/ /gguf-py/ /requirements/
fi
head_sha="$(git -C "$repo" rev-parse HEAD)"
if [[ -n "$commit" && "$head_sha" != "$commit"* ]]; then
  echo "convert_gguf: tag $tag is $head_sha but llama-server reports commit $commit" >&2
  exit 1
fi

if [[ ! -x "$venv/bin/python" ]]; then
  uv venv --quiet --python 3.12 "$venv"
  VIRTUAL_ENV="$venv" uv pip install --quiet \
    -r "$repo/requirements/requirements-convert_hf_to_gguf.txt" -e "$repo/gguf-py"
fi

echo "convert_gguf: $name ($src) -> $out with convert_hf_to_gguf.py @ $tag ($head_sha)"
"$venv/bin/python" "$repo/convert_hf_to_gguf.py" "$src" --outtype "$outtype" --outfile "$out.part"
mv "$out.part" "$out"

digest="$(shasum -a 256 "$out" | cut -d' ' -f1)"
bytes="$(stat -f %z "$out" 2>/dev/null || stat -c %s "$out")"
printf '%s  %s\n' "$digest" "$(basename "$out")" > "$out.sha256"
cat > "$out.json" <<EOF
{"model": "$name", "outtype": "$outtype", "gguf": "$out", "bytes": $bytes, "sha256": "$digest",
 "converter": "convert_hf_to_gguf.py", "llama_cpp_tag": "$tag", "llama_cpp_commit": "$head_sha",
 "label": "same weights, converted from the pinned safetensors"}
EOF
echo "convert_gguf: wrote $out ($bytes bytes) sha256 $digest"
