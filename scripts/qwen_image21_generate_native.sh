#!/bin/bash
# Run the three native Qwen-Image 2.1 stages in sequence so their weights
# can be released between processes.
set -euo pipefail

usage() {
  echo "Usage: $0 MODEL_DIR MODEL.gguf OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [STEPS=40]"
}

if [[ $# == 1 && $1 == --help ]]; then
  usage
  exit 0
fi
if [[ $# != 7 && $# != 8 ]]; then
  usage >&2
  exit 2
fi

model_dir=$1
gguf=$2
output_dir=$3
width=$4
height=$5
seed=$6
prompt=$7
steps=${8:-40}
if ! [[ $steps =~ ^([2-9]|[1-9][0-9]|100)$ ]]; then
  echo "STEPS must be an integer in 2..100" >&2
  exit 2
fi
if [[ ! -d $model_dir || ! -f $gguf ]]; then
  echo "Expected a local model directory and a GGUF file." >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)
bin_dir=${QWEN_IMAGE21_BIN_DIR:-"$root/build"}
prepare="$bin_dir/qwen_image21_prepare_native_conditioning"
denoise="$bin_dir/qwen_image21_generate_latents"
decode="$bin_dir/qwen_image21_decode_latent"
for binary in "$prepare" "$denoise" "$decode"; do
  if [[ ! -x $binary ]]; then
    echo "Native Qwen-Image 2.1 executable not found: $binary" >&2
    exit 1
  fi
done

mkdir -- "$output_dir"
"$prepare" "$model_dir" "$output_dir/conditioning" "$width" "$height" "$seed" "$prompt"
"$denoise" "$gguf" "$output_dir/conditioning/qwen_image21_conditioning.json" "$output_dir/latents" "$steps"
"$decode" "$model_dir" "$output_dir/latents/qwen_image21_latents.json" "$output_dir/image.png"
