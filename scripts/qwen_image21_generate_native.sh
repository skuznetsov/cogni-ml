#!/bin/bash
# Run the three native Qwen-Image 2.1 stages in sequence so their weights
# can be released between processes.
set -euo pipefail

usage() {
  echo "Usage: $0 MODEL_DIR MODEL.gguf OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [STEPS=40]"
  echo "       $0 --edit MODEL_DIR MODEL.gguf INPUT.png OUTPUT_DIR SEED INSTRUCTION [STEPS=40]"
  echo "       $0 --edit --mask MASK.png [--context-window auto|X,Y,WIDTH,HEIGHT] MODEL_DIR MODEL.gguf INPUT.png OUTPUT_DIR SEED INSTRUCTION [STEPS=40]"
}

if [[ $# == 1 && $1 == --help ]]; then
  usage
  echo
  echo "Eligible M2 Max generation uses Fast MMA by default."
  echo "Set QWEN_IMAGE21_FAST_MMA=0 for ordered denoising."
  exit 0
fi
# Studio takes ownership of the decode step after these stages exit.
latents_only=0
if [[ ${1-} == --latents-only ]]; then
  latents_only=1
  shift
fi

prepared=0
if [[ ${1-} == --prepared-conditioning ]]; then
  prepared=1
  shift
fi

mask_png=
context_window=
if [[ $# -ge 2 && $1 == --edit && $2 == --mask ]]; then
  if [[ $# -lt 3 || ! -f $3 ]]; then
    echo "Expected a local grayscale PNG mask." >&2
    exit 2
  fi
  mask_png=$3
  shift 3
  if [[ ${1-} == --context-window ]]; then
    if [[ -z ${2-} ]]; then
      echo "Expected auto or x,y,width,height after --context-window." >&2
      exit 2
    fi
    context_window=$2
    shift 2
  fi
  set -- --edit "$@"
fi
if [[ $# != 7 && $# != 8 ]]; then
  usage >&2
  exit 2
fi

if [[ $1 == --edit ]]; then
  model_dir=$2
  gguf=$3
  input_png=$4
  output_dir=$5
  prepare_stage=qwen_image21_prepare_native_edit
  prepare_args=("$input_png" "$6" "$7")
  if [[ ! -f $input_png ]]; then
    echo "Expected a local PNG to edit." >&2
    exit 2
  fi
else
  model_dir=$1
  gguf=$2
  output_dir=$3
  prepare_stage=qwen_image21_prepare_native_conditioning
  prepare_args=("$4" "$5" "$6" "$7")
fi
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
prepare="$bin_dir/$prepare_stage"
denoise="$bin_dir/qwen_image21_generate_latents"
decode="$bin_dir/qwen_image21_decode_latent"
for binary in "$prepare" "$denoise" "$decode"; do
  if [[ ! -x $binary ]]; then
    echo "Native Qwen-Image 2.1 executable not found: $binary" >&2
    exit 1
  fi
done

decode_args=("$model_dir" "$output_dir/latents/qwen_image21_latents.json" "$output_dir/image.png")
if [[ -n $mask_png ]]; then
  prepare_args+=("$mask_png")
  if [[ -n $context_window ]]; then
    prepare_args+=("$context_window")
  fi
  decode_args+=(--edit-mask "$output_dir/conditioning")
fi
if [[ $prepared == 1 ]]; then
  [[ $prepare_stage == qwen_image21_prepare_native_conditioning &&
     -f $output_dir/conditioning/qwen_image21_conditioning.json &&
     -f $output_dir/conditioning/qwen_image21_conditioning.bin ]] || exit 2
else
  mkdir -- "$output_dir"
  printf '%s\n' 'studio_stage=conditioning'
  "$prepare" "$model_dir" "$output_dir/conditioning" "${prepare_args[@]}"
fi
printf '%s\n' 'studio_stage=denoising'
denoise_args=("$gguf" "$output_dir/conditioning/qwen_image21_conditioning.json" "$output_dir/latents" "$steps")
if [[ $latents_only == 1 ]]; then
  exec "$denoise" "${denoise_args[@]}"
fi
"$denoise" "${denoise_args[@]}"
printf '%s\n' 'studio_stage=decoding'
"$decode" "${decode_args[@]}"
