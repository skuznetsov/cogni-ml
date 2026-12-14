#!/bin/bash
# Run the native Qwen-Image 2.1 pipeline. The resident route releases its
# DiT weights before decoding directly from the final Metal latent buffer.
set -euo pipefail

usage() {
  echo "Usage: $0 MODEL_DIR MODEL.gguf OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [STEPS=40]"
  echo "       $0 --edit MODEL_DIR MODEL.gguf INPUT.png OUTPUT_DIR SEED INSTRUCTION [STEPS=40]"
  echo "       $0 --edit --edit-reference-image DONOR_512.png [--edit-reference-image DONOR2_512.png] MODEL_DIR MODEL.gguf INPUT.png OUTPUT_DIR SEED INSTRUCTION [STEPS=40]"
  echo "       $0 --edit --mask MASK.png [--edit-reference-image DONOR_512.png [--edit-reference-image DONOR2_512.png]] [--context-window auto|X,Y,WIDTH,HEIGHT] MODEL_DIR MODEL.gguf INPUT.png OUTPUT_DIR SEED INSTRUCTION [STEPS=40]"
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
edit_reference_png=
edit_reference_pngs=()
if [[ ${1-} == --edit ]]; then
  shift
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --mask)
        if [[ -n $mask_png || -z ${2-} || ! -f ${2-} ]]; then
          echo "Expected one local grayscale PNG mask after --mask." >&2
          exit 2
        fi
        mask_png=$2
        shift 2
        ;;
      --context-window)
        if [[ -n $context_window || -z ${2-} ]]; then
          echo "Expected one auto or x,y,width,height value after --context-window." >&2
          exit 2
        fi
        context_window=$2
        shift 2
        ;;
      --edit-reference-image)
        if [[ ${#edit_reference_pngs[@]} -ge 2 ]]; then
          echo "At most two local prepared PNGs may follow --edit-reference-image." >&2
          exit 2
        fi
        if [[ -z ${2-} || ! -f ${2-} ]]; then
          echo "Expected a local prepared PNG after --edit-reference-image." >&2
          exit 2
        fi
        edit_reference_pngs+=("$2")
        shift 2
        ;;
      *)
        break
        ;;
    esac
  done
  if [[ -n $context_window && -z $mask_png ]]; then
    echo "--context-window requires --mask." >&2
    exit 2
  fi
  set -- --edit "$@"
fi
if [[ $# != 7 && $# != 8 ]]; then
  usage >&2
  exit 2
fi

if [[ $1 == --edit ]]; then
  if [[ $prepared == 1 && ${#edit_reference_pngs[@]} -gt 0 ]]; then
    echo "--edit-reference-image cannot be used with --prepared-conditioning." >&2
    exit 2
  fi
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
if (( ${#edit_reference_pngs[@]} )); then
  for edit_reference_png in "${edit_reference_pngs[@]}"; do
    prepare_args+=(--edit-reference-image "$edit_reference_png")
  done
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
if [[ ${COGNI_IMAGE_GPU_RESIDENT_LATENTS:-0} == 1 &&
      $prepare_stage == qwen_image21_prepare_native_conditioning &&
      -z ${COGNI_IMAGE_DENOISE_STOP_AFTER-} && -z ${COGNI_IMAGE_DENOISE_RESUME_FROM-} &&
      ${QWEN_IMAGE21_SOLVER-euler} == euler &&
      ${QWEN_IMAGE21_LATENT_STATE_PRECISION-float32} == float32 &&
      ${QWEN_IMAGE21_PROFILE-} != phases ]]; then
  exec "$denoise" "${denoise_args[@]}" --gpu-resident-to-vae "$model_dir" "$output_dir/image.png"
fi
"$denoise" "${denoise_args[@]}"
printf '%s\n' 'studio_stage=decoding'
"$decode" "${decode_args[@]}"
