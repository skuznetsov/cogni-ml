#!/bin/bash
# Release the native weights between prompt encoding, denoising and decoding.
set -euo pipefail

usage() {
  echo "Usage: $0 BF16_MODEL PACKED_MODEL OUTPUT_DIR WIDTH HEIGHT SEED PROMPT [12]"
  echo "       $0 --edit --mask MASK.png [--edit-reference-image DONOR_1.png [--edit-reference-image DONOR_2.png]] [--context-window auto|X,Y,512,512] BF16_MODEL PACKED_MODEL SOURCE.png OUTPUT_DIR SEED INSTRUCTION [12]"
}
if [[ $# == 1 && $1 == --help ]]; then
  usage
  exit 0
fi
prepared=0
if [[ ${1-} == --prepared-conditioning ]]; then
  prepared=1
  shift
fi

stop_after=${COGNI_IMAGE_DENOISE_STOP_AFTER-}
resume_from=${COGNI_IMAGE_DENOISE_RESUME_FROM-}
if [[ -n $stop_after && -n $resume_from ]]; then
  echo "COGNI_IMAGE_DENOISE_STOP_AFTER and COGNI_IMAGE_DENOISE_RESUME_FROM are mutually exclusive" >&2
  exit 2
fi
if [[ -n $stop_after && $stop_after != 6 ]]; then
  echo "COGNI_IMAGE_DENOISE_STOP_AFTER currently supports only 6" >&2
  exit 2
fi
if [[ -n $resume_from ]]; then
  if [[ $resume_from != /* || ! -d $resume_from ]]; then
    echo "COGNI_IMAGE_DENOISE_RESUME_FROM must name an existing absolute checkpoint directory" >&2
    exit 2
  fi
  if [[ $prepared != 1 ]]; then
    echo "Resuming Ideogram denoising requires --prepared-conditioning" >&2
    exit 2
  fi
fi

mask=
reference_images=()
reference_count=0
window=full
if [[ ${1-} == --edit ]]; then
  if [[ ${2-} != --mask || ! -f ${3-} ]]; then
    echo "Expected --edit --mask followed by a local grayscale mask PNG." >&2
    exit 2
  fi
  mask=$3
  shift 3
  while [[ ${1-} == --context-window || ${1-} == --edit-reference-image ]]; do
    case $1 in
      --context-window)
        if [[ -z ${2-} ]]; then
          echo "Expected a context window after --context-window." >&2
          exit 2
        fi
        window=$2
        shift 2
        ;;
      --edit-reference-image)
        if [[ -z ${2-} || ! -f ${2-} ]]; then
          echo "Expected a local prepared PNG after --edit-reference-image." >&2
          exit 2
        fi
        if (( reference_count >= 2 )); then
          echo "Native Ideogram accepts at most two ordered donor images." >&2
          exit 2
        fi
        reference_images+=("$2")
        reference_count=$((reference_count + 1))
        shift 2
        ;;
    esac
  done
fi

if [[ $prepared == 1 && $reference_count -gt 0 ]]; then
  echo "--edit-reference-image cannot be combined with --prepared-conditioning; prepare the donor into the saved conditioning first." >&2
  exit 2
fi

if [[ -n $mask ]]; then
  if [[ ( $# != 6 && $# != 7 ) || ! -f ${3-} ]]; then
    usage >&2
    exit 2
  fi
  bf16_model=$1
  packed_model=$2
  source_image=$3
  output=$4
  width=512
  height=512
  seed=$5
  prompt=$6
  steps=${7:-12}
else
  if [[ $# != 7 && $# != 8 ]]; then
    usage >&2
    exit 2
  fi
  bf16_model=$1
  packed_model=$2
  output=$3
  width=$4
  height=$5
  seed=$6
  prompt=$7
  steps=${8:-12}
fi
if [[ $steps != 12 || ( $width:$height != 512:512 && $width:$height != 1024:1024 ) ]]; then
  echo "Native Ideogram supports 512x512 or 1024x1024 output with its fixed 12-step schedule." >&2
  exit 2
fi
if [[ ! -d $bf16_model || ! -d $packed_model ]]; then
  echo "Expected local BF16 and packed Ideogram checkpoint directories." >&2
  exit 2
fi

root=$(cd "$(dirname "$0")/.." && pwd)
bin_dir=${IDEOGRAM46_BIN_DIR:-"$root/build"}
prepare="$bin_dir/ideogram46-prepare-native-input"
denoise="$bin_dir/ideogram46-generate-latents"
decode="$bin_dir/ideogram46_decode_latent"
for binary in "$prepare" "$denoise" "$decode"; do
  if [[ ! -x $binary ]]; then
    echo "Native Ideogram executable not found: $binary" >&2
    exit 1
  fi
done

prepare_args=("$bf16_model" "$output/conditioning" "$width" "$height" "$seed" "$prompt")
decode_args=("$bf16_model" "$output/latents/latent.f32" "$output/image.png")
if [[ $width == 1024 ]]; then
  decode_args+=(--size "$width" "$height")
fi
if [[ -n $mask ]]; then
  prepare_args+=(--edit "$source_image" "$mask" "$window")
  if (( reference_count > 0 )); then
    for reference_image in "${reference_images[@]}"; do
      prepare_args+=(--edit-reference-image "$reference_image")
    done
  fi
  decode_args+=(--edit-mask "$output/conditioning")
fi
if [[ $prepared == 1 ]]; then
  [[ -z $mask && -f $output/conditioning/input.safetensors ]] || exit 2
else
  mkdir -- "$output"
  printf '%s\n' 'studio_stage=conditioning'
  "$prepare" "${prepare_args[@]}"
fi
printf '%s\n' 'studio_stage=denoising'
if [[ ${COGNI_IMAGE_GPU_RESIDENT_LATENTS-} == 1 && -z $stop_after && -z $resume_from && -z $mask ]]; then
  if "$denoise" --gpu-resident-eligible "$output/conditioning/input.safetensors" "$width" "$height"; then
    exec "$denoise" "$packed_model" "$output/conditioning/input.safetensors" "$output/latents" "$width" "$height" \
      --gpu-resident-to-vae "$bf16_model" "$output/image.png"
  fi
fi
"$denoise" "$packed_model" "$output/conditioning/input.safetensors" "$output/latents" "$width" "$height"
printf '%s\n' 'studio_stage=decoding'
"$decode" "${decode_args[@]}"
