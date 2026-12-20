#!/bin/bash
# Offline distillation and matched native timing, starting from scene_search.sh.
set -euo pipefail
if [[ $# != 3 || ! -f "$1/q3.f32" || ! -f "$2/qwen_image21_conditioning.json" || -e "$3" ]]; then
  echo "usage: $0 SCENE_SEARCH_OUTPUT NEUTRAL_BUNDLE NEW_OUTPUT_DIR" >&2
  exit 2
fi
: "${QWEN_IMAGE21_MODEL_DIR:?Qwen model components required}"
: "${QWEN_IMAGE21_GGUF:?Qwen Image 2.1 Q4 transformer required}"
prior="$(cd "$1" && pwd)"
neutral="$(cd "$2" && pwd)"
mkdir -p "$3"
root="$(cd "$3" && pwd)"
cd "$(dirname "$0")/../.."
py="${PYTHON:-python3}"
test -f build/bridge.o
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export QWEN_IMAGE21_FAST_MMA=1 QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION=1
export QWEN_IMAGE21_MM128_Q5_INPUT_FIRST=1 QWEN_IMAGE21_FAST_MMA_SHARED_K=0
export QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0
unset QWEN_IMAGE21_PROFILE QWEN_PIVOT_ISOLATED_LAYER QWEN_PIVOT_STOP_BLOCKS
unset QWEN_PIVOT_READOUT QWEN_PIVOT_REFERENCE_TAPS QWEN_PIVOT_PREFIX_BENCH QWEN_PIVOT_DUMP_LATENTS QWEN_PIVOT_EXPORT_QUERY
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_scene_pivot_qk.cr --link-flags="$link" -o "$root/compare"
crystal build --release examples/qwen_image21_scene_search_student.cr -o "$root/student"
probe=("$py" scripts/qwen_image21_scene_search_student.py "$prior" "$root")
"${probe[@]}" --prepare
QWEN_PIVOT_EXPORT_QUERY=1 QWEN_PIVOT_DUMP_LATENTS=1 QWEN_PIVOT_STOP_BLOCKS=4 \
  "$root/compare" "$neutral" "$root/training.json" "$root/taps" > "$root/training.log"
"${probe[@]}" | tee "$root/train.log"
frames="$prior/frames.json"
"$root/student" "$root/features.q3s" "$prior/vae" "$frames" "$root/native" 50 > "$root/native.log"
"$root/compare" --student "$root/features.q3s" "$frames" "$prior/vae" > "$root/encode.log"
QWEN_PIVOT_REFERENCE_TAPS="$prior/taps" QWEN_PIVOT_READOUT="$root/teacher.f32" QWEN_PIVOT_STOP_BLOCKS=4 \
  "$root/compare" "$neutral" "$frames" "$root/taps" > "$root/q3.log"
"${probe[@]}" --verify
"$py" scripts/qwen_image21_scene_search_gallery.py "$root"
