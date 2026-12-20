#!/bin/bash
# Offline wrist query, matched transition controls, preview and scoring.
set -euo pipefail
if [[ $# != 3 || ! -d "$1/features/qwen" || ! -f "$2/near/score.json" || -e "$3" ]]; then
  echo "usage: $0 REGISTERED_CONNECTIVITY_OUTPUT PRIOR_SCENE_DRAFT_OUTPUT NEW_OUTPUT_DIR" >&2
  exit 2
fi
: "${QWEN_IMAGE21_MODEL_DIR:?Qwen model components required}"
: "${QWEN_IMAGE21_GGUF:?Qwen Image 2.1 Q4 transformer required}"
cache="$(cd "$1" && pwd)"
prior="$(cd "$2" && pwd)"
test -f "$prior/teacher/neutral/qwen_image21_conditioning.json"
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
unset QWEN_PIVOT_READOUT QWEN_PIVOT_REFERENCE_TAPS QWEN_PIVOT_PREFIX_BENCH QWEN_PIVOT_DUMP_LATENTS
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_scene_draft_render.cr --link-flags="$link" -o "$root/render"
crystal build examples/qwen_image21_scene_draft_ffn.cr --link-flags="$link" -o "$root/teacher_export"
crystal build examples/qwen_image21_scene_pivot_qk.cr --link-flags="$link" -o "$root/qk_export"
"$py" scripts/qwen_image21_scene_pivot.py "$cache" "$prior" "$root" "$QWEN_IMAGE21_MODEL_DIR"
for group in queries mirror; do
  log=qk
  if [[ "$group" == mirror ]]; then log=mirror; fi
  "$root/qk_export" "$prior/teacher/neutral" "$root/$group.json" "$root/taps" | tee "$root/$log.log"
done
"$py" scripts/qwen_image21_scene_pivot_query.py "$root"
"$py" scripts/qwen_image21_scene_pivot_direction.py "$root" --prepare "$cache" "$QWEN_IMAGE21_MODEL_DIR"
"$root/qk_export" "$prior/teacher/neutral" "$root/direction.json" "$root/taps" | tee "$root/direction.log"
"$py" scripts/qwen_image21_scene_pivot_direction.py "$root"
"$py" scripts/qwen_image21_scene_pivot_direction.py "$root" --vae-control "$cache"
"$root/teacher_export" "$prior/teacher/neutral" "$root/pairs.json" "$root/deltas" | tee "$root/teacher.log"
"$py" scripts/qwen_image21_scene_pivot_fit.py "$cache" "$root"
"$py" scripts/qwen_image21_scene_pivot_joint.py "$cache" "$root"
"$py" scripts/qwen_image21_scene_pivot_preview.py "$cache" "$prior" "$root" "$QWEN_IMAGE21_MODEL_DIR"
"$py" scripts/qwen_image21_scene_pivot_score.py "$prior" "$root"
"$py" scripts/qwen_image21_scene_pivot_gallery.py "$root"
