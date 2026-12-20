#!/bin/bash
# Native Qwen teacher, CPU PyTorch draft, native cached Qwen preview.
set -euo pipefail
if [[ $# != 2 || ! -d "$1/features/qwen" || -e "$2" ]]; then
  echo "usage: $0 REGISTERED_CONNECTIVITY_OUTPUT NEW_OUTPUT_DIR" >&2
  exit 2
fi
: "${QWEN_IMAGE21_MODEL_DIR:?Qwen model components required}"
: "${QWEN_IMAGE21_GGUF:?Qwen Image 2.1 Q4 transformer required}"
cache="$(cd "$1" && pwd)"
mkdir -p "$2"
root="$(cd "$2" && pwd)"
cd "$(dirname "$0")/../.."
py="${PYTHON:-python3}"
prepare="${QWEN_CONDITIONER:-build/qwen_image21_prepare_native_conditioning}"
test -x "$prepare"
test -f build/bridge.o
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export COGNI_IMAGE_TEXT_DIRECT_BF16=1 COGNI_QWEN3VL_TEXT_METAL_ATTENTION=1
export COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION=1 COGNI_QWEN3VL_TEXT_METAL_GATE_UP=1
export COGNI_QWEN3VL_TEXT_METAL_GQA=1 COGNI_QWEN3VL_TEXT_METAL_MAPPED_WEIGHTS=1
export QWEN_IMAGE21_FAST_MMA=1 QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION=1
export QWEN_IMAGE21_MM128_Q5_INPUT_FIRST=1 QWEN_IMAGE21_FAST_MMA_SHARED_K=0
export QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0
unset QWEN_IMAGE21_PROFILE
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
mkdir "$root/teacher" "$root/near"
crystal build --release examples/qwen_image21_scene_draft_render.cr --link-flags="$link" -o "$root/render"
crystal build examples/qwen_image21_scene_draft_ffn.cr --link-flags="$link" -o "$root/teacher/export"
"$py" scripts/qwen_image21_scene_draft.py "$cache" "$root" "$QWEN_IMAGE21_MODEL_DIR"
"$prepare" "$QWEN_IMAGE21_MODEL_DIR" "$root/teacher/neutral" 256 256 123 "A simple image."
"$root/teacher/export" "$root/teacher/neutral" "$root/ffn_input.json" "$root/teacher/deltas" | tee "$root/teacher.log"
"$py" -u scripts/qwen_image21_scene_draft_train.py "$cache" "$root"
ln -s ../render "$root/near/render"
ln -s ../nets "$root/near/nets"
"$py" scripts/qwen_image21_scene_draft.py "$cache" "$root/near" "$QWEN_IMAGE21_MODEL_DIR" --same-clip
"$py" scripts/qwen_image21_scene_draft_preview.py "$root" "$cache" "$QWEN_IMAGE21_MODEL_DIR"
"$py" scripts/qwen_image21_scene_draft_preview.py "$root/near" "$cache" "$QWEN_IMAGE21_MODEL_DIR" --same-clip
"$py" scripts/qwen_image21_scene_draft_score.py "$root"
"$py" scripts/qwen_image21_scene_draft_score.py "$root/near"
"$py" scripts/qwen_image21_scene_draft_report.py "$root"
