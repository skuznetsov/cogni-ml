#!/bin/bash
# Recreate the offline 256px Qwen wrist experiment on the native Metal host.
set -euo pipefail
if [[ $# != 2 || ! -d "$1" || -e "$2" ]]; then
  echo "usage: $0 EXISTING_BEND_RESIDUAL_DIR NEW_OUTPUT_DIR" >&2
  exit 2
fi
: "${QWEN_IMAGE21_BIN_DIR:?set the native edit binary directory}"
: "${QWEN_IMAGE21_MODEL_DIR:?set the Qwen Image 2.1 model directory}"
: "${QWEN_IMAGE21_GGUF:?set the Qwen Image 2.1 transformer file}"
python="${PYTHON:-python3}"
base="$(cd "$1" && pwd)"
mkdir -p "$2"
root="$(cd "$2" && pwd)"
cd "$(dirname "$0")/../.."
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export COGNI_IMAGE_TEXT_DIRECT_BF16=1 COGNI_QWEN3VL_TEXT_METAL_ATTENTION=1
export COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION=1 COGNI_QWEN3VL_TEXT_METAL_GATE_UP=1
export COGNI_QWEN3VL_TEXT_METAL_GQA=1 COGNI_QWEN3VL_TEXT_METAL_MAPPED_WEIGHTS=1
export QWEN_IMAGE21_FAST_MMA=1 QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION=1
export QWEN_IMAGE21_MM128_Q5_INPUT_FIRST=1 QWEN_IMAGE21_FAST_MMA_SHARED_K=0
export QWEN_IMAGE21_ATTENTION_TILE=1 QWEN_IMAGE21_ATTENTION_BF16_STAGES=0
unset QWEN_IMAGE21_PROFILE
test -f build/bridge.o
test -x "$QWEN_IMAGE21_BIN_DIR/qwen_image21_prepare_native_edit"
crystal build examples/qwen_image21_scene_wrist_inputs.cr --link-flags="-fuse-ld=/usr/bin/ld" -o "$root/inputs"
crystal build --release examples/qwen_image21_scene_wrist.cr \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" -o "$root/wrist"
"$root/inputs" "$base" "$root"
prompt="Repair only the wrist of the black ninja figurine in <image1>. A short smoothly curved black wrist connects the raised open hand to the cuff of its folded black sleeve. Keep the existing arm pose, open fingers, sculpted material, camera and tabletop."
for angle in 90 45 120; do
 d="$root/$angle"
 /usr/bin/time "$QWEN_IMAGE21_BIN_DIR/qwen_image21_prepare_native_edit" "$QWEN_IMAGE21_MODEL_DIR" "$d/conditioning" "$d/source.png" 1729 "$prompt" "$d/mask.png" > "$d/prepare.log" 2>&1 || { cat "$d/prepare.log"; exit 1; }
 tail -2 "$d/prepare.log"
done
"$root/wrist" "$root" 2>&1 | tee "$root/native.log"
"$python" scripts/qwen_image21_scene_wrist_student.py "$root"
"$root/wrist" "$root" --students
QWEN_IMAGE21_PROFILE=1 "$root/wrist" "$root" --probe 2>&1 | tee "$root/probe.log"
"$python" scripts/qwen_image21_scene_wrist_score.py "$root" --complete

mkdir "$root/trace"
for name in up down hold; do
  dir="$root/trace/$name"
  amount=30
  direction="$name"
  if [[ $name == hold ]]; then direction=up; amount=00; fi
  prompt="Pivot only the open hand of the small black ninja figurine in <image1> $direction by $amount degrees around its wrist in the image plane. Keep the forearm, folded sleeve, tabletop, material, open fingers and camera fixed."
  /usr/bin/time "$QWEN_IMAGE21_BIN_DIR/qwen_image21_prepare_native_edit" "$QWEN_IMAGE21_MODEL_DIR" "$dir" "$root/45/source.png" 1729 "$prompt" "$root/45/mask.png" > "$root/trace/$name.log" 2>&1 || { cat "$root/trace/$name.log"; exit 1; }
  tail -2 "$root/trace/$name.log"
done
"$root/wrist" "$root" --trace 2>&1 | tee "$root/trace.log"
"$python" scripts/qwen_image21_scene_wrist_trace.py "$root"
