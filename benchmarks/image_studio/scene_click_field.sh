#!/bin/bash
# Reproduce the primary split and a separate, two-view calibration diagnostic.
set -euo pipefail
if [[ $# != 3 || ! -f "$1/frames.json" || ! -f "$2/features.q3s" || -e "$3" ]]; then
  echo "usage: $0 SCENE_SEARCH_OUTPUT STUDENT_OUTPUT NEW_OUTPUT_DIR" >&2
  exit 2
fi
: "${QWEN_IMAGE21_MODEL_DIR:?Qwen model components required}"
prior="$(cd "$1" && pwd)"
student="$(cd "$2" && pwd)"
mkdir -p "$3"
root="$(cd "$3" && pwd)"
cd "$(dirname "$0")/../.."
py="${PYTHON:-python3}"
test -f build/bridge.o
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_scene_pivot_qk.cr --link-flags="$link" -o "$root/encode"
crystal build --release examples/qwen_image21_scene_click_field.cr -o "$root/field"
probe=("$py" scripts/qwen_image21_scene_click.py "$prior" "$student" "$root")
"${probe[@]}" prepare
"$root/encode" --latents "$prior/frames.json" "$root/fresh" > "$root/fresh.log"
for d in "$root" "$root/calibration"; do
  mode=""
  if [[ "$d" != "$root" ]]; then mode="--adapt"; fi
  "$root/encode" --latents "$d/aug.json" "$d/latents" > "$d/aug.log"
  "${probe[@]}" train $mode | tee "$d/train.log"
  "$root/field" "$student/features.q3s" "$d/arm.qcf" "$prior/vae" "$d/requests.json" "$d/native" 30 > "$d/native.log"
  "${probe[@]}" verify $mode
  "$py" scripts/qwen_image21_scene_click_gallery.py "$d"
done
