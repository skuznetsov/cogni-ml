#!/bin/bash
# Reuse the frozen training and evaluation encodes from the click benchmark.
set -euo pipefail
if [[ $# != 4 || ! -f "$1/frames.json" || ! -f "$2/features.q3s" || ! -f "$3/arm.qcf" || -e "$4" ]]; then
  echo "usage: $0 SEARCH_RUN STUDENT_RUN CLICK_RUN NEW_OUTPUT_DIR" >&2
  exit 2
fi
prior="$(cd "$1" && pwd)"
student="$(cd "$2" && pwd)"
previous="$(cd "$3" && pwd)"
mkdir -p "$4"
root="$(cd "$4" && pwd)"
cd "$(dirname "$0")/../.."
py="${PYTHON:-python3}"
export SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
crystal build --release examples/qwen_image21_scene_torso.cr -o "$root/torso"
probe=("$py" scripts/qwen_image21_scene_torso.py "$prior" "$student" "$previous")
for d in 1 2; do
  "${probe[@]}" "$root/d$d" train --dilation "$d"
  "${probe[@]}" "$root/d$d" evaluate --dilation "$d"
done
for suffix in "" "/calibration"; do
  mode=(--dilation 3)
  if [[ -n "$suffix" ]]; then mode+=(--adapt); fi
  "${probe[@]}" "$root" train "${mode[@]}"
  out="$root$suffix"
  "$root/torso" "$student/features.q3s" "$previous$suffix/arm.qcf" "$out/torso-17.qtb" "$prior/vae" "$out/requests.json" "$out/native" 30 > "$out/native.log"
  "${probe[@]}" "$root" verify "${mode[@]}"
  "$py" scripts/qwen_image21_scene_torso_gallery.py "$out"
done
