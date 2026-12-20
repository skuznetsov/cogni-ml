#!/bin/bash
# Run from the repository root with the native Metal bridge already built.
set -euo pipefail
video=${1:?path to registered video archive}
out=${2:?fresh output directory}
: "${QWEN:?Qwen components directory}" "${IDEOGRAM:?Ideogram BF16 directory}"
py=${PYTHON:-python3}
mkdir "$out"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_scene_connectivity.cr --link-flags="$link" -o "$out/tiles"
crystal build --release examples/qwen_image21_relight_codec.cr --link-flags="$link" -o "$out/codec"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export VECLIB_MAXIMUM_THREADS=1
for m in qwen ideogram; do
  weights=$QWEN
  if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
  z=("$video/$m/z"/ninja*.f32)
  "$out/tiles" extract "$m" "$weights" "$out" "${z[@]}"
  "$out/codec" decode "$m" "$weights" 192 "$out/control/$m" "${z[@]}"
done
detector=scripts/qwen_image21_scene_connectivity.py
verify=scripts/qwen_image21_scene_connectivity_verify.py
for run in "$out" "$out/clicked"; do
  if [[ $run == "$out" ]]; then
    "$py" "$detector" "$run"
  else
    mkdir "$run"
    ln -s ../features "$run/features"
    ln -s ../control "$run/control"
    "$py" "$verify" "$run" --emit-pointers
    "$py" "$detector" "$run" --pointers "$run/pointers.json"
  fi
  for mode in feature flat shuffled feature-cut flat-cut shuffled-cut; do
    dir=$run
    action=render
    if [[ $mode != feature ]]; then dir="$run/$mode"; action="render-$mode"; fi
    for m in qwen ideogram; do
      weights=$QWEN
      if [[ $m == ideogram ]]; then weights=$IDEOGRAM; fi
      "$out/tiles" "$action" "$m" "$weights" "$run" "$dir/maps/$m"/ninja*.f32
    done
  done
  if [[ $run == "$out" ]]; then
    "$py" "$verify" "$run"
  else
    "$py" "$verify" "$run" --clicked
  fi
  "$py" "$detector" "$run" --gallery "$video/crops"
done
