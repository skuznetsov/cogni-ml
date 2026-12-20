#!/bin/bash
# Offline experiment. Build the native Metal bridge first and run from repo root.
set -euo pipefail
cache=${1:?scene_connectivity.sh output}
base=${2:?scene_bend_depth.sh output}
out=${3:?fresh output directory}
: "${QWEN:?Qwen components directory}" "${IDEOGRAM:?Ideogram BF16 directory}"
py=${PYTHON:-python3}
mkdir "$out"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_scene_bend_residual.cr --link-flags="$link" -o "$out/residual"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$py" scripts/qwen_image21_scene_bend_residual.py "$cache" "$base" "$out" "$QWEN" "$IDEOGRAM"
frames=()
while read -r frame; do frames+=("$frame"); done < "$out/frames.txt"
for model in qwen ideogram; do
  weights=$QWEN
  if [[ $model == ideogram ]]; then weights=$IDEOGRAM; fi
  for variant in corrected donor; do
    "$out/residual" "$model" "$weights" "$cache" "$base" "$out/$variant/$model" \
      "$out/$variant-deltas/$model" "${frames[@]}" > "$out/$variant-$model.log"
  done
done
"$py" scripts/qwen_image21_scene_bend_residual_score.py "$cache" "$base" "$out"
