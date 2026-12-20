#!/bin/bash
# Run from the repository root with the native Metal bridge already built.
set -euo pipefail
video=${1:?registered video archive}
cache=${2:?scene_connectivity.sh result directory}
out=${3:?fresh output directory}
: "${QWEN:?Qwen components directory}" "${IDEOGRAM:?Ideogram BF16 directory}"
py=${PYTHON:-python3}
mkdir "$out"
link="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release examples/qwen_image21_scene_bend_depth.cr --link-flags="$link" -o "$out/bend"
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
export VECLIB_MAXIMUM_THREADS=1
driver=scripts/qwen_image21_scene_bend_depth.py
"$py" "$driver" prepare "$out" "$cache"
ids=()
while read -r id; do ids+=("$id"); done < "$out/ids.txt"
for model in qwen ideogram; do
  weights=$QWEN
  if [[ $model == ideogram ]]; then weights=$IDEOGRAM; fi
  "$out/bend" "$model" "$weights" "$video" "$out" "${ids[@]}"
done
"$py" "$driver" score "$out" "$cache"
