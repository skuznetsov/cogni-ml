#!/bin/bash
# Full-frame search with Qwen components and isolated-layer controls.
set -euo pipefail
if [[ $# != 3 || ! -d "$1/features/qwen" || ! -f "$2/qwen_image21_conditioning.json" || -e "$3" ]]; then
  echo "usage: $0 REGISTERED_CONNECTIVITY_OUTPUT NEUTRAL_BUNDLE NEW_OUTPUT_DIR" >&2
  exit 2
fi
: "${QWEN_IMAGE21_MODEL_DIR:?Qwen model components required}"
: "${QWEN_IMAGE21_GGUF:?Qwen Image 2.1 Q4 transformer required}"
cache="$(cd "$1" && pwd)"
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
crystal build --release examples/qwen_image21_scene_pivot_qk.cr --link-flags="$link" -o "$root/qk_export"
probe=scripts/qwen_image21_scene_search.py
"$py" "$probe" "$root" --prepare "$cache"
frames="$root/frames.json"
run=("$root/qk_export" "$neutral" "$frames" "$root/taps")
"${run[@]}" > "$root/capture.log"
for layer in 0 3 10; do
  QWEN_PIVOT_ISOLATED_LAYER="$layer" QWEN_PIVOT_DUMP_LATENTS="$((layer == 0))" \
    "${run[@]}" > "$root/iso-$layer.log"
done
mkdir "$root/vae"
mv "$root"/taps/*.latent.f32 "$root/vae/"
"$py" "$probe" "$root" | tee "$root/comparison.log"
export QWEN_PIVOT_REFERENCE_TAPS="$root/taps"
for name in q3 q10 iso0 iso3 iso10; do
  (
    case "$name" in
      iso*) export QWEN_PIVOT_ISOLATED_LAYER=${name#iso} ;;
      q*) export QWEN_PIVOT_STOP_BLOCKS=$(( ${name#q} + 1 )) ;;
    esac
    QWEN_PIVOT_READOUT="$root/$name.f32" "${run[@]}" > "$root/native-$name.log"
  )
done
"$py" "$probe" "$root" --verify
"$py" scripts/qwen_image21_scene_search_gallery.py "$root"
"$py" - "$frames" "$root/selected.json" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    frames = json.load(f)
with open(sys.argv[2], "w") as f:
    json.dump([frames[i] for i in (0, 7, 15, 24)], f)
PY
export QWEN_PIVOT_PREFIX_BENCH=1
"$root/qk_export" "$neutral" "$root/selected.json" "$root" 2>&1 | tee "$root/prefix.log"
