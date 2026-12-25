#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
make build/bridge.o
link="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
for target in dory2 dory2_verify dory2_speculative dory2_ngram_bench; do
  scripts/run_safe.sh "$(command -v crystal)" 300 10000 build "examples/$target.cr" \
    --release --link-flags "$link" -o "build/$target"
done
