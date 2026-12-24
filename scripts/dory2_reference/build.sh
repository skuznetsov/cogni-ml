#!/bin/bash
set -euo pipefail
if [ "$#" -ne 2 ]; then
  echo "Usage: $0 PINNED_LLAMA_CHECKOUT EXTERNAL_BUILD_DIRECTORY" >&2
  exit 2
fi
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SOURCE="$(cd "$1" && pwd)"
BUILD="$2"
python3 "$HERE/instrument.py" "$SOURCE"
cmake -S "$HERE" -B "$BUILD" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_OSX_ARCHITECTURES=arm64 -DDORY_LLAMA_SOURCE="$SOURCE"
"$ROOT/scripts/run_safe.sh" "$(command -v cmake)" 1800 12288 \
  --build "$BUILD" --target dory2-reference --parallel 5
