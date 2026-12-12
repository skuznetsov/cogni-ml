#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
TARGET_DIR=${CARGO_TARGET_DIR:-"${TMPDIR:-/tmp}/cogni-sam3-click-target"}
CARGO_HOME_DIR=${CARGO_HOME:-"$HOME/.cargo"}
CRATE_SHA256=b4ca470a38a1a9b16d9a61484cd3025ebd92f0bbfea86a8ba55448ad210a91e6
CRATE_NAME=sam3rs-0.4.0.crate
DOWNLOAD_TMP=
STAGE_DIR=
LOCK_DIR=
LOCK_HELD=0

cleanup() {
    if [ -n "$DOWNLOAD_TMP" ] && [ -f "$DOWNLOAD_TMP" ]; then
        rm -f "$DOWNLOAD_TMP"
    fi
    if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
        rm -rf "$STAGE_DIR"
    fi
    if [ "$LOCK_HELD" -eq 1 ] && [ -n "$LOCK_DIR" ]; then
        rmdir "$LOCK_DIR" 2>/dev/null || true
    fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

sha256_file() {
    shasum -a 256 "$1" | awk '{print $1}'
}

mkdir -p "$TARGET_DIR"
TARGET_DIR=$(CDPATH= cd -- "$TARGET_DIR" && pwd)

CRATE_ARCHIVE=
for candidate in "$CARGO_HOME_DIR"/registry/cache/*/"$CRATE_NAME"; do
    if [ -f "$candidate" ]; then
        CRATE_ARCHIVE=$candidate
        break
    fi
done

CACHE_DIR="$TARGET_DIR/crate-cache"
mkdir -p "$CACHE_DIR"
if [ -z "$CRATE_ARCHIVE" ] && [ -f "$CACHE_DIR/$CRATE_NAME" ]; then
    CRATE_ARCHIVE="$CACHE_DIR/$CRATE_NAME"
fi

if [ -z "$CRATE_ARCHIVE" ]; then
    DOWNLOAD_TMP=$(mktemp "$CACHE_DIR/$CRATE_NAME.XXXXXX")
    curl -fLsS "https://static.crates.io/crates/sam3rs/$CRATE_NAME" -o "$DOWNLOAD_TMP"
    DOWNLOADED_SHA256=$(sha256_file "$DOWNLOAD_TMP")
    if [ "$DOWNLOADED_SHA256" != "$CRATE_SHA256" ]; then
        printf 'sam3rs 0.4.0 archive SHA-256 mismatch: %s\n' "$DOWNLOADED_SHA256" >&2
        exit 1
    fi
    mv "$DOWNLOAD_TMP" "$CACHE_DIR/$CRATE_NAME"
    DOWNLOAD_TMP=
    CRATE_ARCHIVE="$CACHE_DIR/$CRATE_NAME"
fi

ACTUAL_SHA256=$(sha256_file "$CRATE_ARCHIVE")
if [ "$ACTUAL_SHA256" != "$CRATE_SHA256" ]; then
    printf 'sam3rs 0.4.0 archive SHA-256 mismatch: %s\n' "$ACTUAL_SHA256" >&2
    exit 1
fi

PATCH_SHA256=$(sha256_file "$SCRIPT_DIR/sam3rs-0.4.0-metal-copy.patch")
PATCH_ID=$(printf '%s:%s\n' "$CRATE_SHA256" "$PATCH_SHA256" | shasum -a 256 | awk '{print $1}')
PATCHED_DIR="$TARGET_DIR/cogni-sam3rs-$PATCH_ID"
MARKER="$PATCHED_DIR/.cogni-sam3rs-patched"
source_is_ready() {
    [ -f "$MARKER" ] && [ "$(cat "$MARKER")" = "$PATCH_ID" ]
}

if ! source_is_ready; then
    LOCK_DIR="$PATCHED_DIR.lock"
    if mkdir "$LOCK_DIR" 2>/dev/null; then
        LOCK_HELD=1
        if ! source_is_ready; then
            if [ -e "$PATCHED_DIR" ]; then
                printf 'refusing to replace incomplete patched source tree: %s\n' "$PATCHED_DIR" >&2
                exit 1
            fi
            STAGE_DIR=$(mktemp -d "$TARGET_DIR/.sam3rs-stage.XXXXXX")
            tar -xzf "$CRATE_ARCHIVE" -C "$STAGE_DIR" --strip-components=1
            patch -s -d "$STAGE_DIR" -p1 < "$SCRIPT_DIR/sam3rs-0.4.0-metal-copy.patch"
            printf '%s\n' "$PATCH_ID" > "$STAGE_DIR/.cogni-sam3rs-patched"
            mv "$STAGE_DIR" "$PATCHED_DIR"
            STAGE_DIR=
        fi
        rmdir "$LOCK_DIR"
        LOCK_HELD=0
    else
        attempts=0
        while [ "$attempts" -lt 120 ]; do
            if source_is_ready; then
                break
            fi
            sleep 0.25
            attempts=$((attempts + 1))
        done
        if ! source_is_ready; then
            printf 'timed out waiting for patched source tree: %s\n' "$PATCHED_DIR" >&2
            exit 1
        fi
    fi
fi

cargo build \
    --release \
    --locked \
    --manifest-path "$SCRIPT_DIR/Cargo.toml" \
    --target-dir "$TARGET_DIR" \
    --config "patch.crates-io.sam3rs.path=\"$PATCHED_DIR\"" \
    "$@"

printf 'Built %s/release/sam3-click\n' "$TARGET_DIR"
