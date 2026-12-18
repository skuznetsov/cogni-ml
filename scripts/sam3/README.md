# Native SAM 3 click runtime

`sam3-click` runs SAM 3's point tracker in process through [`sam3rs`](https://crates.io/crates/sam3rs), using its native Metal backend on Apple silicon. It starts no Python interpreter or inference service and has no online model-download feature enabled. Build dependencies are resolved at build time; inference reads only the local bundle.

## Model bundle

Pass a directory containing these three files:

```text
model.safetensors
vocab.json
merges.txt
```

The BPE files are required by the library loader even though this CLI uses point prompts only. No `tokenizer.json` conversion is needed. Obtain the checkpoint and tokenizer under the applicable SAM 3 license. Build with Rust 1.96 or newer on Apple silicon with macOS 26.1 or newer:

```sh
CARGO_TARGET_DIR=/path/to/artifacts scripts/sam3/build.sh
```

The build script extracts the SHA-256-pinned `sam3rs` 0.4.0 crate into the Cargo target directory and applies `sam3rs-0.4.0-metal-copy.patch`. The patch constructs each Metal cooperative tensor accumulator independently instead of copying it, which works around a compile error in the current Apple Metal 4 headers. In both affected kernels, upstream immediately writes zero to every accumulator before use; the independent destinations retain that explicit initialization. This source-level change does not establish numeric parity, which still requires model-output comparison. The script does not modify Cargo's registry cache. Set `SAM3_CLICK_BIN` to `$CARGO_TARGET_DIR/release/sam3-click` and `SAM3_MODEL_BUNDLE` to the model directory for Studio. The checkpoint and tokenizer are read from the model directory; model inference has no network or Python dependency.

## Segment and refine

```sh
sam3-click \
  --model "$SAM3_MODEL_BUNDLE" \
  --image /path/to/input.png \
  --point +120,90 \
  --point -310,140 \
  --output /path/to/mask.png
```

Coordinates are decoded source-image pixels with a top-left origin. Pass all positive and negative clicks on every call. In single-call mode the helper encodes the image once and returns one refined mask. The output is an 8-bit grayscale PNG at source dimensions (`0` outside, `255` inside). Use `--precision bf16` to run the vision trunk in BF16; default `fp32` is the reference mode. Transparent input pixels are composited over neutral gray before encoding, so hidden RGB under zero alpha does not affect segmentation.

## Resident worker

Start `sam3-click --model /path/to/bundle --worker`. Write one JSON object per
line to stdin and read one JSON object per line from stdout. There is no startup
handshake. A request looks like this.

```json
{"id":"request-uuid","image":"/path/to/revision.png","output":"/path/to/unique-mask.png","points":["+120,90","-310,140"]}
```

The image must be an absolute path to an immutable document revision. The worker
retains only the most recent embedding, keyed by that path. Use a new path for
each revision and a fresh output path for each request. The worker refuses to
overwrite existing outputs. A successful response contains `id`, `ok`, `hit`, and
`load_us`, `encode_us`, `decode_us` in microseconds. Load time is reported
on the first request and encode time is zero on a hit. Encoding time includes
reading and compositing the image. Decoding time excludes writing the PNG.
Failures return `{"id":"request-uuid","ok":false}` and details on stderr.
Closing stdin terminates the worker.
