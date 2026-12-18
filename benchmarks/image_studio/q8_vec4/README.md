# Four-channel Q8 replay on M2 Max

This isolated benchmark takes saved native projection inputs and outputs from
the Qwen Image 2.1 Q4 model. It keeps the production 4×8 static kernel's
K32 loop, lane assignment, multiply order and SIMD reductions. The second
pipeline reads four output channels at the same K position via `char4`,
with one `half4` of scales per block. The packer preserves all Q8_0 bits and
reuses one 17 MiB buffer. The benchmark never writes the GGUF or changes
the Studio pipelines.

From the repository root, pass a new output directory and one or more
saved fixture directories. Allow 576 MiB per fixture for output tensors.

```sh
make build/bridge.o
python3 -B benchmarks/image_studio/q8_vec4/replay.py "$QWEN_IMAGE21_GGUF" \
  "$HOME/q8-replay-$(date +%Y%m%d-%H%M%S)" \
  "$PANEL/type-07/fixture" "$PANEL/scene-12/fixture"
```

The original local panel is `generation-quality/qwen-q8-vec4-q82Qhv`.
Its capture tool and inputs stay in that directory. The replay accepts
already captured projections. A Studio latent dump alone is insufficient.

## Fixture contract

A fixture contains `manifest.json` and 15 row-major, little-endian FP32
files, each 4096×4096. For every layer in `00`, `15`, `31`, use the prefix
`layer-NN-` and the following names.

- `qk-input.f32` contains the normalized image rows shared by Q and K.
- `q-output.f32` and `k-output.f32` precede RoPE.
- `out-input.f32` contains the attended rows for the output projection.
- `out-output.f32` contains the output projection before the residual.

The manifest gives `shape` as `[4096, 4096]`, `step_1_based` as an integer
and `files` as a filename-to-SHA256 dictionary. Set `updated_step_byte_parity`
to true only after comparing the capture's post-Euler latent to the original
Studio step. The replay verifies tensor hashes and trusts the capture's
latent check. It never runs Euler or VAE.

## Measurements

The runner builds in the output directory and runs each fixture through
`scripts/run_safe.sh`. Each `case-NN` has a `measure.log`, a `summary.json`
and nine outputs in `vec4/`. A and C use the same stock pipeline and B
uses packed weights. For each projection, the probe warms both pipelines,
times two ABBA and two BAAB groups, and measures drift with ACCA and CAAC.
Only GPU command times enter the means. Each output buffer is poisoned
before dispatch and checked byte by byte after completion, including the
warm-ups and duplicate controls. The runner also checks each saved B output
with `cmp`. Pack time is separate and excludes weight verification.

The replay now compiles both specializations of the serving shader and uses
the worker's packer. It times packing and projection separately. Only a
resident run exercises scratch reuse in the same encoder across projections.
See the [measured results](../../../docs/metal-kernel-audit-m2-max.md).
