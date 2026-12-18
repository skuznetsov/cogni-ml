# Four-channel Q5_K replay on M2 Max

This experiment isolates the Qwen Image 2.1 Q4 checkpoint's Q5_K gate/up
projection on 4,096 image rows. It uses the production input-first MM128
kernel with its original K32 loop, four ordered K8 MMA iterations per panel,
double buffering, barriers and FP32 stores. The runner pins the source hash
and substitutes only the weight loader and its calls in a temporary copy.
Review the kernel boundaries before updating the pin.

The GPU packer groups 64 channels by superblock. It preserves the original
FP16 scale and minimum bits and transposes the remaining 172 bytes into
channel vectors. The 66 MiB shared buffer holds one compressed matrix.
The loader reads four channels via `half4` and `uchar4` and dequantizes into
the existing threadgroup tile. There is no full FP16 weight copy. All 256
threads participate in the projection. Choose 64, 128 or 256 to stage weights.

## Running the replay

Use a new output directory on an M2 Max. Set `QWEN_IMAGE21_GGUF` to the
matching checkpoint and `PANEL` to the capture directory. Allow 1,152 MiB
per fixture for saved outputs, plus build products. From the repository root
run the following commands.

```sh
make build/bridge.o
python3 -B benchmarks/image_studio/q5k_vec4/replay.py --loaders 128 \
  "$QWEN_IMAGE21_GGUF" "$HOME/q5k-replay-$(date +%Y%m%d-%H%M%S)" \
  "$PANEL/scene-12/fixture" "$PANEL/type-07/fixture"
```

The original local panel is `generation-quality/qwen-q5k-vec4-CgxEiw`.
Its capture code and tensors stay outside Git. A fixture contains
`manifest.json` and six row-major little-endian FP32 files. For each of
`00`, `15` and `31`, provide `layer-NN-input.f32` (64 MiB) and
`layer-NN-output.f32` (384 MiB). The manifest fields are as follows.

- `shapes.input` is `[4096, 4096]` and `shapes.output` is `[4096, 24576]`.
- `tensor` is `gate_up`, `weight_type` is `Q5_K` and `layers` is `[0, 15, 31]`.
- `step_1_based` identifies the capture step. The panel uses 7 and 12.
- `files` maps each filename to its SHA-256 digest.
- Set `updated_step_byte_parity` to true only after comparing the stock
  capture's post-Euler latent with the saved Studio step. The probe trusts
  that flag and verifies the six tensor hashes. It runs no Euler or VAE.

## Timing and verification

Each case runs under `scripts/run_safe.sh` and writes `measure.log`,
`summary.json` and three outputs under `vec4/`. A and C run the identical
stock pipeline. B reads already packed weights. P packs and projects in
one command buffer. Per layer, two ABBA and two BAAB groups measure B.
APPA and PAAP measure P against their own stock controls. ACCA and CAAC
estimate drift. The runner averages each pair within a group and compares
the means across groups. GPU command times exclude warm-up, conversion
of the common activation to FP16, CPU checks and file I/O.

Every dispatch starts with a poisoned output and must match the saved
FP32 bytes. A separate untimed pack and projection starts with a buffer
full of 0xff to detect stale weights. A CPU walk checks the packed bytes
against GGUF. Deliberate bit flips test all five fields and the last output
byte. The runner also uses `cmp` on the three saved B outputs.

See the [M2 Max measurements](../../../docs/metal-kernel-audit-m2-max.md#qwen-image-q5_k-four-channel-replay-on-december-17).
