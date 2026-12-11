# Ideogram 4.6 Dev on Metal

The native route consumes the original FP8 E4M3FN and bitsandbytes NF4 transformer bytes. A Metal threadgroup decodes its weight panel, applies the checkpoint scale and BF16 rounding, and feeds the decoded values to an F32-accumulating SIMD matrix multiply. There is no device-wide expanded weight tensor. NF4 uses the checkpoint's 16-value codebook, its original high-nibble-first order, and one F32 scale per 64 logical weights. Bias is added before the activation rounds to BF16.

## Source pins

| Component | Revision |
| --- | --- |
| [Ideogram upstream](https://github.com/ideogram-oss/ideogram4.6/tree/8d4685de27e2ba222dee8c757842c923f4cbb67d) | `8d4685de27e2ba222dee8c757842c923f4cbb67d` |
| [Ideogram Dev BF16](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | `3293483fef40536b15b2edbb9696ecb870432493` |
| [Ideogram Dev FP8](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-fp8) | `ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72` |
| [Ideogram Dev NF4](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-nf4) | `9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf` |
| [Qwen-Image-2.1 components](https://huggingface.co/Qwen/Qwen-Image-2.1) | `790c92633540aa0cb11d9abf19eb46d861714758` |
| [Qwen-Image-2.1 Q4_K_M GGUF](https://huggingface.co/realrebelai/Qwen-Image-2.1_GGUFs) | `8d393b750593a72ee040fe7d40611f479ccee679`, SHA-256 `51998ad7c068ce7d68e233237537900ffe874ab4d5c72e20758f5f18ceb15b8a` |

## Projection and block checks

At 1057 tokens on Apple M2 Max, both official block-zero QKV projections matched the BF16-dequantized FP32 dot-product oracle over all outputs. The BF16 output route had maximum normalized error 0.00312 against the unrounded FP32 output. Timings are three warmed serial command pairs with host submission and wait.

| Official QKV | Weight and quantization bytes | Packed median | Pre-expanded BF16 median |
| --- | ---: | ---: | ---: |
| FP8 | 63,756,288 | 22.85 ms | 16.67 ms |
| NF4 | 35,831,872 | 22.77 ms | 16.70 ms |

Both pre-expanded controls use 127,401,984 weight bytes. The packed route reduces residency on this shape. BF16 split QKV was independently compared to the first real reference activation `[1,1065,4608]`. Every output was finite and within two BF16 ULP.

The full blocks use matching BF16 rounding points for AdaLN, Q/K RMSNorm, three-axis RoPE, residuals, and SwiGLU. The fixture uses 33 text tokens and a 32×32 image grid at the official image position offset. Both attention routes match the respective official checkpoint's first block with relative RMS error under 0.000015. Warmed medians include three alternating-order pairs of full block invocations on M2 Max.

| Official block | Original attention | Tiled attention | Maximum difference versus reference |
| --- | ---: | ---: | ---: |
| FP8 | 171.14 ms | 105.37 ms | 0.00390625 |
| NF4 | 170.09 ms | 105.79 ms | 0.001953125 |

## BF16 image baseline

Run the pinned upstream code in a Python environment with Torch 2.15.0 and Transformers 5.27.1, using a local copy of the gated BF16 snapshot. The reference wrapper builds the original Float64 schedule on CPU for compatibility with MPS.

```sh
PYTHONDONTWRITEBYTECODE=1 "$IDEOGRAM_PYTHON" spec/ideogram46_reference_spec.py
RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh "$IDEOGRAM_PYTHON" 1800 46000 \
  scripts/ideogram46_reference.py --weights "$IDEOGRAM_BF16" --output-dir "$REFERENCE" \
  --width 512 --height 512 --seed 1729 --capture-qkv --compare-compact-text \
  --prompt 'A red enamel teapot on the left and one cobalt-blue cup on the right, cream tabletop, soft side light, studio product photograph, no lettering.' \
  --prompt 'A minimal Art Deco travel poster with the exact large headline "NIGHT TRAIN" and the exact smaller text "NEW YORK", black and gold, crisp lettering, no other text.'
```

The 12-step MPS BF16 run took 46.70 and 45.19 seconds for denoising. The teapot and cup appeared in the requested positions. The poster rendered both exact strings with black and gold type on a cream card. Compact text conditioning reduced median isolated encoding from 2.649 to 0.201 seconds on the first prompt, with max/mean absolute feature changes 18.0/0.0289. The reference defaults to full conditioning.

## Reproduce the native checks

```sh
make build/bridge.o
crystal spec spec/ideogram46_flow_match_spec.cr
crystal build --release \
  --link-flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++" \
  spec/ideogram46_quantized_projection_spec.cr -o build/ideogram46_quantized_projection_spec

"$IDEOGRAM_PYTHON" spec/support/ideogram46_quantized_projection_reference.py \
  --format fp8 --projection qkv --tokens 1057 --shard "$FP8_QKV_SHARD" --output "$FP8_PROBE"
IDEOGRAM46_QUANTIZED_PROBE="$FP8_PROBE" IDEOGRAM46_QUANTIZED_SHARD="$FP8_QKV_SHARD" \
  RUN_SAFE_PASSTHROUGH_STDIO=1 scripts/run_safe.sh build/ideogram46_quantized_projection_spec 180 4096
```

For NF4 use `--format nf4` and an environment with bitsandbytes 0.51.0. For full-block parity generate `spec/support/ideogram46_block_reference.py` outputs using the same snapshot named by `IDEOGRAM46_BLOCK_MODEL` and pass the generated directory as `IDEOGRAM46_BLOCK_PROBE` to the linked `spec/ideogram46_text_to_image_block_spec.cr` binary. Set `IDEOGRAM46_BENCHMARK_BLOCK=1` for three alternating-order block timing pairs.

Re-run the model-backed guards after a checkpoint, kernel, reference library, compiler, or device change.
