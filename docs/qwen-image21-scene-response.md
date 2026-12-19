# Experimental portrait lighting response

This offline experiment fits a separate head for each frozen VAE. No Studio
route loads it by default. It works on one 512 × 512 scene at a time. The
source and basis are kept in float32. An edit uses no prompt, landmarks,
reference image, pixel mask or denoising step.

## Model

The input is a 32 × 32 packed grid with 64 channels for Qwen Image 2.1 or 128
for Ideogram 4.6 Dev. Use the decoder's token order. In particular, convert
Ideogram reference packing into decoder order before analysis. A pointwise
projection and four residual 3 × 3 convolutions with dilation 1, 2, 4, 1
predict a scalar source coordinate s and three spatial response tensors B.
The scalar represents horizontal key light in the training distribution.
It has no calibration in degrees.

For a requested coordinate t in [-1, 1], compute

    Z(t) = Z + (t - s) B1 + (t² - s²) B2 + (t³ - s³) B3

The reverse operation sets t = -s, so the even term cancels. Supervision at
other targets is needed to constrain B2. A second loss compares two different
starting lights rendered to the same third light. Exact identity at t = s
comes from retaining Z. This does not imply that the model estimates geometry,
albedo or visibility correctly, or that reanalyzing Z(t) inverts an edit.

## Offline training

The training script requires NumPy and MLX. Its module header specifies the
file layout. All five images of a view must align geometrically. The scalar
levels are -0.95, -0.52, 0, 0.52 and 0.95 in filename order. The four soft
maps weight training or validation only. Keep every view of a person in one
split. The script checks metadata IDs for overlap. The caller must verify
identity labels, image alignment and codec packing.

```sh
python3 scripts/qwen_image21_train_scene_response.py DATA qwen OUT/qwen \
  --train a0 a1 b0 b1 c0 c1 d0 d1 f0 f1 g0 g1 h0 h1 i0 i1 --valid j0 k0
```

Repeat with codec `ideogram` and output `OUT/ideogram`. The best validation
checkpoint is exported to a private output directory. Use it after the job
finishes. `selection.json` records the split and score. `model.json` identifies
the codec, width and format version. `weights.f32` contains little-endian
float32 input means, standard deviations, then weight and bias pairs for
the stem, four convolutions (OHWI), light head and basis head. The dataset,
VAE weights and learned checkpoints are external.

## Native inference

```crystal
require "./src/ml/models/qwen_image21/studio/scene_light_response"

head = ML::QwenImage21::Studio::SceneLightResponse.load("OUT/qwen", "qwen")
scene = head.analyze(source) # Array(Float32), decoder order
edited = scene.reverse
neutral = scene.render(0_f32)
subset = scene.render_tokens(-scene.light, [528, 529])
undo = scene.original
```

Keep the scene while changing only the target light. Reanalyze after a source,
codec, packing or checkpoint change. The retained tensors occupy 1 MiB for
Qwen and 2 MiB for Ideogram, excluding working storage and model weights.
The subset method gathers the same values as a full render at the requested
row-major token indices in caller order. It does not choose a local mask or
enforce a pixel boundary. Changing the global light normally affects every
token. Both VAE decoders use spatial attention, and Ideogram also uses
GroupNorm. A crop-only decode cannot promise the exact full-frame result.

Run `crystal spec spec/qwen_image21_scene_light_response_spec.cr` to check
layout, dilation and padding, analytic edits, immutable source recovery,
subset parity and malformed inputs. Validate new weights on disjoint people
and inspect decoded eyes, nose shadows, skin, hair and background before
considering a UI integration.
