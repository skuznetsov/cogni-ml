# Withheld detail on the tabletop videos

## Question and limits

Can an editor recover a visible detail after erasure, using two other views?
The original crop is the reference for scoring. The exercise simulates a
newly exposed region with a known answer. It does not show what was behind
a real occluder, recover the hidden blade inside a sheath, infer a dense
3D scene or test an automatic masking system. There is one seed, two target
frames and three hand-selected regions. Do not extrapolate a model ranking.

## Inputs

The two source observations per region are the first two camera-ray
neighbors in the [sparse geometry experiment](latent_landmarks.md).
The preparation command validates these IDs and rejects duplicate frame
identities or source hashes. Numbers are half-second sample indices in
upright IMG_6321 and IMG_6322. Review coordinates, native crop sizes and
binary erase polygons are in `scripts/qwen_image21_restoration.py`.

| Region | Target | Other views, in order | Hidden pixels |
| --- | --- | --- | ---: |
| Upper grip, including the cap | 22/64 | 21/4, 21/0 | 30,738 |
| Extended right hand including fingertips | 22/64 | 21/4, 21/0 | 39,501 |
| Top three lines of the printed panel | 22/27 | 22/26, 22/28 | 33,237 |

A human chose framing and the regions using the originals. Every target
pixel inside the polygon was then set to RGB (128,128,128) **before**
encoding. The instructions name the object or missing part, without the
wording, concentration, finger count or tip shape. The surrounding print,
lighting and geometry remain visible. The two real references contain
evidence of the desired details. The carton control is easier than the
figurine because it has nearly adjacent, approximately planar observations.
The held image was never an additional reference or a source of render
pixels. This is an offline, manually registered experiment.

## Four methods

1. **Transfer.** Register the first observed image using two points on the
   intact grip or cuff (2D similarity), or four visible print-frame
   junctions (homography). Copy the resampled first reference across the
   entire hole. This deliberately tests one simple warp including its
   background, without a separate matte, color correction or denoising.
2. **Qwen Image 2.1.** Supply the erased crop and the two unwarped reference
   crops to native editing with the whole polygon writable.
3. **Ideogram 4.6 Dev.** Use the same operation and semantic instructions
   with the native reference syntax for Ideogram.
4. **Hybrid, once per engine.** Keep registered pixels only where both
   donors have coverage and 5 × 5 mean absolute RGB disagreement is at most
   18 levels. For the figurine require both grays below 115. For the sword
   also require both reference grip polygons, since both backgrounds are
   dark. Erode the accepted region by two pixels. Erase the rest again
   and send the partial image with both references and the same instruction
   to the corresponding native path. The binary output mask protects the
   locked samples. A lock is agreement under a transform, never proof of
   truth. The second donor need not span the full crop.

The two hybrid runs are the two implementations of method four. Native
editing processes a 512 × 512 context at 12 steps with seed 1729. A common
seed fixes this experiment within each engine. The two engines need not
use identical noise. The mask controls the final composite. No claim is
made that the diffusion transformer computes only the missing tokens.
Neither the Studio UI nor any shipping inference default is changed.

## Reproduction

Use Python 3.12, OpenCV, NumPy, Pillow, SciPy and pytest. Supply the private
decoded source PNGs from the [video experiment](latent_video_memory.md),
the landmark JSON and the native model and binary paths. The raw tree has
`21/004.png`, `22/064.png` etc., upright 2160 × 3840. Use a fresh output
directory. No private photos, weights or generated images belong in Git.

```sh
set -eu
mkdir -p "$out"
export PYTHONDONTWRITEBYTECODE=1
export QWEN_IMAGE21_BIN_DIR IDEOGRAM46_BIN_DIR
export QWEN_IMAGE21_MODEL_DIR QWEN_IMAGE21_GGUF
export IDEOGRAM46_BF16_MODEL_DIR IDEOGRAM46_PACKED_MODEL_DIR
export IDEOGRAM46_ENABLE_EDIT=1 QWEN_IMAGE21_FAST_MMA=1
export QWEN_IMAGE21_SOLVER=euler QWEN_IMAGE21_ATTENTION_TILE=1
export QWEN_IMAGE21_ATTENTION_BF16_STAGES=0 QWEN_IMAGE21_FAST_MMA_DENSE_ATTENTION=1
export QWEN_IMAGE21_MM128_Q5_INPUT_FIRST=1 QWEN_IMAGE21_FAST_MMA_SHARED_K=0
export IDEOGRAM46_NF4_FUSED_GATE_UP=1 IDEOGRAM46_NF4_W64=1
export IDEOGRAM46_NF4_W64_ATTENTION_OUT=0 COGNI_IMAGE_TEXT_DIRECT_BF16=1
export COGNI_QWEN3VL_TEXT_METAL_ATTENTION=1 COGNI_QWEN3VL_TEXT_METAL_DOWN_PROJECTION=1
export COGNI_QWEN3VL_TEXT_METAL_GATE_UP=1 COGNI_QWEN3VL_TEXT_METAL_GQA=1
export COGNI_QWEN3VL_TEXT_METAL_MAPPED_WEIGHTS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1
python3 scripts/qwen_image21_landmarks.py --out "$out/landmarks.json"
experiment=scripts/qwen_image21_restoration.py
python3 "$experiment" --root "$out/data" prepare --source "$raw" --landmarks "$out/landmarks.json"
python3 "$experiment" --root "$out/data" transfer
python3 "$experiment" --root "$out/data" render --work "$out/release-direct"
python3 "$experiment" --root "$out/data" render --hybrid --work "$out/hybrid"
python3 scripts/qwen_image21_restoration_score.py --root "$out/data" \
    --direct-work "$out/release-direct" --hybrid-work "$out/hybrid" \
    --ocr-crops "$out/ocr" --out "$out/scores.json"
swiftc -O scripts/qwen_image21_video_ocr.swift -o "$out/recognize"
"$out/recognize" "$out"/ocr/*.png > "$out/ocr.json"
python3 -m pytest -q -p no:cacheprovider spec/qwen_image21_restoration*_spec.py
```

The two completed Qwen renders used the same local release binaries on Apple M2 Max
(Qwen Q4 GGUF, Ideogram NF4). The two queues overlapped. Their wall times
are diagnostic only. An interrupted preflight with an older build
produced no scored image. A new run with changed binaries, models, sources,
anchors, thresholds, prompts or seed requires remeasurement.

## Checks

- Independently repeat crop preparation from raw frames. Re-run transfer
  from only `masked.png`, `mask.png`, `ref1.png`, `ref2.png`. Require
  matching PNGs and metadata without access to the held image.
- Validate job hashes, saved native source and mask rasters, identical
  instructions for each paired run, fixed seed and step count. Compare
  decoded RGBA samples outside the full mask against the original and each
  hybrid lock against the partial input. File encodings can differ.
- Score RGB MAE on the full original mask and separately on the identical
  missing subset of both arms. Report local channel SSIM (11 × 11 Gaussian,
  sigma 1.5, mask centers) and thresholded Sobel edge F1 with a two-pixel
  square tolerance after excluding a three-pixel border. Neither metric
  measures character correctness. Verify the actual caps, protrusions,
  fingers and printed lines visually.
- Rectify the same hidden portion of the label into 960 × 312, suppress the
  surroundings and run Apple Vision without language correction. Treat
  readings that fail on the original as unreliable. The erased control
  must produce no words.

## Parked checkpoint, 2026-12-20

Research paused at the user's request to resume the editor. Only **two of
twelve** native renders completed, both on the sword with Qwen. Never use
this checkpoint to infer how Ideogram compares. The command sequence
above is the full protocol for a new run, not a claim that it ran through.

| Masked detail | Fixed transfer RGB MAE | Contour F1 | Locked / total |
| --- | ---: | ---: | ---: |
| Sword grip | 77.57 | 0.174 | 4,996 / 30,738 |
| Palm | 38.83 | 0.084 | 2,366 / 39,501 |
| Printed panel | 6.17 | 0.423 | 26,430 / 33,237 |

- The grip warp brought over the wrong dark background. The palm warp
  retained four visible protrusions but the highest was too low. The plane
  warp preserved the heading and 0.6%. Apple Vision read both correctly
  on the original and transfer, produced no text on the blind crop and
  misread the ingredient name even on the original. Do not use OCR alone.
- Sword Qwen direct vs hybrid RGB MAE 18.62 vs 16.78, contour F1 0.539 vs
  0.595. The identical writable subset instead gave 16.28 vs 16.33.
  The apparent improvement does not establish better generation. Qwen
  shortened the grip and invented a transverse collar. The hybrid retained
  the shaft higher up but left an abrupt narrow tip and a visible seam.
  Neither recovers the two little projections on the left of the cap.
- Independent re-preparation and transfer without original files matched
  all crops, transfer images, hybrid inputs and manifests byte for byte.
  Both finished jobs passed input and output hash, conditioning source,
  mask and paired prompt checks. Zero changed RGBA pixels outside either
  mask, including all 4,996 locked sites. The decoder gave alpha 254 on
  8,969 and 8,435 edited pixels respectively. The scorer retains this
  channel and counts it, without relaxing original input opacity.
- Resume **after the editor**. Retain both completed Qwen sword jobs.
  Archive the two incomplete Ideogram job directories and logs outside
  the work roots before resuming. In each work root, run `render` with
  `--cases sword --engines ideogram`, then `--cases palm text` for both
  engines, with `--hybrid` in the hybrid root only. Verify binaries,
  weights and all existing hashes first. Run the full score and OCR
  only then. If the fixtures or binaries changed, use a fresh directory.

The partial result can be audited with
`evaluate(root, direct_work, hybrid_work, names=["sword"], models=["qwen"])`
from the scoring module. The default CLI requires the complete matrix.
