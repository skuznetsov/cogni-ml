# Does one word steer a fixed cube in HyNomas?

Scene Lab, 2026-12-21. The [free video experiment](hy_box_film.md)
at `39897b6d` let the model choose its initial layout. This test fixes
the input picture, removes the second object and asks a simpler question.
With the same history and future noise, can changing *left* to *right*
reverse the direction of a single object?

**Yes on seed 9017 with the second description.** The initial description
produced zero clean slides in six clips. Adding motion to the scene
description while retaining the same action produced three direct slides
in six clips. Only 9017 passed both directions without a large reversal.
The other two seeds show why checking the final displacement is insufficient.
All 1,440 frames across both wordings were usable. This is a paired pilot
on one synthetic scene with an adaptively chosen follow-up.

## First wording

Zero of three seeds passed both directions. One of six commands
passed the initial center test. Visual review and the two-edge check
rejected that case as a change of shape. Five continuations stayed still.
All 720 generated frames had a usable red center and registered tabletop.
The repeated-photo control moved +0.318 px relative to the table in 120
frames. Small signed values below that scale carry no directional evidence.

| Seed | Command | Screen dx | Table dx | Table dy | Area ratio | Interpretation |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| 9017 | left | −0.19 | −0.10 | +0.15 | 0.995 | Still |
| 9017 | right | −0.15 | −0.10 | +0.11 | 0.995 | Still |
| 35161 | left | −0.14 | −0.10 | +0.10 | 0.997 | Still |
| 35161 | right | −0.14 | −0.07 | +0.09 | 0.997 | Still |
| 52489 | left | −0.14 | −0.07 | +0.14 | 0.998 | Still |
| 52489 | right | +35.28 | +49.09 | +3.21 | 2.277 | Split, then elongation |

Distances are in source pixels for the registered columns. Area is
the ratio of median red pixels on screen in the last and first windows.
The two samples within every seed diverged at step one and retained
different latent hashes after all eight steps. Final left/right latent
RMS differences were 0.01588, 0.01381 and 0.90282 in table order.
The largest difference corresponded to the most obvious failure.

At frame 48 of 52489/right a second red face emerges to the right.
Two adjacent forms are visible by frame 55. The intervening seam fades
and a single wide cuboid remains by frame 119. Center tracking alone
confuses growth with translation. Replaying the six H.264 previews
preserved every center classification. On 52489/right it gave +49.08 px
for the center, **−13.97 and +112.59 px** for the left and right edges
and **2.161×** the original width after registration. The other five
width ratios ranged from 0.991 to 1.005. Across all 600 frames in
those five clips the largest absolute horizontal excursion from the
initial eight-frame median was under 0.24 px. A brief out-and-back
motion would have shown up in this check.

The edge audit is **post hoc**. Use the median left and right silhouette
edges across the central half of the red component, projected at center
height. For `translation_consistent`, both edges must move more than
15.36 px in the center's direction and the width ratio must be in
[0.8, 1.25]. The original `direction_match` still reports the center test.
This check rejects simple growth and still needs visual review for rotation,
identity changes and shape distortions. It is specific to this fixed-view
task. These three seeds give no reliable estimate of other prompts or
resolutions. Keep downstream mechanical coupling tests gated on actual
single-object translation.

## Test fixed before sampling

* One [render](../scripts/hy_box_i2v_fixture.py) of a red wooden cube
  near (253, 143) on a textured tabletop at 512 × 288. The visible
  horizontal extent of the cube is approximately 108 px. All six movies
  use the same PNG, SHA-256
  `9f185c5605b6179a6dd37807441dc2839607db2b053ef86e966bc34aa31fe24e`.
* Seeds 9017, 35161 and 52489, two [commands](../spec/fixtures/hy_box_i2v/prompts.json)
  per seed. The cube should slide horizontally one cube width and stop
  in full view, keeping its orientation. The camera is asked to stay
  locked. The image is a fixed **history segment**. The first visible
  frame of the continuation is generated freely.
* [Measure](../scripts/hy_box_i2v_motion.py) the red component center on
  decoded RGB rounded to 8 bits before H.264. Fit a separate SIFT/RANSAC
  homography to the reference tabletop for every frame. Exclude red
  regions with a safety margin. Require at least 12 spatially spread
  inliers and 45% consensus, plus scale and reprojection checks.
  Inverse-project the center into source coordinates. This approximates
  table-relative translation since the center lies above the plane.
  A morphing cube or background can bias the estimate.
* Subtract the median of frames 0–7 from the median of 112–119.
  Require at least five usable samples in each window and 65% coverage
  overall. Missing evidence stays unavailable. Horizontal shifts must
  exceed 3% of the width (15.36 px) in the requested direction.
  Both commands must pass separately for a seed to count as steered.
  A difference between the arms alone cannot pass. Inspect the trajectory,
  vertical drift, size and source offsets for jumps or a return to center.
  Distance, identity, orientation and coming to rest require separate checks.

## Inference path

1. Use the pinned Qwen2.5-VL-7B video template, hidden state 26 and a
   108-token prefix crop. The hand-authored T0 caption has 166 valid
   tokens. Each T1 caption has 125. Only token 84 changes (zero-based).
   The valid hidden prefix preceding that token is identical. There is
   no prompt rewriter, motion tensor, injected translation or latent mask.
2. [Encode the source](../scripts/hy_box_i2v_reference.py) with upstream
   `a31c0fe0bcc4`, `hymm/pipeline/reference_image.py`. DCAE-V processes
   120 identical RGB frames with temporal context. Keep all 30 × 9 × 16
   sites with 32 channels each. The float32 export of the BF16 reference
   has raw payload SHA-256
   `3be58ea3392e62ec207e0b49b3367c8ea36af0fbc60db151ae4dea8b30b65162`.
3. [Run the cache path](../scripts/hy_box_i2v.py) of the distilled
   `bac719a8` DiT. Match the interactive CPU BF16 noise timeline in
   `hymm/pipeline/causal_ar.py` (120 s, 720 latent frames). Use the next
   draw to noise T0 with sigma 0.206897. Skip T0 denoising and write
   K/V once per seed in all 54 blocks. Both arms read that history and
   start from the same noise slice [30, 60) with temporal RoPE offset 30.
   Use eight shifted Euler steps, shift 5, guidance 1.
4. The upstream function `_compute_action_video_windows` returns
   `None` for a single action spanning the whole segment. A three-second
   action instead gave windows [0, 18) and [18, 30). The compact attention
   adapter only supports the full-duration fixture. An early masked pilot
   was stopped and excluded. The reported run uses full within-segment
   attention in both T0 and T1.
5. [Decode](../scripts/hy_box_i2v_decode.py) the last five clean T0 slots
   followed by all 30 T1 slots. The [Crystal Metal driver](../examples/hy_box_i2v_decode.cr)
   uses the 36-block PixelUMM-FT cache, six overlapping ten-slot windows,
   stride five and the same decoder noise (seed 42, positions 25–59) for
   every movie. Drop the first 20 reconstructed frames. All 120 frames
   shown at 24 fps belong to T1. As a static control, feed the clean T0
   slots again in place of T1. That tests decoding and tracking only.

This runs the image-reference lifecycle on Apple Silicon. The DiT uses
PyTorch 2.8 MPS, compact valid text and dense SDPA in the upstream cache
blocks. PixelUMM noise and rotary tables use the locally pinned
`911cea6458a8` sources on PyTorch 2.6. The grid is smaller than the
1280 × 720 preset. Numerical parity with distributed CUDA is untested.

## Second wording

After the first stationary result, we selected seed 9017 for a
separate pair. The baseline description explicitly holds the grain and
light constant. The [second description](../spec/fixtures/hy_box_i2v/motion-first.json)
opens with the cube moving and revealing the tabletop. We kept the action
sentence, camera sentence, source, seed and sampling parameters fixed.
The follow-up tests a change to the whole description, including the
introductory phrase. It cannot isolate the contribution of each word.

Both sets of model inputs match the pinned per-segment serializer with
event-local action times. They are hand-written *encoder inputs*. The
optional online rewriter validates an earlier schema with absolute
timestamps and a required introductory phrase for follow-ups. The second
description also meets that convention. The first omits the phrase.

In the second pair the T1 inputs have 153 valid tokens and differ at
token 112 only. On seed 9017 the final left/right latent RMS difference
rose from 0.01588 to 0.70026. Matching a 5 × 4 site patch from the
reference against the last latent slot suggested opposite horizontal
shifts (−2 and +5 columns). This exploratory signal prompted a repeat
on seeds 35161 and 52489 with the same second description. Use the
decoded trajectories and edge check above for the direction verdict.

On 9017 both edges moved left (−73.88 and −68.33 px) or right
(+148.13 and +147.70 px). The first eight-frame median stayed within
0.1 px horizontally of the source in both arms. The left trajectory
covered most of the five seconds. The right trajectory reached +145.68 px
by frames 72–79 and ended at +146.27 px. The screen and table estimates
agree to 0.2 px. This is genuine bidirectional steering in the sampled
continuations. The distance request was one cube width, about 108 px.
Both directions missed it by more than 30 px.

### Endpoint versus path

The coarse match for 35161/right suggested a reversal. Before decoding
that clip we added a separate, exploratory path check. Split the registered
trajectory into 15 consecutive eight-frame windows, requiring five valid
samples per window. Take the median x-coordinate and change its sign for
the left command. Measure the largest drop from the running maximum of
this signed coordinate. A direct translation must pass the direction and
edge checks and keep this drop at or below 15.36 px. This is a screen for
large reversals. It can miss short excursions within a window.

On 35161/right the cube first moved left by about 119 px. Its median
position stayed left of the starting point through frames 88–95. It
crossed the origin and ended at +60.71 px, still moving. Both edges
agreed on a rightward net displacement. The 119.26 px backtrack and
contact sheet reject a direct rightward slide. On 35161/left it reached
−125.66 px and held there.

| Seed | Command | Table dx | Left edge dx | Right edge dx | Width ratio | Backtrack | Direct |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 9017 | left | −71.37 | −73.88 | −68.33 | 1.051 | 0.13 | Yes |
| 9017 | right | +146.27 | +148.13 | +147.70 | 0.996 | 0.00 | Yes |
| 35161 | left | −125.66 | −130.53 | −120.04 | 1.097 | 0.13 | Yes |
| 35161 | right | +60.71 | +65.02 | +58.56 | 0.941 | 119.26 | No |
| 52489 | left | −23.98 | −23.99 | −22.94 | 1.010 | 41.40 | No |
| 52489 | right | +16.49 | +13.27 | +20.62 | 1.067 | 120.95 | No |

On 52489 the cube traveled in the requested direction in both clips
before turning back. The eight-frame medians reached −65.38 and +137.44 px.
In the right arm the last eight frames alone span 49.43 px. Their median
of +16.49 px barely passes the center threshold, while the last frame is
at −6.12 px. The left edge also fails the displacement threshold.

The first eight-frame window beyond ±15.36 px had the requested sign
for five of six clips. All six final center medians had the requested
sign beyond that threshold. Five passed the two-edge check and three
passed the direct-path check. The latter three had less than 0.4 px
of x variation in their final eight frames. These are separate properties.
Every second-wording arm was measured before compression. Replaying
the previews gave the same direct-path decisions. The saved raw center
tracks support the backtrack calculation even for clips decoded before
that field was added.

For each seed we verified identical reference text, source latents,
noisy T0 input, T1 starting noise and schedule across wordings. The
decoder noise and rotary tables matched across all clips and the control.
The second description changed both the text and its token positions.
The result supports using an explicit change of state in future prompts.
It does not establish which phrase triggered motion or whether the model
encodes an underlying force law. The next discriminating test is to
specify the destination and stationary final state in the scene description
and require the slide and hold on unused seeds before adding a second cube.

## Local replay

Use a fresh output directory, the pinned models under
`/opt/mldata_ssd/models/hy-nomas`, Blender 5.3.1 and ffmpeg. Run from
the repository root. The two Python runtimes are the local model and
measurement environments. Set `R` to a fresh path outside the repository.

```bash
set -e
: "${R:?choose a fresh experiment directory}"
mkdir "$R"
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1 PYTORCH_ENABLE_MPS_FALLBACK=0
TP=/opt/mldata_ssd/runtimes/cogni-ml/hy-nomas-oracle-torch2.8.0/bin/python
EP=/opt/homebrew/Caskroom/miniconda/base/bin/python3
"$EP" -m pytest -q -p no:cacheprovider spec/hy_box_i2v*_spec.py
/Applications/Blender.app/Contents/MacOS/Blender -b -t 6 \
  -P scripts/hy_box_i2v_fixture.py -- "$R/cube.png"
cp spec/fixtures/hy_box_i2v/prompts.json "$R/"
"$TP" scripts/hy_box_prompt_encode.py "$R"
"$TP" scripts/hy_box_i2v_reference.py "$R"
"$TP" scripts/hy_box_i2v.py "$R"
objects="build/bridge.o build/metal_mps_command_chain.o build/wan_t5_mps_bridge.o build/pixelumm_decoder_head_mps_bridge.o"
make $objects
crystal build examples/hy_box_i2v_decode.cr -o build/hy_box_i2v_decode --no-debug \
  --link-flags="$objects -framework MetalPerformanceShaders -framework MetalPerformanceShadersGraph -fuse-ld=/usr/bin/ld -lc++"
"$EP" scripts/hy_box_i2v_decode.py "$R" --decoder build/hy_box_i2v_decode --control
"$EP" scripts/hy_box_i2v_motion.py --reference "$R/cube.png" --table-roi 0 0 1 1 \
  --output "$R/edges.json" "$R"/seed{9017,35161,52489}/{left,right}/preview.mp4 \
  --directions left right left right left right
```

Inspect `seed*/run.json` for history, noise and per-step digests,
`seed*/{left,right}/motion.json` for per-frame tracking and decoder
digests, and the adjacent `preview.mp4` and `contact.png` for visual checks.
The edge fields were added after the main RGB run. Current decodes
include them directly, and the separate preview replay above reproduces
the compressed-video audit.

To reproduce the separate wording control, copy `cube.png`, `reference.json`
and `reference.npy` to a new directory. Copy `motion-first.json` there as
`prompts.json`, repeat the prompt export and compare `reference.text.npy`
byte for byte with the original. Run the sampler and decoder with
`--seeds 9017`, then repeat both with `--seeds 35161 52489`, omitting
`--control` both times. Repeat the preview audit in the new directory.
