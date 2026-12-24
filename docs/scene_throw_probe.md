# Scene Lab · What changes when the caption advances a throw?

The [previous drag probe](scene_slots_probe.md) supplied the release event and
let an external operator move the load. Here the only intervention inputs
are a phase caption or other activations computed from the same photograph.
The video comparison tests a different question, whether the motion emerges
over time when a model can generate a whole clip.

## Single-image intervention

The source is the 512 × 512 crop of frame 25 from
[TonyRaccoon's Rock skipping in slow motion2](https://commons.wikimedia.org/wiki/File:Rock_skipping_in_slow_motion2.webm)
([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), with the frozen
encodings from the [real-photo experiment](scene_vector_probe.md).
The [runner](../scripts/scene_throw_probe.py) checks all three hashes.
It never consumes later frames, a hand location, a stone mask or an intended
destination. The [six captions](../scripts/scene_throw_prompts.py) differ in
one clause describing hold, release, ascent, apex, descent or impact.

At seed 9017 and noise fraction 0.35, reuse one
`x = (1 - sigma) z + sigma noise` per model across every caption and swap.
Each recorded prediction is a single evaluation at this noise level. Qwen
uses `x - sigma v`, Ideogram uses `x + sigma v` at time `1 - sigma`.
These are independent clean estimates, not six frames of a sampled video.
The [opt-in Metal hook](../scripts/scene_pivot_tap.cr) captures attention
and FFN branch outputs before their residual additions. All 1,024 image
tokens are included in every intervention. No text rows are patched.

| Model | Layers × branches × phases | Branch width | Packed channels |
| --- | ---: | ---: | ---: |
| Qwen Image 2.1 Q4 | 32 × 2 × 6 = 384 | 4,096 | 64 |
| Ideogram 4.6 Dev NF4 | 34 × 2 × 6 = 408 | 4,608 | 128 |

For each branch choose the zero-based layer maximizing
`norm(apex - held) / (norm(apex) + norm(held))` across the whole field.
Replace its output in the held run with each donor in turn. Also replace
the entire stream of 64 or 68 branch outputs. A signed control independently
flips signs of the apex-minus-held coordinates, retaining the row norms
within float32 rounding. This is one deterministic control draw per site,
not a distribution. Selection and evaluation use the same scene.

### Observations

Each entry below is the projection of the intervention change onto the
held-to-apex **clean latent** change divided by its squared length.
It is a coefficient in representation space, not a fraction of distance
travelled. The signed control is in parentheses.

| Model | Attention | FFN | Apex vs held RGB MAE / max, scale 0–255 |
| --- | ---: | ---: | ---: |
| Qwen | 15 · 0.128 (−0.023) | 10 · 0.323 (−0.011) | 0.0905 / 12 |
| Ideogram | 9 · 0.172 (0.135) | 21 · 0.326 (0.143) | 0.1129 / 2 |

- Each model reproduced the held latent and PNG byte for byte in four
  warm controls (replay, attention self, FFN self, whole-stream self).
  Cold vs cached Qwen differs by 0.0000581 latent RMS. Cold-to-cold
  matched exactly. All actual interventions use the cached path.
- Whole-stream replacement reproduced all five donor latents and all five
  donor PNGs exactly for each model. This verifies the transport mechanism.
  Even the donors did not show a visibly detached stone at the new phase.
  Copying their complete image branch history cannot recover a trajectory
  absent from those outputs. Across all phase and patch images, the largest
  channel differences from held were 14 for Qwen and 4 for Ideogram.
- The strongest 16 × 16 RGB difference tile in Qwen stayed at column 6,
  row 21 for all five donors, near the throwing hand. It did not follow an
  arc. Peaks on the activation maps can also land on unrelated background.

### Does the expected order emerge?

[Analysis](../scripts/scene_throw_analysis.py) uses pairwise RMS distances.
For each field sum adjacent distances along all 720 permutations. Count the
paths no longer than the scripted order. A count of two means only that
order and its reverse minimize the length. A symmetric distance cannot
distinguish the arrow of time.

| Fields with count two | Qwen attention | Qwen FFN | Ideogram attention | Ideogram FFN |
| --- | ---: | ---: | ---: | ---: |
| Whole | 2/32 | 0/32 | 9/34 | 10/34 |
| After subtracting each phase's spatial mean | 0/32 | 0/32 | 10/34 | 10/34 |

Both chosen attention layers had count two on the whole field. After
centering, Qwen 15 had four and Ideogram 9 had two. Mean **text** embeddings
alone had counts 4 and 14 respectively, caption lengths alone 432 each,
and clean estimates 4 and 26. These are exploratory ranks, not p-values.
Semantic progression or a spatially varying response to wording could
explain them. Neither a position code nor a law of motion is established.

## HyNomas video comparison

The [image-conditioned run](../scripts/scene_throw_hy.py) conditions on the
same crop and one action prompt. It uses an encoded repeated still for the
reference history, not observed motion. The [text-only run](../scripts/scene_throw_film.py)
starts with noise and reuses the earlier wide, side-on jetty scene with a
bright orange stone and 12 m field of view. Both samplers use seed 9017. The prompts specify
horizontal speed 6 m/s to the right, upward speed 7.5 m/s
and a release height of 1.5 m above water. Neither supplies flight times,
target pixels, poses or a path. Both clips have 120 frames at 24 fps.
The still-conditioned clip uses eight steps, 416 × 416 and PixelUMM.
The text-only clip uses four steps, 512 × 288 and DCAE-V. The prompt,
framing, input, step count and decoder differ, so these are complementary
probes rather than a controlled model ranking.

With gravitational acceleration 9.81 m/s² and no drag, relative to release,
`x(t) = 6t` and `h(t) = 1.5 + 7.5t - 4.905t²` in metres. Apex is at
0.765 s (+18 frames), height 4.37 m. At 1 s the expected height is 4.095 m.
Impact is at 1.708 s (+41 frames), 10.25 m horizontally from release.
The real recording is a slow-motion low skip without a metric calibration.
It is a visual reference only. An identifiable continuous stone track and
a release event are prerequisites for a quantitative trajectory claim.

In the source excerpt the stone is visibly separated from the fingers by
frame 6 and makes its first visible splash at frame 74 (zero-based).
The generated square clip instead raises the hand on the left side of
the image. The object remains by the fingertips at frames 96–108. Water
splashes close to the torso as the arm comes down. No rightward free-flight
track could be followed. The late gesture also leaves less than the expected
41-frame flight interval. A narrow crop and small, low-contrast stone
make this a weak test of metric physics.

In the text-only movie the arm is cropped on the left. A translucent
object is already well to the right of the fist at frame 0. It becomes
orange, descends and splashes. The large orange component moves from
(372.57, 154.61) at frame 70 to (383.63, 221.17) at frame 100 in
512 × 288 image coordinates. Its downward increments over three ten-frame
intervals are 15.49, 22.67 and 28.40 pixels. This is consistent with
accelerating descent in the image. The clip never shows release from
the hand. It cannot establish an initial velocity, a causal link between
the arm and the stone, or a gravitational acceleration in metric units.

The launch vector specifies a 51.3° angle above the horizontal. Both
prompts ask for a splash and neither requests a skip. The actual recording
shows a shallow throw followed by a skip. Scoring either generation on
lack of a bounce would conflate different tasks. We decoded each MP4
sequentially and checked the gallery PNGs against its frames. All twelve
matched pixel for pixel. The reviewed indices are 0/96/108/119 for
image-to-video, 0/70/100/115 for text-to-video and 6/48/74/88 for the
real excerpt. All are zero-based within their respective clips.

The [video check](../scripts/scene_throw_video_check.py) decodes both movies
and counts orange regions in the wide clip using the earlier still-image
screen. In RGB units require R ≥ 140, R − G ≥ 35, G ≥ 40, G − B > 18 and
at least six eight-connected pixels. Inspect the frames before interpreting
such regions. Skin and reflections can pass, and small or blurred rocks
can fail. Optional `review.json` bookmarks in the gallery are tied to
the exact MP4 hashes and are never input to a model.

## Low sidearm throw with repeated skips

A separate three-seed I2V trial uses the same frame 25 square, the same
cached image latents and the same reference caption as the high-arc trial.
Only the action caption changes for seed 9017. It asks for one dark stone,
an immediate low sidearm throw to the right, repeated skips with visible
flight between splashes and a fixed camera in slow motion. Neither caption
has numeric launch parameters. This changes the intended action and pacing
as well as removing speed values, so it cannot isolate the effect of digits.
The other two seeds resample both the history noise and the future noise.
PixelUMM noise is fixed across decodes. Each clip has 120 generated frames
at 24 fps and 416 × 416, after discarding 20 decoder overlap frames. The
eight-step schedule and cache sigma are unchanged. Future footage, masks,
tracks and frame-specific prompts are excluded from conditioning.

**Test.** Follow one identifiable stone from the fingers through at least
two water contacts, with renewed airborne motion after each. Count an exit
from the frame separately from losing a candidate inside the frame. A splash
alone, or two disconnected dark spots, cannot establish a skip. Inspect every
frame of the final MP4 in order. The four bookmarks per run illustrate the
review and use zero-based indices. They are not a tracker.

**Framing control.** In the real
[recording by TonyRaccoon](https://commons.wikimedia.org/wiki/File:Rock_skipping_in_slow_motion2.webm)
([CC BY 3.0](https://creativecommons.org/licenses/by/3.0/)), the source
image is frame 25 cropped to `x=[687,987), y=[289,589)` and upscaled to
512 × 512. Measured relative to frame 25, the stone is visibly separate by
+6, passes the fixed right crop edge around +62–64 and contacts water
around +74 and +135 (2.47 s and 4.50 s at 30000/1001 fps). Both contacts
are outside the square. The camera pans and brings spray back into view
while the stone is farther right. These positions belong only to the
held-out recording. The model can produce a different path and has no
required time alignment with the real footage.

**Observed.** We checked all 360 frames of the generated MP4s. The
following are visual observations, not ground-truth object identities.

| Seed | Review frames | What can be followed |
| --- | --- | --- |
| 9017 | 104, 107, 115, 119 | Separation around frame 106, then a steep rise. The small object blurs at 111–112. Spray forms near the palm with a candidate still high above it. No descent to the lake. |
| 35161 | 2, 68, 99, 119 | A separate spinning disc is already visible on the right at frame 2. It travels left towards the hand, which still holds a dark shape. The disc approaches disturbed water at the end. No visible launch from the fingers or subsequent rise. |
| 52489 | 2, 63, 94, 119 | A dark disc flickers above the hand on frames 2–6, then vanishes. Around frame 62 a disc appears at the water, rises past the hand and falls back along nearly the same line. Its incoming path is missing. |

None of the three clips establishes a continuous track from the fingers
through two skips. Only 9017 shows a clear release. The crop limits how
much of the real flight fits in view, but fails to explain the launch
errors inside the square. All twelve gallery stills matched their indexed
MP4 frames pixel for pixel after sequential decoding.

For 35161 the approximate disc centres in 416 × 416 pixels are (360, 204),
(140, 300) and (75, 334) at 68, 99 and 119. These are local measurements on
the reviewed object, using the light face at 68 and the dark face later.
They establish the direction of that candidate only.

For 9017 the history and input noise hashes match the high-arc control.
The first denoising update already differs. Across successive temporal
thirds of the saved latent grids (10 of 30 time planes per third), the RMS
differences between prompts are 0.0457, 0.6152 and 0.8368. The
mean absolute differences in the decoded MP4s (40 frames per third,
all 8-bit channels) are 1.218, 8.862 and 15.685. The early similarity
is present before decoding. Neither metric identifies the stone or
isolates the cause of the delay.

## Does an explicit grip in the reference delay release?

A is the skipping-stones trial above. B deletes exactly the sentence
“The stone is still held firmly in his throwing hand before the throw.”
from the reference and keeps the action caption byte-identical. The
reference conditions the initial cache write at all 54 blocks. The
eight subsequent denoising evaluations read this cache with the same
action embeddings. The reference changes from 62 to 48 attended rows
after the template crop. This is a test of deleting the sentence, with
both its meaning and cache length changing together.

The paired check compares the photo, clean image latent, seed, history
and initial noise digests, schedule, encoder settings, action embeddings,
decoder binary and decoder noise/rotary tables. Each saved sample is
checked against its last step and the decoder input reconstructed from
the five overlap planes and thirty generated planes. The gallery checks
MP4 digests, frame counts and timestamps. All observations below use
zero-based frames at 24 fps. They refer to the generated videos only.

Count release at the first visible gap after contact with a continuous
candidate over subsequent frames. A stone entering through the right
edge or appearing in the water gives no release time. Separate the
initial direction from later drift. A steep upward toss can end to the
right of the hand without producing a low rightward throw.

| Seed | With grip (A) | Without grip (B) |
| --- | --- | --- |
| 9017 | Gap near 106 (4.42 s), steep rise. | Gap near 61 (2.54 s), roughly 45 frames earlier. The disc rises nearly vertically, drifts right, grows and blurs on descent. |
| 35161 | A separate disc travels right to left. | A disc enters from the right near 70, crosses in front of the man and reaches the water near 104–106. The fingers still contain a dark shape. No observable release. |
| 52489 | Disconnected appearances above the hand and near the water. | A spot is airborne at frame 1, then disappears. A disc appears below the hand at 67, crosses the fingers at 69–71 and continues upwards. Starting the review at 70 would suggest a false release. |

We reviewed all 360 new frames. Only 9017 has an identifiable release
in both arms, so its time difference is the only paired timing result.
No arm establishes a continuous low rightward launch followed by two
skips. All three pairs match the controlled inputs and diverge after the
first update and at every subsequent step. That divergence confirms an
effect on the generation, without localizing it to a particular head
or separating semantics from length. All twelve B gallery stills matched
the indexed frames decoded sequentially from the final videos.

For 9017 in B the approximate centres in 416 × 416 pixels are (54, 255)
at 61, (58, 194) at 75 and (82, 143) at 100. For 35161 in B they are
(332, 273) at 80 and (110, 309) at 100. These are rounded centroids of
the dark regions identified during review, with the vertical axis
increasing downwards. For reproducibility, take the largest 8-connected
component in each half-open crop of the sequentially decoded OpenCV
grayscale frame. The respective (x0, y0, x1, y1, gray < threshold)
tuples are (33,234,86,275,41), (35,163,95,235,45), (35,120,119,201,49),
(298,238,362,300,34) and (76,289,150,329,39). These local measurements
check the sign of motion. They supply no information to the generator.

A future length-matched control could replace the sentence with
“The man wears dark sunglasses and the lake is surrounded by green trees.”
The pinned HyNomas prompt helper produced the same 62 attended rows and
identical attention mask as A, with changes limited to token IDs at
positions 135–146. Only the tokenizer was tested for this control.

## Reproduction

Use this worktree on Apple Silicon with the existing native objects,
prepared text runners, local weights, and frozen inputs from graph-v74.
Set `P` to that graph, `A` to a fresh output directory, `BIN` to the
conditioning binary directory, `py` to the local NumPy/Pillow/OpenCV environment,
and `TP` to the HyNomas Torch 2.8 environment. The native DCAE-V wrapper
uses the existing archived probe, weights and guard pinned in the script
and the Torch 2.6 environment (`py`) for CPU packaging. The local paths and
hashes are host-specific. Allow about 17 GiB of temporary disk for traces.

```sh
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export PYTORCH_ENABLE_MPS_FALLBACK=0 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=4
export RUN_SAFE_PASSTHROUGH_STDIO=1
R=/opt/mldata_ssd/models
export QWEN_IMAGE21_MODEL_DIR="$R/qwen-image-2.1/components"
export QWEN_IMAGE21_GGUF="$R/qwen-image-2.1/weights/Qwen-Image-2.1-Q4.gguf"
export IDEO="$R/ideogram-4.6-dev/3293483f" NF4="$R/ideogram-4.6-dev-nf4/9de727a4"
export IDEOGRAM46_MODEL_DIR="$NF4"
mkdir -p "$A"
flags="-fuse-ld=/usr/bin/ld $PWD/build/bridge.o -framework Metal -framework Foundation -lc++"
crystal build --release -Dscene_pivot_trace scripts/qwen_image21_scene_response.cr --link-flags="$flags" -o "$A/qwen-probe"
crystal build --release -Dscene_pivot_trace scripts/ideogram46_scene_response.cr --link-flags="$flags" -o "$A/ideo-probe"
crystal build --release scripts/scene_fabric_decode.cr --link-flags="$flags" -o "$A/decode"
scripts/run_safe.sh "$py" 1200 26000 scripts/scene_throw_prompts.py "$A" "$BIN" "$QWEN_IMAGE21_MODEL_DIR" "$IDEO"
scripts/run_safe.sh "$py" 1800 32000 scripts/scene_throw_probe.py "$A" "$P" qwen
export COGNI_IMAGE_VAE_CONV_CONTIGUOUS=1 COGNI_IMAGE_VAE_IMPLICIT_MMA=1
export COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE=1 COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32=1
scripts/run_safe.sh "$py" 1800 32000 scripts/scene_throw_probe.py "$A" "$P" ideo
"$TP" scripts/scene_throw_hy.py prepare "$A/hy" --source "$P/frames/skip25.png" --phases "$A/prompts.json"
"$TP" scripts/scene_throw_hy.py build-decoder "$A/hy"
for stage in encode sample decode; do
  scripts/run_safe.sh "$TP" 7200 56000 scripts/scene_throw_hy.py "$stage" "$A/hy" --allow-gpu || exit 1
done
"$TP" scripts/scene_throw_film.py prepare "$A"
for stage in encode sample; do
  scripts/run_safe.sh "$TP" 7200 56000 scripts/scene_throw_film.py "$stage" "$A" || exit 1
done
"$py" scripts/scene_throw_film.py decode "$A"
ffmpeg -v error -i "$P/raw/skip.webm" -vf 'trim=start_frame=25:end_frame=175,setpts=PTS-STARTPTS' -an -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart "$A/reference.mp4"
"$py" scripts/scene_throw_video_check.py "$A"
"$py" scripts/scene_throw_gallery.py "$A"
"$py" -m unittest discover -s spec -p 'scene_throw*_spec.py'
crystal spec spec/scene_throw_tap_spec.cr -Dscene_pivot_trace -Dscene_throw_tap_spec
```

The report stage can be rerun after deleting the large raw branch streams,
single-site patch tensors and scratch binaries. It checks the retained
conditioning, source, clean predictions and decoded controls. Regenerating
the fields or replaying interventions requires fresh raw traces.

### Replaying the skipping-stones trial

Use the same environment as above. Keep `A` pointed at the previous run and
set `V` to an empty output directory on the same filesystem for all seeds.
Reuse only the old clean image tensor and its receipt. Regenerate both
caption embeddings, share them across seeds, and build the decoder once.
The sampler checks each text embedding against its prompt and the image
tensor against the source hash. If the old image cache is unavailable,
run the full `encode` stage for 9017 instead of the image copy and
`hy_box_prompt_encode.py` invocation.

```sh
for seed in 9017 35161 52489; do
  "$py" scripts/scene_throw_hy.py prepare "$V/$seed" --skip-seed "$seed" \
    --source "$P/frames/skip25.png" --phases "$A/prompts.json" || exit 1
done
cp "$A/hy/reference.npy" "$A/hy/reference.json" "$V/9017/"
scripts/run_safe.sh "$TP" 600 54000 scripts/hy_box_prompt_encode.py "$V/9017" || exit 1
"$TP" scripts/scene_throw_hy.py build-decoder "$V/9017" || exit 1
for seed in 35161 52489; do
  cp "$V/9017/reference.npy" "$V/9017/reference.json" "$V/9017/"*.text.* "$V/$seed/"
  mkdir "$V/$seed/native"
  ln "$V/9017/native/decode" "$V/$seed/native/decode"
  cp "$V/9017/native/build.json" "$V/$seed/native/"
done
for seed in 9017 35161 52489; do
  for stage in sample decode; do
    scripts/run_safe.sh "$TP" 1800 56000 scripts/scene_throw_hy.py "$stage" "$V/$seed" --allow-gpu || exit 1
  done
done
"$py" scripts/scene_skip_gallery.py "$V"
```

Open `$V/gallery/index.html` locally. For reviewed stills add an optional
`$V/review.json` and rebuild the gallery. It maps each reviewed seed string
to an object with `sha256` (the MP4 digest), `frames` (four strictly increasing
`[zero_based_index, label]` pairs), and `note` (manual observations). The
gallery checks timestamps and video hashes, then extracts the PNGs by
sequential decoding. Review data never enters the sampler.

### Replaying the paired grip-caption ablation

Use the completed control `V` above and a new directory name `W`. Retain
the same decoder executable for both arms. If it was removed, reproduce
its original build at the original path and verify the binary digest
against A before decoding. The compiled binary can depend on the build
path. The prepare command reads the control photo from the seed folders.

```sh
"$py" scripts/scene_skip_pair.py prepare "$V" "$W" || exit 1
cp "$V/9017/reference.npy" "$V/9017/reference.json" "$W/9017/" || exit 1
scripts/run_safe.sh "$TP" 600 54000 scripts/hy_box_prompt_encode.py "$W/9017" || exit 1
cmp "$V/9017/action.text.npy" "$W/9017/action.text.npy" || exit 1
for seed in 9017 35161 52489; do
  if [ "$seed" != 9017 ]; then
    cp "$W/9017/reference.npy" "$W/9017/reference.json" "$W/9017/"*.text.* "$W/$seed/" || exit 1
  fi
  mkdir "$W/$seed/native" || exit 1
  cp "$V/9017/native/decode" "$V/9017/native/build.json" "$W/$seed/native/" || exit 1
  for stage in sample decode; do
    scripts/run_safe.sh "$TP" 1800 56000 scripts/scene_throw_hy.py "$stage" "$W/$seed" --allow-gpu || exit 1
  done
done
"$py" scripts/scene_skip_pair.py check "$V" "$W" || exit 1
"$py" scripts/scene_skip_gallery.py "$W" --baseline "$V"
```

Open `$W/gallery/index.html` with both experiment directories in place.
Both players seek to the same frame when paused. During playback the
page periodically corrects drift. Use the step buttons for timing. Each
arm accepts its own optional, video-hash-bound `review.json` as above.
