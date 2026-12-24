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
