# Contextual inversion at HyNomas visual block 39

## Test

The [eight-axis rejection experiment](hy_box_i2v_rejection.md) rescued
a damaged plus while reducing the update norm. This test changes the
direction of the third update at matched strength. The hypothesis is
that local token context separates paint and print from the part of
the change that carries the donor's motion. A smaller feature error
alone cannot establish that.

Use the same seeds, locked camera, oak table, Blender lighting, marked
prompt embeddings, paired T1 noise, schedule and PixelUMM decoder.
Shift the **physical** blue-ring and red-plus cubes by +0.60 world
units along X. This also moves their shadows and changes the exposed
faces. Both saturated silhouettes now start at x ≈ 306 out of 512.
The original captions still refer to the center. They are held fixed
across arms and positions. Check the initial decoded coordinates as
well as displacements. A single new position in this scene tests
spatial transfer only within this fixture.

### What is learned

Each of three folds uses the two other centered seeds for fitting
and the same rank-128 basis U as the earlier motion transfer. U was
fitted on unmarked direction contrasts excluding the test seed. Use
the eight crossed captures per seed from the previous design, with
both caption orientations. Define the following states at the input
latent x3 of the blue trajectory, after visual block 39 at sigma
0.9375. All have 4,320 tokens and 2,048 channels.

* D is the blue ring with the donor caption.
* A is the red plus with the recipient caption.
* T is the red plus with the donor caption.

The network sees the concatenation of D U and A U. Its target is
D U − T U. Fit with both caption assignments, swapping the captions
on all three states together. Each training fold has four paired
volumes, or 17,280 correlated token examples. No shifted example,
token index or test target enters fitting. The original static
captions refer to just one box and mark pair. This is supervised
conditional inversion for that pair.

Normalize each input channel on the training examples. Scale the
target by its global RMS. Use a shared 256 → 32 SiLU encoder, collect
the 3 × 3 × 3 neighborhood on the 30 × 9 × 16 time, row and column grid
with clamped edges, then 864 → 64 SiLU → 128 with a linear skip from
the center. A pointwise ablation zeros every neighbor embedding.
Train both for 60 epochs with AdamW, learning rate 0.001, batch 256,
fixed initialization and shuffle seed 3903. Use the contextual
network for rollout throughout. The pointwise ablation is a state
diagnostic only.

### Intervention and controls

Generate the shifted blue donor and two shifted red continuations.
The blue command is right on 9017 and left on 35161 and 52489.
Red keeps the opposite command for all eight Euler steps. Reuse
one red T0 cache per seed. Read A with the donor's x3 under the red
command. This costs an additional forward and does not change the
red sampling latent. Read T only after both red continuations have
finished, for a blind diagnostic.

The two red arms use identical full replacements on steps 1 and 2.
Check hashes of both patches, both Euler outputs and the live
red state X at block 39 on step 3. X and A generally differ.
For step 3 compute

```
R = (D − X) U
plain   = BF16(X + 0.875 R Uᵀ)
context = BF16(X + g (R − predicted_appearance) Uᵀ)
```

Initialize g to match the full FP32 Frobenius norm. If needed,
rescale to match the **realized** norm after BF16 rounding within
0.01% of the plain update. Abort on failure. This matches the global
norm, without requiring equal corrections at each space-time location.
Reconstruct the unfiltered patch from the context arm and check its
digest against the plain arm. Leave steps 4–8 alone.

Measure the fraction of squared appearance error removed relative
to predicting zero, both in U and over all 2,048 channels. For the
latter, lift the prediction through Uᵀ. Also project the predicted
command (D − A) U − predicted_appearance onto the true command
(T − A) U, dividing by the true command's squared norm. A gain of 1
means the component along that vector has the correct length. It
can coexist with a large perpendicular error. Copying A has zero
gain by construction and can score well on appearance.

### Reading the decoded clips

At 24 fps, register the table against the corresponding shifted
source. Track the largest saturated component, using the median of
the first eight common valid positions as each origin. Compare
horizontal displacement and signed velocity at a 12-frame lag,
requiring all 13 observations in the window on all three clips.
Censor clipping, ambiguous splits, invalid size and failed alignment.
Compare the median displacement over the final eight frames, the
first sustained entry into the final ±5 px band and the speed over
the last half second. Require at least eight consecutive frames in
the band and at most 5 px/s final speed to report a settled endpoint.
Edge contact with missing positions is a censored event. Preserve
the earlier 10 px path and endpoint checks, or eight frames for
a matching exit. Report velocity error separately.

Measure paint by the sign and magnitude of median red minus blue.
Normalize white print components and compare their shapes against
the two **shifted** references. Require IoU ≥ 0.55 and a margin ≥ 0.10.
Count single correct prints on valid frames and flag multiple marks
independently of the number of bodies. Review native-size crops as
well. A single connected region can contain a fused duplicate.
On the prior 52489 split control this detector flagged 52 frames
with a second large component and 77 with multiple prints. It
reproduced 63/120 intact pluses on the previous unfiltered clip
and 120/120 after rejection.

An additional **post-hoc** check follows a visual finding on 52489.
The fixture paints only the front face. The front-print detector
requires at least 24 px width, so it can miss a newly invented mark
on a foreshortened side. Record narrow, light islands 3–23 px wide
and 16–78 px high within the outer fifth of the saturated box,
surrounded by colored pixels. This check also reacts to highlights.
It flags frames for review without changing the motion, front-print
or duplicate-body scores. A flagged frame is not proof of a second
box or even a second plus.

## Results

The centered recapture matched the 24 prior state digests. Each
contextual model has 104,800 trainable parameters. For every shifted
seed the two red runs matched through both early injections and Euler
outputs, the step 3 input and the replayed unfiltered patch. The
following norms use the actual changes to the BF16 activation.

| Seed | Plain norm | Context norm | Relative gap | Cosine of updates |
| --- | ---: | ---: | ---: | ---: |
| 9017 | 104.31275 | 104.31265 | 0.000099% | 0.788 |
| 35161 | 108.76713 | 108.76727 | 0.000128% | 0.820 |
| 52489 | 92.01081 | 92.01147 | 0.000719% | 0.771 |

### What the inverse learned

These are diagnostics at the shifted donor x3, before rescaling and
rollout. Each pair lists context / pointwise. Error saved is the
relative reduction of squared error versus a zero prediction.

| Seed | Error saved in U | Error saved in full state | Command gain | Relative command error |
| --- | ---: | ---: | ---: | ---: |
| 9017 | 61.9% / 74.4% | 28.0% / 33.7% | 0.218 / 0.091 | 1.325 / 1.085 |
| 35161 | 63.3% / 71.4% | 29.5% / 33.2% | 0.355 / 0.134 | 1.238 / 1.092 |
| 52489 | 70.5% / 81.1% | 29.8% / 34.3% | 0.139 / 0.069 | 1.353 / 1.082 |

Context retains more of the true command along its direction and
introduces a larger perpendicular error. The total command error
exceeds the norm of the true command in all three folds. Even copying
A saves 76.1–83.9% in U while removing the entire desired command.
The pointwise advantage in appearance error was already present at
the centered start on held-out seeds. A low state error cannot select
the best motion edit.

### Decoded motion

Use the *observed* donor as the target. The donor can disobey its
caption. RMSE compares position relative to each clip's own start
and signed velocity across common observations. End travel is signed
and negative to the left. The final three columns show pixels, pixels
per second and pixels per second respectively.

| Seed | Arm | End travel (px) | Path RMSE | Velocity RMSE | Final velocity |
| --- | --- | ---: | ---: | ---: | ---: |
| 9017 | Donor | −183.88 | — | — | +0.08 |
| 9017 | Unpatched red (post-hoc) | −124.84 | 39.27 | 15.49 | +0.08 |
| 9017 | Plain | −133.39 | 29.85 | 20.04 | +0.08 |
| 9017 | Context | −134.42 | 29.51 | 19.32 | +0.08 |
| 35161 | Donor | Exit | — | — | — |
| 35161 | Plain | Exit | 35.74 | 35.32 | — |
| 35161 | Context | Exit | 35.54 | 35.14 | — |
| 52489 | Donor | −192.11 | — | — | −34.09 |
| 52489 | Plain | −181.17 | 7.55 | 8.30 | −18.01 |
| 52489 | Context | −181.91 | 7.09 | 7.77 | −16.95 |

On **9017** the right-caption donor actually moved left after the
shift, in the direction of the recipient caption. The donor, plain
and context arms entered their own final bands at frames 94, 73 and
74 respectively, indexed from zero. They settled at table x = 122.10,
170.59 and 169.57. The context arm therefore stopped 47.47 px to
the right of the target and traveled 49.46 px less after correcting
for the 1.99 px initial difference. The time error was 20 frames
(0.83 s). Tracking the center of the front print independently of
silhouette width gives a 53.55 px travel deficit and a 21-frame gap.
Matching the motion direction here cannot demonstrate command transfer.

The unexpected donor reversal prompted one extra control on 9017.
With the same shifted T0, left caption and paired noise, the red box
already went left without any intervention. It entered its final band
at frame 91, just three frames before the donor. Context added 9.58 px
of travel over this control and reduced path RMSE by 9.76 px. It also
advanced the arrival by 17 frames and raised velocity RMSE by 3.83 px/s.
This is a separate comparison from the matched-norm test.

On **35161** the first left-edge contacts came at frames 88, 89 and
90. The last edge pixels appeared at 114, 116 and 116, respectively.
No endpoint or final speed is observable. The similar exits hide an
incorrect speed profile. The donor first crossed −10 px at frame 10,
both red boxes at 34. Peak leftward speeds on the common windows were
81.8, 116.0 and 115.0 px/s. At frame 40 the donor had traveled 85 px
and each red box only 28. The donor invented a side ring. Both red
clips also show a spurious, segmented side symbol, clear at frame 87.
On fully tracked frames the narrow-mark check flagged 61/88 donor,
33/89 plain and 41/90 context frames.

On **52489** all three boxes were moving at the end. The context
arm moved at half the donor's speed over the final half second.
The apparent 0.74 px improvement in final travel is sensitive to
the position estimator. Relative to the front print, plain fell
14.26 px short and context fell 14.49 px short. Both red arms kept a
recognizable front plus on 120/120 frames. Only context invented a
second light mark on the right face, visible in particular at frames
78, 94 and 119. The narrow-mark check flagged 73 frames (46–48 and
50–119). The failure on this shifted example differs from the broken
front plus in the earlier centered experiment.

### Decision

The tracker found no split into two sizable bodies or two front-sized
prints in the nine clips. Native-scale review still revealed duplicated
details. Across all fully tracked observations, context retained the
red color class and a recognizable front plus on 330/330 frames.
Plain retained both on 329/329. Minimum per-frame median red minus
blue was 149 and 144 respectively on the 8-bit RGB scale. This checks
color identity only. It does not establish pixel-level color fidelity.
The common trajectory sample sizes were 120, 88 and 120 frames with
108, 76 and 108 velocity windows, respectively.

Velocity RMSE fell by 0.72, 0.18 and 0.53 px/s. None of the three
arms with contextual inversion satisfied all of the geometry, timing
and appearance goals. The three seeds share a single fixture and
all shifted donors went left. There is no evidence here for reliable
bidirectional control. Keep this intervention experimental.

The next discriminating test is to vary the start and caption
independently. Record the actual unedited trajectories in both
directions for both colors. Include cases where the recipient moves
opposite to the donor without intervention. Compare the predicted
direction with the corresponding measured red target at the same
x3, at matched norm. A failure even with that target would implicate
the intervention or its timing before further increasing network size.

## Reproduction

Use the environments, centered marked run D, upper sweep H and
crossed fixtures K from the [preceding run](hy_box_i2v_rejection.md#reproduction).
Set L to a new output directory. Use absolute paths. The CPU
predictors and probe run separately from default inference.

```bash
set -eu
mkdir "$L"
ln -s "$K/fixtures" "$L/fixtures"
"$TP" scripts/hy_box_marked_reject.py "$D" "$H" "$L" --phase capture --save-tokens
"$EP" scripts/hy_box_context_net.py "$D" "$L/capture" "$L/nets"
for c in blue red; do
    p="$L/$c"
    mkdir "$p"
    "$BLENDER" -b -t 6 --python-exit-code 1 -P scripts/hy_box_i2v_fixture.py \
        -- "$p/cube.png" --marked "$c" --offset-x 0.60
    for f in "$D/$c/prompts.json" "$D/$c/"*.text.json "$D/$c/"*.text.npy; do
        ln -s "$f" "$p/"
    done
    "$TP" scripts/hy_box_i2v_reference.py "$p"
done
for c in blue red; do
    "$TP" scripts/hy_box_context.py "$D" "$L" --color "$c" --seeds 52489 9017 35161
done
"$EP" scripts/hy_box_marked_decode.py "$L" "$L"/seed{52489,9017,35161}/{donor,plain,context} \
    --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_context_score.py "$L"
PYTHONPATH=scripts "$EP" -m pytest -q -p no:cacheprovider spec/hy_box_*_spec.py
```

The captured BF16 token volumes are temporary training inputs.
Donor block states and x3 can be discarded after the red runs.
Retain the small predictor checkpoints, receipts and scored clips.
Recheck on any change to the scene, captions, weights, basis,
sampling trajectory, predictor, decoder or measurement code.

To repeat the optional 9017 check, run `hy_box_i2v.run` on the shifted
red folder with a separate output directory and seed 9017. Use the
ordinary left arm, skipping the right arm if desired. For the recorded
run a pass-through probe returned `{"unpatched": ("left",) * 8}` from
`start` and returned the visual state unchanged from `after`. Publish
via `hy_box_marked_transfer.publish_run` with the red reference and an
empty injection list. Decode as above. Check the history, T1 noise,
commands and decoder noise and rotary hashes against plain. Score using
`measure`, `stop_exit` and `matched_motion` with the unpatched rows in
the plain slot. All 120 frames remained common in this comparison.

The 234 box tests passed. Rescoring the nine main clips from the saved
RGB arrays and checked latent receipts reproduced all three measurement
files byte for byte.
