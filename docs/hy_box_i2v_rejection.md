# Separating paint, print and direction in HyNomas block 39

## Matched intervention

The [upper-fraction sweep](hy_box_i2v_fraction.md#upper-range-results)
found good travel and a broken white plus on 52489. Test whether a
fixed eight-dimensional filter can protect the print at the same
third-step strength. Keep the full first two replacements and leave
steps 4–8 alone. A successful transfer needs an intact single box and
mark throughout the visible clip, path RMSE and endpoint error at
most 10 px or a matching exit within eight frames, and comparable
speed. Only 9017 is a stop test. On 52489 a return of the plus by
frame 119 cannot rescue a failure in the middle.

Render the same Blender scene with two paints (red, blue) and two
white symbols (plus, ring). Use the same text tensors and noise.
For each seed replay the blue-ring donor up to step 3 and freeze
the **input** x3 at sigma 0.9375. Replace the T0 photo history and
evaluate both directions with exactly that x3. Read the 4,320 × 2,048
image state after zero-based block 39. T0 is recomputed from an
empty cache for each photo. T1 only reads the cache. This measures
sensitivity to conditioning around a *blue donor trajectory*. It
does not measure how eight independent trajectories would evolve.

Keep the rank-128 motion basis U from the earlier unmarked run. For
each test seed, project training contrasts onto that seed's U.
Both U and the filter exclude that seed from fitting. In the donor
direction, sum the two same-symbol paint Gram matrices and the two
same-paint symbol Gram matrices separately. Contrast the two captions
on blue-ring for the direction control. Normalize each of these
three matrices to unit trace **per training seed**. The filter Q
contains the top eight positive eigenvectors of the sum over the
two training seeds of

```
0.5 * (paint + print) - command
```

Only the donor update changes. X is the live red state and D the
stored blue state. All operations below precede a single BF16 round.

```
A = (D - X) @ U
X' = X + (7/8) * (A - (A @ Q) @ Q.T) @ U.T
```

There is no gain compensation. This can change the effective dose.
The opposite-caption cross fixtures are reserved for diagnostics.
Validate the Euler and block hashes of the donor prefix, the first
two red injections and Euler outputs, the third input, and the
reconstructed full and unfiltered 7/8 interventions. Retain the
[existing motion and appearance checks](hy_box_i2v_fraction.md#reading-the-clips).
For matched error estimates exclude ambiguous multi-print frames
and every 13-frame velocity window that would bridge one. Also
track the print center at saturation thresholds 35, 40 and 45.

## Spectral and inverse probes

The full 2 × 2 × 2 design permits a separate main effect for each
factor. At each token average the eight states multiplied by a
factor's ±1 sign or a product of signs for an interaction. Across
the four matched pairs, the mean squared response to flipping a
factor equals four times the summed squared norms of all terms
containing it. Report the fraction of that sum due to interactions.
This includes any quantization or rendering effects. Regressing
one factor against a single other input would confound these terms.

For each main effect Z compute the uncentered SVD through the
eigendecomposition of Z.T @ Z in FP64. Keep global shifts. Compare
the first eight right singular vectors by principal angles. Also
measure the fraction of each test response captured by axes fitted
on the other two seeds. One small angle alone cannot establish that
two subspaces coincide. The measured command contrast need not be
the motion actually executed by the decoded model.

For a second rank-128 basis, stack the three main effects from the
two training seeds, each scaled to unit Frobenius norm. Use the top
128 right singular vectors. For both bases give a predictor one
projected blue-ring token and ask for the changes to red-ring,
blue-plus and red-plus with the same caption and position. Pool
both commands during fitting. The predictor receives neither the
paired state nor a token index or caption label at inference.
Compare zero correction, an index-aware mean template across both
training seeds and commands, affine ridge and a 128 → 64 → 384
SiLU MLP trained with Adam for 80 epochs. The output has three
128-coordinate heads. Evaluate on the omitted seed. Report
1 − squared error / squared true change in **all 2,048 channels**.
Negative means worse than zero. Also measure the error in the
corrected caption difference relative to the actual target caption
difference. The measured targets are responses to known photos,
not a general inverse of an image embedding. These CPU probes are
separate from the decoded filter experiment.

## Reproduction

Use the pinned MPS environment and decoder from the
[marked baseline](hy_box_i2v_fraction.md). Here `D` contains the
original red and blue sources and the per-seed bases. `H` is the
upper-fraction run with its original control symlinks. `K` is a
fresh output directory. `TP` is the HyNomas Python and `EP` the
CPU analysis Python with torch, NumPy and OpenCV.

```bash
set -eu
for pair in red-ring blue-plus; do
    p="$K/fixtures/$pair"
    mkdir -p "$p"
    "$BLENDER" -b -t 6 --python-exit-code 1 -P scripts/hy_box_i2v_fixture.py \
        -- "$p/cube.png" --marked "${pair%-*}" --symbol "${pair#*-}"
    for f in "$D/red/prompts.json" "$D/red/"*.text.json "$D/red/"*.text.npy; do
        ln -s "$f" "$p/"
    done
    "$TP" scripts/hy_box_i2v_reference.py "$p"
done
"$TP" scripts/hy_box_marked_reject.py "$D" "$H" "$K" --phase capture --save-tokens --seeds 52489 35161 9017
"$TP" scripts/hy_box_marked_reject.py "$D" "$H" "$K" --phase edit --seeds 52489 35161 9017
"$EP" scripts/hy_box_marked_decode.py "$K" "$K"/seed{52489,9017,35161}/reject --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_marked_rejection_score.py "$K" --reference "$H" --seeds 52489 9017 35161
"$EP" scripts/hy_box_marked_svd.py "$D" "$K/capture" "$K/svd"
"$EP" scripts/hy_box_marked_inverse.py "$D" "$K/capture" "$K/inverse-motion.json"
"$EP" scripts/hy_box_marked_inverse.py "$D" "$K/capture" "$K/inverse-balanced.json" --balanced "$K/svd"
"$EP" -m pytest -q -p no:cacheprovider spec/hy_box_*_spec.py
```

Omit `--save-tokens` for the decoded experiment alone. It skips
three of the four reversed-caption queries per seed. The 24 raw
BF16 captures are temporary. The Gram matrices and per-seed inputs
are sufficient to repeat the edit after those captures are removed.
Recompute for changed fixtures, weights, conditioning, grid, basis,
schedule, decoder or scoring code. These probes do not affect
default inference.

## What the spectral probe measured

All 24 states were distinct within their corresponding eight-state
experiments. Recomputing the nine projected Gram arrays from the
saved BF16 tokens was bit-exact. A second spectral run reproduced
all three balanced bases byte for byte and all recorded spectra.
Summing the four direct pair energies per factor agreed with the
factorial decomposition. The default red-plus and blue-ring renders
matched the source RGB exactly. In both paints, changing the print
moved 1,380 pixels by more than 80 in at least one 8-bit channel,
all inside x 219–275 and y 135–187.

| Main effect | Rank for 50% energy | Rank for 90% | Top 8 share | Interactions in paired changes |
|---|---:|---:|---:|---:|
| Paint | 33–36 | 428–442 | 29.1–30.5% | 16.6–22.8% |
| Print | 37 | 389–417 | 25.4–26.3% | 51.9–56.9% |
| Direction command | 19–34 | 337–435 | 29.8–39.3% | 65.7–72.1% |

The eight strongest directions for print and command in 2,048
channels have mean smallest principal angle 14.1° and mean median
angle 76.8°. In the original motion basis those angles narrow to
9.0° and 45.3°. The following fractions use the test seed's full
main-effect energy as denominator. Each row uses the leading eight
singular directions learned from the other two seeds. Values are
means across three folds.

| Axes from | Paint captured | Print captured | Command captured |
|---|---:|---:|---:|
| Paint | 25.8% | 15.1% | 25.8% |
| Print | 16.2% | 21.9% | 21.9% |
| Command | 19.5% | 14.3% | 28.8% |

### Where the responses concentrate

Sum each main effect's squared response over channels and 30 latent
time slices on the 9 × 16 grid. Normalize every map separately.
Choose the 14 strongest sites of the mean training print map. On
the excluded seed, the same sites contain the following fractions
of the total energy of each effect.

| Test seed | Paint | Print | Command |
|---|---:|---:|---:|
| 9017 | 18.9% | 31.7% | 9.1% |
| 35161 | 19.1% | 37.4% | 9.8% |
| 52489 | 24.2% | 42.3% | 10.4% |
| Mean | 20.7% | 37.1% | 9.8% |
| Center prior | 26.5% | 35.8% | 8.0% |

The last row uses the 14 nearest sites to the grid center, splitting
the remaining weight equally among ties at the cutoff. The box
always starts at the center. This control explains most of the
apparent spatial selectivity. Move the starting position before
claiming object localization. The spatial and channel tests have
different budgets and neither measures a causal edit on its own.

### Reading a factor and rewriting it are different tests

Average the tokens of each state, then classify by the nearest
positive and negative training centroids. Label direction by absolute
right vs left, since the donor moves right only for 9017. Score the
same linear discriminant on a single state and on the ordering of a
pair differing in only that factor. There is no test-seed centering.

| Space | Single paint / print / direction, of 24 | Matched ordering, of 12 |
|---|---|---|
| Full | 24 / 14 / 12 | 12 / 12 / 11 |
| Motion 128 | 24 / 12 / 12 | 12 / 12 / 8 |
| Balanced 128 | 24 / 14 / 12 | 12 / 12 / 10 |

A separate check on the same tensors uses three observed corners to
predict the fourth. Let A be blue-ring and B red-plus. Subtract the
opposite caption from the donor caption within each photo at fixed
x3. The cosine of these two 4,320 × 2,048 changes was 0.015, 0.063,
0.021 in seed order 9017, 35161, 52489. Adding the entire change
from A to the opposite-caption B **increased** squared error vs
leaving B alone by 116.5%, 61.3%, 68.2%. This is an internal-state
comparison. It cannot determine the resulting trajectory.

### Inverse error reduction

| Rank-128 input | Prediction | Paint | Print | Both |
|---|---|---:|---:|---:|
| Motion | Position template | −17.78% | −15.21% | −17.04% |
| Motion | Ridge | 4.90% | 1.53% | 5.07% |
| Motion | MLP | 4.76% | 1.96% | 5.47% |
| Motion | True change projected into basis | 46.56% | 45.02% | 46.31% |
| Balanced | Position template | −21.09% | −19.43% | −20.13% |
| Balanced | Ridge | 9.25% | 3.07% | 9.44% |
| Balanced | MLP | 9.93% | 6.89% | 11.08% |
| Balanced | True change projected into basis | 60.29% | 59.27% | 60.51% |

Equal-weight average over captions and folds. For the joint change
the balanced MLP recovered 9.97%, 10.33% and 12.93%. However, the
squared error of its corrected caption difference was still 165.93%
of the true red-plus caption difference energy, down from 182.01%
without correction. A tokenwise predictor does not yet give reliable
independent control. The basis ceiling assumes access to the missing
answer. These are three known noise seeds of one geometry, with two
colors and two prints. Neither the seed split nor the number of
tokens tests generalization to unseen objects.

## Third-step intervention

The first three columns measure the fraction of each held-out
paired response removed within the original rank-128 basis.
The last two concern the **actual donor update**. The norm column
is 87.5% times the square root of the retained energy before BF16.

| Seed | Paint removed | Print removed | Command removed | Update energy kept | Norm vs full swap |
|---|---:|---:|---:|---:|---:|
| 9017 | 23.0% | 27.1% | 32.2% | 73.8% | 75.18% |
| 35161 | 20.2% | 18.2% | 11.4% | 82.2% | 79.34% |
| 52489 | 23.0% | 20.3% | 14.2% | 79.0% | 77.78% |

After rounding, the coordinate error was 0.25–0.27% by norm
and leakage back onto the eight removed axes was below 0.067%.
On 9017, the only rightward donor, the filter trained on two
leftward donors removed more command energy than print energy.
Even with the same nominal gain, a recovered plus could be an
effect of a smaller update. Energy in a command contrast alone
does not predict speed or stop time.

## Decoded results

### 9017 loses the second edge but stops early

Both red edits retained one recognizable plus on all 120 frames.
The stepped right edge disappeared on inspection. Repeating the
[upper-edge defect measurement](hy_box_i2v_fraction.md#9017--stop-and-competing-position-estimates)
on frames 60–95 with red-minus-blue cutoffs 30/40/50 gave median
depths 4.50/4.46/4.50 px before and 1.85/1.76/1.79 px after
rejection. The blue donor measured 1.76/1.73/1.72 px with reversed
color difference.

The silhouette reached its own final ±5 px band on frame 94, down
from 101, versus donor 105. The print reached its band on frame
95 at all three thresholds, versus 94 without rejection and
106–107 for the donor. At 24 fps that is still about half a second
early. The silhouette velocity error decreased from 22.07 to
20.58 px/s, but the mark velocity error rose from 19.00 to 21.36
px/s at threshold 40. The final silhouette overshoot increased
from 6.93 to 10.20 px. The unfiltered 75% control, close to the
75.18% norm here, already had an intact plus, a frame-94 terminal
band and a 20.78 px/s silhouette velocity error.

### 35161 still exits on the left

Donor, unfiltered and filtered first touched the left edge on frames
87, 88 and 88. The largest saturated region dropped below 50 pixels
on frames 114, 110 and 112 respectively and did not return. The
filtered plus was recognizable through frame 92, including partial
clipping. This is an exit test with 87 common positions, not an
in-frame stop. No second badge was flagged or visible at the exit.

### 52489 keeps the print and loses travel

With rejection, one plus was recognized in 120/120 frames, up
from 63/120 at the same nominal strength. The two pieces on frames
44–46 and the ring-like shape on 62–77 and 88–103 disappeared.
Centered print IoU rose from 0.620 to 0.880. A second disconnected
patch of saturated color never exceeded 0.3% of the initial painted
area, versus 96% for the old single-step split control.

The donor was **still moving**. Over the final half second its
velocity was −42.92 px/s, versus −35.93 unfiltered and −10.04 with
rejection. Final displacement went from −132.83 to −119.59 px
against −137.37 px for the donor. Even 1+2 alone traveled farther
(−123.10 px). The full silhouette velocity RMSE increased from
6.14 to 15.81 px/s. The previous 75% run already preserved a
single plus throughout with 9.80 px/s error and an 11.61 px
shortfall. It bounds what the new filter achieved but is not an
exact norm-matched control.

### Matched comparison and decision

All three edited clips and 15 reused controls matched their decoder
hashes for RGB arrays, raw pixels and previews. Recomputed control
tracks, print shapes and paint areas matched the earlier measurements.
Use identical silhouette frames for the donor, 1+2, unfiltered 87.5%
and filtered 87.5%. Exclude multiple prints and require all 13
observations for each 12-frame velocity difference. Values below
are RMSE against the donor, first unfiltered and then filtered.

| Seed | Positions / windows | Path, px | Velocity, px/s |
|---|---:|---:|---:|
| 9017 | 120 / 108 | 16.89 → 18.18 | 22.07 → 20.58 |
| 35161 | 87 / 75 | 5.99 → 6.30 | 6.45 → 6.66 |
| 52489 | 117 / 93 | 5.38 → 12.04 | 6.24 → 16.38 |

The matched 52489 comparison omits frames 44–46 and every window
crossing them. Endpoints above subtract each trajectory's final
eight-frame median. Across the three new clips there were no
opposite-paint detections, multiple full prints, oversized paint
areas or secondary saturated components above 1.1% of the initial
area. These checks and visual inspection found no separate second
box. They cannot exclude two nearly coincident boxes or certify
identical appearance. For example the outer tabletop still differed
from the recipient by 0.78–1.64 RGB levels on average per clip.

Only 35161 passed the combined screen. Keep the 1+2 baseline.
For a follow-up, move the starting box off center, condition a
predictor on paired states and neighboring tokens, and compare
with an unfiltered intervention of equal norm. Measure the decoded
velocity, stopping band and print again. A readable difference or
a lower token error need not survive the remaining blocks.
