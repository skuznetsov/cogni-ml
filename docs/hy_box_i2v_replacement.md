# HyNomas motion coefficient replacement after block 39

Replacing 128 of 2,048 coordinates made the red box move in the
requested direction on two seeds with the ordinary basis. Neither
basis removed duplication on 52489. The appearance-penalized basis
also introduced a split on 9017. None of the six replacements passed
the joint path, endpoint and single-object test.

## Question and counterexamples

The [additive experiment](hy_box_i2v_subspace.md) produced two plus-marked
boxes on seed 52489. If adding a new trajectory while retaining an old one
inside the selected subspace drove the duplication, overwriting those
coordinates should leave one red, plus-marked object on the donor path.
A stationary box, a turn in place, an exit on the wrong side, or a return
to the start can eliminate double prints while still failing the edit.
A successful change in direction could also import the donor's blue paint.

Use the original two 512 × 288 photos, captions and histories, 120 frames
at 24 fps, eight Euler steps, seeds 9017, 35161 and 52489. Keep the two
rank-128 bases from the earlier experiment fixed for each held-out seed.
The first was fitted to unmarked right-minus-left states on the other
seeds. The second used the marked factorial pairs on those seeds and
penalized sensitivity to photo changes. These are paired comparisons on
known cases. No new object or independent test scene is introduced.

## Intervention

For each of the 4,320 visual tokens let R be the red recipient, B the
blue opposite-command donor and A the blue state under the recipient's
command. Put P = U Uᵀ with orthonormal columns of U. Change only the
visual output of zero-based block 39 on Euler step one. The subsequent
blocks see the live recipient text. The original recipient prompt and
T0 cache remain active through all later steps.

| Method | Output | Coefficients in U |
|---|---|---|
| Original addition | R + (B − A) P | R U + (B − A) U |
| Replacement | R + (B − R) P | B U |

Both methods retain R in the orthogonal complement before rounding.
The difference between them is exactly (A − R) P in real arithmetic.
That term includes everything the photo change affects under the same
caption, potentially including the preferred trajectory. Replacing
coefficients cannot establish that a basis represents motion alone.
Compute the difference in FP32 and round the injected state to BF16.

Load the actual old activations and verify both additive patches against
their original hashes. For each new arm check the live R at the splice,
then replay the unchanged and additive suffixes with the same text.
Require both first-step Euler latents to match their saved hashes before
continuing. The opposite red pass is used only for a first-step velocity
diagnostic. The old decoded controls are reused. A replay of step one
does not establish repeatability of all eight steps.

## Evaluation

Compare both variants on identical frames where the donor, addition
and replacement have a single complete hue-independent silhouette. Use
the median of their shared valid first-eight-frame observations to
center each track, requiring at least four initial observations. Report
support separately. Also inspect each entire clip and its individual
track relative to the donor, including frames dropped by the paired
metric. A broken track cannot certify a successful transfer.

The working motion criterion for this experiment is at most 10 px path
RMSE and a matching end position (within 10 px using the final eight
frames), or an exit on the same side within eight frames of the donor
without returning. Evaluate the paint, the printed symbol, duplicate
instances and table separately. Follow the [original measurements](hy_box_i2v_subspace.md#measurement)
on native RGB before compression. Count enclosed white prints even when
two footprints merge or a silhouette becomes invalid. Inspect the images
for emerging copies, clipping and discoloration. The table measurements
do not certify plausible illumination on the moving object.

As a second alarm, compare the area with HSV saturation ≥ 80 and value
≥ 45 after a 3 × 3 morphological opening to its first-eight-frame median.
Inspect frames above 1.5×. None of the original donor or recipient clips
exceeded 1.18×. In the old 52489 projection the area crossed 1.5× at
frame 69, before the second print was detected at frame 78. A close-up
or a rotation could also trigger this test. It cannot count objects.

After seeing the first split, add two exploratory checks. Map the center
of each enclosed print back to the tabletop. On frames with two prints
in the edit and one in each control, compare the two horizontal
displacements to the two controls. Subtract each clip's initial median
print position using the same single-print frames. Sort both pairs each
frame. This minimizes squared error even if identities can switch freely.
A large error rejects literal superposition of both measured paths.

Score each print separately by resizing its own white component bounding
box to 64 × 64 with nearest-neighbor sampling. Require IoU ≥ 0.55 and a
margin ≥ 0.10 over the other source shape. Record the median red minus
blue value in the two-pixel border. This test ignores scale, location and
aspect ratio. Use it only for recognizability, including on duplicate
boxes. The strict score retains relative placement in a single silhouette.

## First-step diagnostics

All six injected states matched the separately reconstructed BF16
patches. The coordinate error after rounding, relative to the intended
change in U, was 0.17–0.26%. The corresponding error outside U was
0.63–0.97%. The extra same-command term had 0.82–1.24 times the norm of
the additive edit in U. It is large enough to be a competing signal.

Each cell below gives addition → replacement. The target for this
diagnostic is the velocity difference when reversing the **red** command.
Projection is the signed coefficient along that difference. Off-axis is
the residual norm divided by the target norm. Neither measures screen
motion or the number of boxes.

| Seed | Basis | Projection | Off-axis |
|---|---|---:|---:|
| 9017 | Ordinary | 0.660 → 0.816 | 0.468 → 0.446 |
| 9017 | Appearance-penalized | 0.557 → 0.725 | 0.503 → 0.462 |
| 35161 | Ordinary | 0.596 → 0.571 | 0.456 → 0.771 |
| 35161 | Appearance-penalized | 0.621 → 0.687 | 0.425 → 0.529 |
| 52489 | Ordinary | 0.981 → 0.987 | 0.304 → 0.432 |
| 52489 | Appearance-penalized | 1.007 → 1.072 | 0.320 → 0.308 |

## Decoded results

All frame numbers start at zero. Report displacement relative to the
table. Compare addition and replacement only on common complete frames
below. Read the outcome through frame 119, including tracking failures.

| Seed | Basis | Common frames | Path RMSE in px, add → replace | Outcome after replacement |
|---|---|---:|---:|---|
| 9017 | Ordinary | 99 | 44.86 → 30.52 | Overshot the stop and reached the right edge |
| 9017 | Appearance-penalized | 93 | 57.34 → 60.28 | Split, then only the near-start box remained |
| 35161 | Ordinary | 87 | 15.21 → 14.99 | Exited left and stayed out |
| 35161 | Appearance-penalized | 87 | 18.24 → 16.98 | Reappeared from the right with a changed print |
| 52489 | Ordinary | 43 | 8.13 → 4.33 | Two prints from frame 43 |
| 52489 | Appearance-penalized | 67 | 31.14 → 25.65 | Two prints from frame 73 |

**9017.** The previous ordinary addition rotated almost in place.
Replacement reached +193 px on frame 98, versus +117 px for the donor
on that frame. It crossed the right edge on frame 99 while the donor
settled at +137 px. All 104 detectable prints resembled a plus.
With the second basis two prints were detected on frames 84–98, absent
in its additive control. The area test flagged frames 82–102.
A blue-gray seam was visible during the split. The largest connected
component of the fixture's blue mask reached 318 pixels on frame 82
and occupied an 8 × 55 bounding box. The red control had none. This
local change alone cannot identify the source of the blue color.

**35161.** Both additions had brought the box back toward its start.
Ordinary replacement reached the left edge at frame 93 versus 87 for
the donor. The largest saturated region fell below 50 pixels at frame
116 versus 114 for the donor and stayed below that level. All 97
detected prints resembled the plus in the component test. The other
replacement touched the left edge at 96 and showed paint at both edges
on 105–106. It re-entered from the right and settled near the start.
The last 12 prints resembled an X. The component test classified them
as unknown. Here edge contact means more than 15 saturated pixels in
the outermost three columns on that side.

**52489.** The ordinary basis increased the number of double-print
frames from 42 to 77. The second basis decreased it from 53 to 47.
Both ended with two red boxes. The small 4.33 px error covers just the
43 frames before the ordinary replacement had two detectable prints.
In the other replacement a translucent second box was already visible
at frame 68. Saturated area crossed 1.5× at frame 71. Its second print
became detectable at frame 73. The ordinary replacement retained a
recognizable plus on 152 of 154 prints in double-print frames and the
other on 94 of 94. These counts cannot certify identity.

Even allowing free swaps at each frame, the two print paths missed
the two controls by 54.85 and 53.52 px RMS, respectively, over the
frames with two detected prints. Median separation over the final eight
frames was 95 and 104 px against 266 px between the control paths.
The duplicate boxes do not trace literal copies of the two original
motions.

As a post-hoc comparison, frame 78 was the first frame with two
detected prints in all four edits of 52489. Across these edits the left
mark was at −134 to −130 px and the right at +130 to +134 px. The
untouched prints were at −76 and +121 px. Timing varied more than the
two positions on this particular frame. This observation uses one seed.

### Appearance and background

The hue-independent detector accepted 507 complete single silhouettes
across the six replacement clips. The red detector accepted all 507.
No accepted silhouette had blue-dominant paint. This result misses
partial boxes and the seam on 9017. No normalized print matched the
donor ring. The stricter placement-sensitive test gave the following
results. RGB errors use the 0–255 range against the same-seed red
control. Paint is compared on paired frames only. Table strips use
rows 4–47 and 266–283 on **all** 120 frames per clip.

| Seed | Basis | Strict plus / complete | Paired paint frames | Paint MAE | Table strip MAE |
|---|---|---:|---:|---:|---:|
| 9017 | Ordinary | 94/99 | 99 | 11.64 | 1.07 |
| 9017 | Appearance-penalized | 86/93 | 90 | 7.06 | 1.02 |
| 35161 | Ordinary | 89/93 | 93 | 5.03 | 1.67 |
| 35161 | Appearance-penalized | 88/108 | 108 | 5.78 | 1.73 |
| 52489 | Ordinary | 39/43 | 43 | 4.27 | 1.43 |
| 52489 | Appearance-penalized | 71/71 | 71 | 10.29 | 1.35 |

The scenery remained visually similar. The strips changed, and this
check cannot certify occluded texture, cast shadows or exact preservation.

### Interpretation and next control

The six new runs passed the original and additive first-step hash
checks. Rechecking all 18 decoded clips reproduced the previous
silhouette summaries for all 12 reused controls. The checks cover
2,160 native RGB frames. These results refute the sufficiency of
overwriting this rank-128 span once to prevent duplication. They leave
open the role of the rest of the visual state and the opposing command
on later steps.

First test the opposite-command **red** coordinates at the same splice,
keeping everything else fixed. This removes the cross-photo difference
from the swap. If splits persist, test alignment of the remaining
caption separately, with an unpatched caption-switch control. Do not
attribute the split to any one of these mechanisms yet. Repeat after
changing fixtures, captions, weights, basis, schedule, decoder or tracker.

## Reproduction

Use the [marked baseline](hy_box_i2v_subspace.md#reproduction) including
both additive arms as D. Use a fresh writable directory E. The runner
links the previous inputs and four reference clips per seed into E.
Keep D available while inspecting E. Run the model and decoder serially.

```sh
export PYTHONPATH="$PWD/scripts" PYTORCH_ENABLE_MPS_FALLBACK=0
"$TP" scripts/hy_box_marked_replace.py "$D" "$E" --seeds 52489 35161 9017
"$EP" scripts/hy_box_marked_decode.py "$E" \
  "$E"/seed{52489,35161,9017}/{replace,replace_contrast} \
  --decoder build/hy_box_i2v_decode
"$EP" scripts/hy_box_marked_score.py "$E" --replacement --seeds 52489 35161 9017
"$EP" -m pytest -q spec/hy_box_*_spec.py
```

Inspect `replacement/seed*/{replace,replace_contrast}.json` for injection
and replay digests, rounding errors and velocity diagnostics. Inspect
`seed*/measurements.json` for paired motion errors, areas, prints, paint,
table registration and per-frame tracking failures.
