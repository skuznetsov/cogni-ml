# A whole-box intervention and directions in HyNomas blocks 22–31

**Scene Lab, 2026-12-21.** This experiment revisits the
[released-neighbor experiment](hy_box_release.md) at `be7f1f42`. A
moving print on a stretching plate had made the earlier result hard
to interpret. The short pull is the most discriminating case. Only
the bar should move the second box B. Moving a slack chain by 32 px
cannot exhaust its 48 px of play.

**Result.** A moved with a visible fastener on the pulls, but the
link detached. The far side of B remained closest to its stationary
pose in every main edit. The signals distinguish push from pull
better than they distinguish contact from a bar. Keep coupling
disabled in the editor.

## Design

Use the same [12 procedural stills](hy_box_motion.md) in four matched
groups. Appearance and noise seed change together. Within a group only
the hardware changes. Keep the same frozen distilled HyNomas, clean
one-slot history, zero initial text token, one future slot, pinned
DCAE-V and soft schedule (0.35 → 0.175 → 0). This diagnostic does not
run the usual long video sampler. No training or fitted readout.

| Move A, px | Expected B, contact | Rigid bar | Slack chain |
|---|---:|---:|---:|
| +64 | +64 | +64 | +64 |
| −32 | 0 | −32 | 0 |
| −80 | 0 | −80 | −32 |

These are minimum horizontal displacements under the fixture assumptions.
The model gets no such targets. The input is a prescribed pose change
of A, not a simulated force. In the push A crosses B's original left
edge. The two pins coincide at x = 288 and the B print at x = 304 is
covered. Neither site can identify independent motion in this case.

1. Render the complete foreground plate, both sets of prints, scratches
   and pin at each pose in the **contact-only** fixture. The other plate
   stays put. Its occluded part is covered. The table is exposed where
   the plate used to be. Repeat the still four times and encode once.
   The zero poses must exactly reproduce the archived contact codes.
2. For each original joint add the same masked difference between the
   moved and neutral contact codes. Limit it to the swept plate cells
   including its pin. This controls the actuator across joint types.
   The encoder has spatial context, so the residual can still encode
   local occlusion and table appearance. This is a controlled synthetic
   intervention, not an object extractor for arbitrary photographs.
3. Apply this drive only on the first evaluation. On the second carry
   the entire previous result in rows 4:11, columns 0:15 (105 cells),
   covering both sweeps and hardware. Refresh only the exterior with
   the original context and matched noise at the new sigma. No final
   paste. The release differs from the previous 53-cell mask, so the
   comparison with that experiment does not isolate a single change.
4. Run a separate direct B intervention for calibration. Repeat both
   experiments with the same contact-only future input for all three
   links. This leaves the original still's cached K/V as the only
   link-specific input in that control. There are 48 branches per
   panel including neutrals, four panels in all.
5. Compare only rows 6:10, columns 10:12, on the far side of B.
   All eight cells are identical across commands on entry to the first
   evaluation in the A-driven runs. Capture the residual stream before
   attention, after its gated addition and after the FFN addition at
   each one-based block 22–31. Branch minus its own neutral gives a
   16,384-dimensional vector. Subtract consecutive phases to isolate
   attention and FFN updates. The components have no physical units.
6. The primary readout uses post-FFN on step two. Compare unit directions
   by cosine. For each vector compute the cosine to a direct −32 B
   shift minus the cosine to a direct +64 B shift. Test the sign on
   the distinct −80 B control first. This reference is asymmetric in
   distance. A positive score alone cannot identify leftward travel.
   Average ten blocks within each group, then take the median of four
   group means. Preserve the four paired contrasts. Layers, edits and
   adjacent cells are not independent repetitions.

## What changed in B

In the main panel the B response changed much more between push and
pull than between contact and bar. Each entry below is a cosine
between two command-minus-neutral vectors, reduced over the ten blocks
and four groups as specified above. A cosine of one means parallel
directions regardless of magnitude.

| Compare link types for one command | +64 | −32 | −80 |
|---|---:|---:|---:|
| Contact and bar | 0.9948 | 0.9876 | 0.9874 |
| Contact and chain | 0.9195 | 0.9342 | 0.9284 |
| Bar and chain | 0.9209 | 0.9324 | 0.9256 |

| Compare commands within one link | Push and short | Push and long | Short and long |
|---|---:|---:|---:|
| Contact | 0.3736 | 0.3168 | 0.8711 |
| Bar | 0.3742 | 0.3117 | 0.8705 |
| Chain | 0.3695 | 0.2862 | 0.8549 |

For contact vs bar on the short pull, the isolated attention updates
had cosine 0.9832 and the isolated FFN updates 0.9863. Both preferred
the left reference more for the bar in only two of four groups. The
agreement of the residual directions was therefore also present in
the two additions considered separately.

The direct −80 B control preferred −32 to +64 in **12/12** group-link
pairs. The two reference directions themselves were positively correlated
(median near 0.39). A push on A favored +64 in all 12 pairs, also
consistent with simple overlap. In both pulls the sign followed the
group instead of the link. Groups 1 and 3 favored the left reference,
groups 2 and 4 the right reference, for all three links.

For the short pull the median left preference briefly became positive in
blocks 25 and 26 for all three link types. At block 25 it was +0.0304
for contact, +0.0303 for the bar and +0.0449 for the chain. At 28 the
same values were −0.0724, −0.0717 and −0.0368. Selecting the peak
would have credited the rigid setup for a pattern shared by contact.

The bar's short-pull preference minus contact was +0.0030, −0.0064,
−0.0054 and +0.0141. Subtract the short pull from the long pull for
each link, then subtract the contact change from the chain change.
The four results were −0.0048, −0.0197, +0.0029 and −0.0246. Neither
comparison consistently gained the expected leftward component.
Separately subtracting the contact vector before normalizing gave a
median cosine with the direct contact −32 reference of −0.0318 for the
bar contrast and −0.0321 for the chain contrast.

## Controls and limits

The CPU audit reproduced all 12 main first-step neutrals exactly
against the previous wide run. It checked both steps' inputs, the
105-cell carry, the initial B exclusion, block boundaries, shared neutrals
and identical contact results across the two history treatments.
The history-only inputs were identical across links at step one.

The nearest-token check finds both marks on A in 12/12 pushes and
12/12 short pulls. It fails on all long pulls, even on the four clean
−80 encoder inputs. The 32 px grid misses the half-token phase.
An additional closed-set check compares final codes against the four
clean encoder poses of the same appearance by cosine. Use rows 6:10,
columns 0:8 for A or 10:15 for B to avoid the collision. In the main
panel A matched the commanded pose on 36/36 edits, B matched its
neutral pose on 36/36 and directly driven B matched its own command on
36/36. The smallest winner margin over the runner-up was 0.264 for
driven A. This checks gross placement and reuses the actuator's own
pose bank. It cannot verify mark texture, pin placement, motion below
the reference spacing or joint continuity.

In the direct B controls the token tracker also recovered both B sites
in 24/24 integer-token shifts. In the main panel both B sites tracked
as stationary on 24/24 pulls. Only the far B site tracked in the 12
pushes and it stayed at the neutral offset in all 12. The median norm
of the final B-core edit divided by the corresponding direct B edit
was 0.162 for push, 0.035 for short pull and 0.040 for long pull. These
are ratios in the terminal code, not fractions of physical travel.

### Decoded inspection

Decode all 12 main branches of group 1 with the FP32 DCAE-V decoder,
independently, using the last RGB frame for each. These measurements
apply to a single appearance. The other groups were assessed in latent
space. The A chroma boundary moved by +64, −31 and −80 px across all
three links. Its width changed by −2 to −3, −1 and +1 px respectively.
The same boundary test on the earlier short pull gave +31 px of
stretch. The chroma box around B can absorb the bar, so use B's two
prints and the far edge to check travel.

The strict A print-and-pin test did **not** pass on any of the nine
edits. Prints were redrawn, the neutral patch tracker lost confidence,
and some poses showed faint traces at the original edges. Retain that
failure. An exploratory shape-only check, added after observing the
short pulls, looked for a light ring with a darker center and rim
across 24 angles. In the y = 158…193 band all three short pulls had an
A ring at x = 193 (target 192), all long pulls at 143–144 (target 144),
and the B ring stayed at 287–288. Only one ring was visible at the
push collision. This check cannot identify a particular pin or certify
the link. The original and moved ring appearances differ.

The bar and chain visually separated from A's moved pin during the
pulls. The two B prints' mean horizontal displacement, corrected for
background drift, had magnitude below 0.07 px in each of the six pulls.
This is a tracker estimate, not a bound on physical position. In pushes
the visible B area narrowed by 61–62 px and the far print stayed
within 0.06 px horizontally. The near print was untracked. The model
could maintain much of the hardware at the old site even after the
first box moved. Inferring a constraint from this result would require
assuming the constraint survived the intervention.

## Noise reassignment

With link differences confined to cached history, the contact and
bar short-pull response directions had cosine 0.9939. The bar gained
+0.00641, +0.00197, +0.00021 and +0.01579 in left preference relative
to contact. All four signs agreed, even with a shared contact calibration
in an exploratory cross-check. This weak lead had two counterexamples.
It exceeded the chain in only three groups using the matched reference,
and the main bar–contact comparison split two against two. The chain
long-minus-short contrast exceeded contact in only one history group.

To challenge that observation, repeat the four latent panels once
with the next group's noise, keeping each still, command, branch,
mask, calibration and layer unchanged. The seed order changes from
9017, 35161, 23173, 49139 to 35161, 23173, 49139, 9017. The prespecified
sensitivity question for this follow-up was whether all four signs
persist and whether the bar also exceeds the chain. These are reused
fixtures and seeds.

After reassignment the history-only short-pull bar advantage was
+0.00501, −0.01206, −0.00707 and +0.00104. It exceeded contact in
2/4 groups and the chain in 2/4. The ordinary bar–contact comparison
was positive in 1/4. The chain contrast was positive in 1/4 in both
panels. The 4/4 history observation did not survive the seed change.

The direct −80 positive check still passed in 12/12 cases in each
panel. The ordinary pull score retained its original sign for the same
appearance in 21/24 comparisons (12/12 short, 9/12 long). Only 3/24
matched the sign previously observed for the incoming seed because the
original signs alternated. These comparisons share inputs and cannot
estimate a population effect. All 12 pushes still favored the right
template. In the rotated main panel B again preferred the stationary
pose on 36/36 edits and the directly driven B preferred its commanded
pose on 36/36. No additional RGB sample was drawn for this check.

## Interpretation

This is evidence of sensitivity to an intervention. It does not
demonstrate reliable propagation of a mechanical constraint. A soft
start favors the source, the contact-derived driver does not move the
bar's end with its pin, and overlap makes pushing ambiguous. The next
discriminating check is a short pull with a shared local attachment
patch covering the pin and the first part of the connector. Leave both
the rest of the connector and B free. Gate the comparison on an intact
joint and an unchanged neutral, and include a visually similar broken
joint control. A result here does not establish a limit of normal video
generation.

## Reproduction

Use the model paths and archived source and wide soft runs described
in the [previous experiment](hy_box_release.md). `V39` contains
`sources/queries.json`, `V40` contains `release/sweep/step-1.npy`.
Use a fresh output directory. The audit and analysis can be repeated
without starting a model.

```sh
mkdir "$OUT"
python3 scripts/hy_box_pose.py "$V39" "$OUT" --encode
python3 scripts/hy_box_pose.py "$V39" "$OUT" --run "$V40"
python3 scripts/hy_box_pose.py "$V39" "$OUT" --audit "$V40"
for d in "$OUT" "$OUT/history"; do
    python3 scripts/hy_box_direction.py "$d" > "$d/direction.log"
    python3 scripts/hy_box_release_score.py "$V39" "$d/drive"
done
python3 scripts/hy_box_pose.py "$V39" "$OUT" --run "$V40" --rotate-noise
python3 scripts/hy_box_pose.py "$V39" "$OUT" --audit "$V40" --rotate-noise
for d in "$OUT/rotated" "$OUT/rotated/history"; do
    python3 scripts/hy_box_direction.py "$d" > "$d/direction.log"
done
python3 scripts/hy_box_release_decode.py "$OUT/drive"
python3 scripts/hy_box_pose_score.py "$OUT/drive/audit" > "$OUT/geometry.json"
PYTHONPATH=scripts python3 -m pytest -q spec/hy_box*_spec.py
```

The direction CSVs retain all case, pair and contrast values. The
calibration's −80 check repeats per command in the case file. Count
it once per layout and link. The earlier release scorer's B goal is
specific to the A intervention. For direct B controls use its
`both_b(sites(neutral, candidate), command)` instead.
