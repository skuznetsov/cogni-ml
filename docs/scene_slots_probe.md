# Scene Lab · Independent motion within a projected token

The [previous experiment](scene_gesture_probe.md) committed to one motion
per cell. Here the [layer operator](../scripts/scene_slots_motion.py) emits
32 × 32 × 3 displacement vectors over the same frozen Qwen Image 2.1 and
Ideogram 4.6 Dev fields. This is an offline motion probe. Studio defaults,
encoder weights, pixels and decoder inputs stay unchanged. The viewer draws
tracks over real photographs. It does not synthesize a moved object.

## What the three slots control

- The pinned surface has zero displacement.
- The carrier uses the previous local 2 × 2 response M times the current
  pointer displacement. It stays attached after release.
- The load follows the full pointer translation while held. At the sampled
  release event it retains its accumulated translation. Future motion adds
  M times the pre-release velocity times elapsed playback seconds. There
  is no gravity, collision model or inferred release event.

These are concurrent hypotheses driven by one gesture, not three learned
optical flows. A stable owner ID can select different vectors even at the
same pixel. Pinning a marked point proves control only. It says nothing
about automatically recognizing that point.

The blind route interpolates the previous source VAE graph affinity at
the requested coordinates. Within 8 px the carrier wins. Other sites
within 64 px and graph affinity at least exp(−0.5) get the load on the
outer side of the estimated carrier axis, otherwise the carrier. Sites
outside this neighborhood are pinned. Without an axis the whole local
annulus is a load candidate. Interpolation supplies no new observed detail.
The explicit control changes only the two evaluated identities, with a
second control swapping them. All full fields precede landmark lookup.
The registered wrist is the input gesture. Other endpoint coordinates
enter scoring and the reference display only.

## Round stone behind a leg

The original center estimate (258,399) and knee (259,387) lie on visible
skin in cell (16,24). Their observed displacements are (−11,−166) and
(+16,−22). By the triangle inequality any shared vector has at least
73.25 px mean endpoint error on this pair. The editing request pins the
knee, while the registered photograph has 27.2 px of knee motion.

| Mode | Rise, px | Center error, px | Knee drift, px | Knee error vs photo, px |
|---|---:|---:|---:|---:|
| Shared or blind Qwen | 124.6 | 49.0 | 125.5 | 102.6 |
| Shared or blind Ideogram | 113.6 | 57.7 | 114.4 | 91.7 |
| Explicit load and pin, both | 164 | 45.0 | 0 | 27.2 |
| Swapped identities, both | 0 | 166.4 | 167.5 | 143.1 |
| Two visible clicks behind a foreground surface, both | 164 | 41.7 | 0 | 27.2 |

For both VAEs, blind routing assigns the carrier to both original marks.
It achieves the desired load/pin split in 0/81 independent ±8 px mark
perturbations. The image-blind control happens to split the nominal marks
near the distance cutoff and succeeds in 48/81 variations. This is a
counterexample to treating the nominal split as evidence of recognition.

A flat stroke joining (183,407) and (326,395) also passes the two marked
points at half-width 8 px. It captures the knee at 16 px and classifies
only 10/21 extra source probes correctly at 8 px. A separate occlusion
mode assumes two clicks on the same object with an obstacle between them.
The projected midpoint (254.5,401) initializes a hidden load handle, 4.0 px
from the original estimate. The visible point there competes separately.
Local visible sites within half the click spacing of the segment compare
cosine similarity to the two clicked appearances against the visible
midpoint appearance. Ties stay pinned. The no-image control uses nearest
anchor distance. A rigid lift follows the wrist by (+34,−164), which
explains the remaining horizontal error. Click placement changes the
center estimate by up to 38.5 px across the 16 tested configurations.

## Check the visible boundary separately

The [probe](../scripts/scene_slots_probe.py) cycles four left and four
right stone clicks, excluding the two current inputs from scoring. For
both VAEs the knee stayed still in 16/16 variants. The six unclicked
stone sites followed the load in 96/96 checks and seven interior leg
sites stayed fixed in 112/112. Geometry alone scored 16/16, 96/96 and
106/112. These are repeated measurements on one picture.

At 4× zoom, (212,400) is on stone. An initial provisional label on the
leg was wrong. The revised edge test scores four pairs per contour. Each
pair needs the stone side classified as load and the other side excluded
from the load. A forearm may still move with the carrier. That boundary
test does not evaluate the arm's destination. The first contour was the
shin. The other two were checked after trying spatial averaging there.

| Source features | Shin /64 | Thigh /64 | Forearm /64 | Total /192 |
|---|---:|---:|---:|---:|
| Coordinates only | 14 | 8 | 5 | 27 |
| Qwen, 16 px grid | 11 | 53 | 48 | 112 |
| Ideogram, unpacked 8 px grid | 40 | 54 | 27 | 121 |
| Ideogram, spatial 2 × 2 mean before interpolation | 56 | 54 | 43 | 153 |

The extra Ideogram measurement averages four 32-channel sites per cell
before centering and normalization. It keeps the click set fixed and
is diagnostic only. On the shin Qwen classified 75/128 individual
sites correctly. Replacing the image with unrelated fields scored
56–78. Ideogram scored 104 vs 27–81. Treat the candidate as exploratory
until tested on new occlusions. The rotating slab also falsifies a general
rigid translation rule. It rises 123 px in the other pair, versus 217
with explicit grip translation and 193.3/191.7 with the previous fields.

## Release on the recorded throw

A supplied pointer-up at frame 29 releases the load. Frame 25 is the
source. Scores at frame 78 use 512 px coordinates, positive to the right.

| Mode | Stone ahead of wrist, px | Stone endpoint error, px |
|---|---:|---:|
| Recording | 141 | 0 |
| Held load | −32 | 186.6 |
| Previous Qwen / Ideogram | 168.1 / 180.9 | 57.0 / 64.5 |
| New automatic or explicit Qwen / Ideogram | 171.6 / 183.6 | 58.6 / 66.0 |
| New geometry-only load | 175.4 | 61.0 |

The rigid launch origin slightly increases error. Ideogram ends at
x = 514.6, outside the image. For both VAEs, deleting every later wrist
sample leaves the entire free field identical. Releasing leaves the
carrier identical to the held carrier. Frames 27–30 all place the load
ahead by the end. From 60 to 78 the wrist moves (+11,−1), the real stone
(+163,+13) and the forecasts (+142,−18.7) and (+146.4,−18.9). Neither
captures the downward turn. Two of three unrelated images per VAE still
split stone and elbow correctly. With independent ±8 px mark perturbations
the correct split survives 48/81 and 54/81. One throw does not establish
general visual inference of contact or biomechanics.

## Reproduce

Use the Python environment and directories of the [vector](scene_vector_probe.md)
and [gesture](scene_gesture_probe.md) runs. Set VECTOR and GESTURE to
the completed runs, OUT to a separate folder, and py to the interpreter.
The script pins the prior metrics, checks the 11 photos, 12 cached fields
and three heads, and compares all 432 displacement components across the
eight prior trials exactly. No training or network access is required.

~~~bash
set -eu
export PYTHONPATH="$PWD/scripts" PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for suite in scene_slots scene_gesture scene_vector scene_photo qwen4_drag; do
    "$py" -m unittest discover -s spec -p "${suite}*_spec.py"
done
"$py" scripts/scene_slots_probe.py "$VECTOR" "$GESTURE" "$OUT"
~~~

Open OUT/index.html beside frames/. Scrub, change owners, select a pair
of handles or drag either photo to drive both models. Release the pointer
in the throw scene. Return to the recorded gesture to compare against
the actual endpoint. The viewer uses exported linear bases and a 1.2 s
custom continuation. The time axis of the two photo pairs is normalized.

OUT/metrics.json contains trial-level scores, fingerprints, jitter and
controls. OUT/summary.json compares common modes. Two runs matched on all
nine output files. Chromium matched 196 numerical positions to 1e−8 px
and exercised custom lift, release, hold, reset and the narrow layout.
Refresh after changing source registration, marks, slot rules, packing,
weights or gesture timing. Verify the next candidate on independent
occlusions with known identities before using it for automatic edits.
