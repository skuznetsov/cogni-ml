# Can a drag in one HyNomas still move a neighboring box?

**Decision, 2026-12-21.** This probe did not recover a useful rule for
transmitting motion. A local grip failed to move both marks on the driven
box. Driving a larger region moved its paint, but the other box kept its
position even in the rigid case. Keep automatic attachment inference off.
This tests one way of asking a frozen model for motion. The question of
what mechanical information the checkpoint contains remains open.

## What the experiment asks

The [earlier analysis](scene_motion_hypotheses.md) found that a single
projection could read some appearance cues. Here a model must predict
a change **outside** the edited region. The 512 × 512 overhead still
shows two touching 160 px boxes A (left) and B (right). Only the hardware
differs within each triplet. There are four matched appearance and noise
pairs, with one seed per appearance. No other view or actual motion is
available. These are four groups of correlated trials.

For scoring only, assume horizontal motion, nonpenetration, an unbroken
link and the smallest displacement of B compatible with the imposed
displacement of A. The chain centerline is 112 px long with pins 64 px
apart, leaving 48 px of slack. The fixture does not measure forces,
friction, rotations or timing. The table gives **expected B displacement
in pixels** if the actuator succeeds.

| Command to A | Touch only | Rigid bar | Slack chain |
|---|---:|---:|---:|
| Neutral | 0 | 0 | 0 |
| Push right 64 | +64 | +64 | +64 |
| Pull left 32 | 0 | −32 | 0 |
| Pull left 80 | 0 | −80 | −32 |

The joint label and expected positions are absent from the model inputs.
No branch writes to the right half of the latent grid. B may change in
every denoiser evaluation. The encoder itself has spatial context, so the
intervention cannot isolate semantic ownership at the seam.

## Results and disconfirming controls

1. **Future from noise.** With even the neutral grip, the cosine between
   initial and final scene latents was 0.0155–0.0496 over the 12 stills.
   The decoded neutral example lost the scene outside the supplied patch.
   Reject this arm for motion inference. Similarity between two failed
   predictions with shared noise would be misleading.
2. **One evaluation from the noised still.** After the failure above, use
   sigma 0.35 with identical noise between branches. Neutral cosine was
   0.9318–0.9479. The 3 × 3 grip moved both A markers to the requested
   locations in 0/36 nonzero commands by the coarse latent test. Driving
   the interior instead got both markers right in 12/12 short pulls.
   In the decoded example the old left corners and pin stayed within
   0.15 px horizontally of the paired neutral. Paint can slide under a
   stationary rim.
3. **Exploratory contour intervention.** Expand the driven area to include
   both horizontal edges and the left pin. For the short pull, both A
   marks and an upper A column matched one token left in 12/12 cases.
   The right marks matched zero horizontal shift in **36/36** nonzero
   commands, all links and all four appearances. Minimum winning cosine
   was 0.9982 and the minimum lead over a competing offset was 0.2529.
   This is a coarse test with 32 px pitch. B features changed in every
   edit. Their change did not amount to a corresponding translation.

The RGB audit covers one appearance, seed 9017, with three matched
neutrals and all nine contour edits. The predeclared source tracking
criterion failed for all three neutrals. Even the contact DCAE round trip
without the transformer lost several fine print matches. No
source-to-output motion result passes that criterion. Instead, the
following observations use decoded, matched neutrals as a **secondary**
diagnostic. The original pass flags remain false.

- **Short pull.** The colored extent of A changed from [96, 255) to
  [65, 222) in all three images, a center change of −32 px. The two
  pieces of the rigid bar separated. The driver itself splits the link
  across the intervention boundary. The denoiser did not repair it by
  translating B. A's fine prints could not be tracked reliably.
- **Push.** Protecting B clipped the part of A that should enter B's old
  footprint. A's painted width shrank from 159 to 96 px. Only the grip
  column followed the push in Z. This cannot test a clean collision.
- **Long pull.** The command spans 2.5 tokens. Interpolation smeared the
  prints, the paint reached the left frame edge and both A marks matched
  a nearest requested offset in only 9/12 trials. The chain remained
  arched above the gap in the audited image. The failed grip prevents an
  inference about a precise slack threshold.
- **B in all nine pairs.** Both B prints tracked with correlation at least
  0.949 after matching to the neutral. The maximum absolute horizontal
  shift after background correction was 0.138 px for a print, under
  0.26 px for the right pin and under 0.05 px for the two outer corners.
  These are tracking estimates. They do not imply identical pixels or
  calibrated subpixel accuracy.

An exploratory projection of the change onto a direct B-core translation
was between −0.13% and +1.02% of the template across contour edits. Test
one token left for either pull and two right for the push. A full copy
has projection 1. The bar exceeded the matched free contact for the
short pull on only 1/4 appearances. This is a directional check in
feature space, with no conversion to distance or probability.

## Capture and scoring

Use the frozen distilled HyNomas bac719a8 checkpoint and a31c0fe0bcc4
source on MPS. Repeat **one** RGB still four times for the temporal
compression of DCAE-V, giving one 16 × 16 × 32 history grid. Evaluate
all 54 segment-causal blocks with one clean history slot at time zero,
cached history K/V, one future slot, and one initially zero hidden text
token per slot. No prompt, action embedding or camera path is supplied.
Block weights are rounded to BF16 for storage and evaluated in FP32.
Use the BF16 encoder and the original pinned DCAE-V decoder in FP32.
This reduced diagnostic differs from full video sampling in history,
segment length and conditioning.

Each of the four arms has 12 stills × 4 commands including neutral.
The free arm uses eight shifted Euler steps (shift 5), with the displaced
patch mixed with matched noise at each input sigma. Anchored arms start
at 0.65 Z + 0.35 noise and take one step to zero. This favors keeping
B stationary. No target is pasted into the final result. Check exact
equality of the first free step across commands and of anchored neutral
latents across drivers. Check source hashes, noise, actuator masks and
targets. Search horizontal offsets −3 through +3 tokens by cosine of
three-token columns against matched neutrals. Allow 16 px for A's
nearest-token match.

For RGB, use normalized correlation ≥ 0.65, peak margin ≥ 0.025 and
background drift ≤ 4 px. Require both A markers within max(8 px, 25%
of command), vertical error ≤ 8 px, both B markers within 8 px of the
target horizontally and vertically, and mutual agreement within 8 px.
Require a passing neutral. Report marker validity separately from the
color extent. Tests recover known translations on all 36 synthetic
print pairs, cover camera drift and ambiguous patches, and reject a
one-marker response or direct target leakage. These controls validate
measurement code on known inputs only.

## Reproduce

Use a fresh output directory with the local checkpoint layout in
[hy_nomas_scene_response.py](../scripts/hy_nomas_scene_response.py) and
[hy_contact_decode.py](../scripts/hy_contact_decode.py). The CPU tests
use NumPy, OpenCV, Pillow, PyTorch, safetensors and pytest. Captures
require MPS and the pinned upstream dependencies.

~~~sh
export PYTHONPATH="$PWD/scripts"
OUT="$(mktemp -d)"
for stage in prepare sample anchored outline
do
  python3 scripts/hy_box_probe.py "$stage" "$OUT" || exit 1
done
python3 scripts/hy_box_decode.py "$OUT"
python3 scripts/hy_box_score.py "$OUT"
python3 -m pytest -q -p no:cacheprovider spec/hy_box*_spec.py
~~~

The local v39 run produced 192 latent rows in latent.json and 18 visual
checks in audit/ and rgb.json. Use --latent-only to skip the visual audit
when rescoring. The original and repeated history controls, one failed
free neutral and three interior edits are separate from the 12-frame
contour comparison. Recheck conclusions if the fixture, intervention,
conditioning, sampler, weights or scoring changes.

**Next discriminator.** Start with the one-token pull. Validate a neutral
with normal temporal and text conditioning. Then release the same region
around the joint and B in every branch, independently of joint type,
without supplying its destination. Require neutral stability, motion of
both A markers and an intact rigid link. A separate known-motion control
must demonstrate that a B displacement survives this sampler. Only then
test a second grip and unseen layouts for a bar-specific response and a
chain response that begins past the slack distance.
