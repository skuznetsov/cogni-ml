# What can a single still tell Scene Lab about motion?

**Decision, 2026-12-21.** Test whether a single description of a scene
can predict how multiple points respond to different drags. Keep more than
one possible attachment when the view is ambiguous. Keep automatic joint
assignment off. The control below uses existing frozen HyNomas measurements.
The motion representation and the proposed experiment are untested.

## The new control

Could the useful peripheral signal in the [trim study](hy_decoy_joints.md)
already be available before transformer attention mixes spatial tokens?
Replay the same four known bar and base sites, two reference banks, sign
rule and interpolation. Each bank uses the plain hinge and slide from four
opposite-parity layouts. Compare the DCAE-V input Z, the input H to the
query projection, Q and K at block zero and the original aggregation over
54 blocks. Q and K are sampled after normalization and before RoPE.
The first projections have access to an encoder with spatial context.
Subtracting the spatial mean also couples sites. Removing the explicit
center sample cannot establish that the center has no influence.

Each entry gives **individually correct stills / 16**. The final two columns
refer to the replica. Complete means both individual signs are right.
Ordered means the hinge scores higher than the slide even if both have
the same sign. Eight layouts are the units of comparison within a panel.

| Four sites unless specified | Plain | Misleading | Replica | Complete / 8 | Ordered / 8 |
|---|---:|---:|---:|---:|---:|
| RGB area means on the 8 × 8 grid | 8 | 8 | 8 | 0 | 5 |
| DCAE-V Z | 10 | 10 | 10 | 2 | 6 |
| H at block 0 | 10 | 12 | 11 | 3 | 6 |
| Q at block 0 | 10 | 12 | 13 | 5 | 7 |
| K at block 0 | 8 | 9 | 8 | 1 | 7 |
| H across 54 blocks | 14 | 12 | 11 | 3 | 8 |
| Q across 54 blocks | 15 | 13 | 12 | 4 | 8 |
| K across 54 blocks | 15 | 13 | 12 | 4 | 8 |
| Prior aligned RGB crop, supplied pose | 16 | 16 | 16 | 8 | 8 |

The four-site RGB control averages each 32 × 32 tile, then applies the
same centering, bilinear sampling and unit normalization as Z. Omitting
centering on the replica also gave 8/16 RGB and 10/16 Z. The aligned crop
keeps detailed evidence of contact contours that the grid averages away.
It is a separate appearance control with a different field of view.

Q at block zero already carries a useful cue on the misleading panels.
Across those two sets its sign count changes from 12 to 13 while the full
Q score changes from 13 to 12. The latter performs better on plain views,
and K gains over its initial projection. Neither readout wins universally.
The two full projections make the same four replica mistakes. These are
correlated measurements. Comparing a first projection with an aggregate
cannot isolate a causal contribution of attention, FFN or depth. These
comparisons are retrospective on two known panels of one drawing family.
Select no winning layer from them.

## What prior tests actually separate

| Observation | Consequence for the next query |
|---|---|
| [Arm roles](hy_qk_connections.md) were all correct on 22/24 arms for both Q and K, then 0/12 each after a renderer change. | Keep appearance changes independent of changes in working contacts. Test an unseen family and a different renderer separately. |
| [Rotation probes](hy_rotation_response.md) recovered the imposed pivot in 260/260 cases even upstream. A local perturbation gave each gated stream 1/16 complete painted and plain pairs combined. | A supplied motion can be read back. A derivative of a feature with respect to an image edit has no guaranteed interpretation as material motion. |
| [Frozen candidate ranking](scene_frozen_ranking.md) switched correctly on 1/8 pairs for Qwen Image, 5/8 for Ideogram and 2/8 for HyNomas. Ideogram got 3/8 on a new panel. | The image models saw only endpoints. HyNomas saw a partly supplied future. Reconstruction quality is an unreliable judge of a user's intended action. |
| [Qwen 4 Vision and a solver](qwen4_drag_kinematics.md) gave 3.03–3.95 px mobile error without messages and 4.65–4.84 with messages on 288 further drags of 72 procedural mechanisms. The direct head gave 15.46–16.92. | Keep the simpler learned parameters plus explicit solver as a baseline. Training shared the test motion laws. Cached solver updates took 0.0565 ms median without vision or rendering. |
| The [two real clips](hy_rotation_response.md) supply relative motion. The [Studio cutouts](qwen4_drag_fields.md) have stipulated rigid edits. | Neither gives the true hinge or counterfactual reaction of the real wrist to a new pull. Keep these as qualitative transfer checks. |

The most decisive counterexample is a concealed latch. Locked and unlocked
versions can have identical visible pixels and the same initial gesture.
Any deterministic rule on those inputs gives the same answer. A stochastic
rule may express the uncertainty. It cannot observe the hidden selection.
Likewise two independently supported sheets can move together in the same
wind. Common motion alone does not identify a force-transmitting connection.

## A shared representation for the editor

Store material points attached to persistent objects, separate from their
current screen visibility and appearance. For each plausible scene state
retain a small collection of allowed local displacement fields, anchored
points, limits and possible contacts. The fields are shared across grips.
A user drag asks for a displacement of one material point. Its magnitude
in pixels supplies neither force in newtons nor a time interval.

For one hypothesis and a fixed set of contacts let B map coefficients a
to the displacement u of all points. A selector P interpolates the grip,
d is the requested offset, W weights the grip and R penalizes expensive
deformations. One local solve is

~~~text
minimize    ||W (P B a − d)||² + ||R a||²
subject to  A B a = 0,   gap + N B a >= 0
return      u = B a,   grip residual = d − P u
~~~

A encodes fixed points or couplings. N measures relative normal movement
of potential contacts. Use independent columns or a minimum-norm solve
when some modes have no penalty. A blocked grip can have nonzero residual.
Never satisfy it by silently stretching a rigid member. Switch contacts
as gaps close or open. Recompute the local directions over large rotations.
Separate alternative hypotheses before solving. Averaging a hinge and a
slide can invent an impossible path.

* A rigid plate permits translations and rotation. An anchor removes two
  freedoms. A rail removes transverse motion and rotation.
* A chain or an arm couples adjacent segments at shared points. Cloth
  needs local stretch and bend modes, pins and possible self-contact.
  A small global basis alone can miss a localized fold.
* A free block touching another can push it but cannot pull it back.
  For any fixed linear response J, J(−d) = −J(d). The touching blocks
  falsify a single linear response even for one scene. A tether that
  becomes taut has the opposite asymmetry.
* In the image plane, a rigid segment under an infinitesimal planar move
  obeys (x_i − x_j) · (u_i − u_j) = 0. Check this across several grips.
  Occlusion, perspective and out-of-plane rotation require a depth
  hypothesis. Reflections and shadows are consequences of rendering.
  They must not become mechanical links.

This gives a common interface for these cases. It leaves fracture, fluids,
unknown material laws and dynamics after release open. Persistent identity,
visibility, light and geometry drive the [latent renderer](latent_scene_graph.md).
Invalidate moved and uncovered regions and affected shadow receivers.
Keep source detail separate from generated detail. Preview a reversible
guess, allow switching the hypothesis and restore saved state on undo.

## Where learned physics could enter

[Generative Image Dynamics](https://arxiv.org/abs/2309.07906) learns
motion modes from oscillating scenes. The [Flow Poke Transformer](https://compvis.github.io/flow-poke-transformer/)
predicts multiple possible local motions under sparse movement cues.
[DailyArt](https://arxiv.org/abs/2604.07758) synthesizes an opened state
to expose possible joints. These suggest using imagined changes to form
hypotheses. None makes an imagined hidden part an observation.

[The Invisible Hand of Physics](https://arxiv.org/abs/2606.05328) reports
decodable plausibility in internal states along inverted video trajectories.
It uses a fitted probe and videos. [Force Prompting](https://arxiv.org/abs/2505.19386)
learns the control signal from simulated examples. Both leave open whether
our frozen checkpoint can predict a remote response from one still.
Compare an intervention on a noisy future with the earlier clean-state
query before deciding whether to train a small readout.

## Next falsifier, before fitting another network

1. **Validate the query.** Start with one still as clean context. Reuse the
   [segment boundary](../scripts/hy_nomas_scene_rank.py) but replace the
   encoded target with independent noise. Condition only a small future
   region on a displaced source patch derived from the click. Do this
   after encoding the source. A full edited frame could leak the answer
   through the encoder. This is an
   experimental intervention without a trained drag interface. Check zero,
   opposite and perpendicular requests with shared noise. Measure whether
   the grip follows and whether the camera stays put. If this fails, the
   intervention is inconclusive. Never provide the true remote future,
   its encoded latent or a hidden part label.
2. **Cross attachment and appearance.** Begin with two adjacent blocks,
   one pushing the other, a visible coupling, a gap, and a shared painted
   stripe with no coupling. Cross a changed coupling with unchanged paint
   and changed paint with unchanged coupling. Add opposite hidden states
   with identical pixels. Use at least two grips and both directions per
   scene. A change in response to a coupling at fixed appearance matters
   more than success on a typical-looking example.
3. **Predict withheld actions.** Use a subset of virtual probes to propose
   alternative modes for one scene. Freeze these before testing another
   grip and direction. Measure remote displacement and its sign outside the
   intervention footprint, anchor drift, interpenetration, length change,
   and spurious neighbor motion. Track background landmarks separately for
   camera motion. Report all failures, including missed grips. Test known
   sites first, then automatically found sites as a separate experiment.
4. **Try to break transfer.** Compare the same solver and correspondences
   using geometry alone, aligned appearance, Z, block-zero Q, full Q/K and
   conditional future probes. Include no-step and shuffled-context controls.
   Keep the old solver on its supported families. Compare coupled and
   uncoupled outcomes per scene, with uncertainty grouped by scene. Require
   a gain over the strongest applicable baseline on withheld actions under
   both appearance changes and new mechanisms, with no extra anchor or
   neighbor drift. Check a held-out folding mechanism and a pinned flexible
   strip. Count identical hidden cases separately for ambiguity handling.
   Time scene preparation, click, cached movement and redraw separately.

If a frozen future adds no transferable motion signal after the grip test
passes, retain the visual cues and fit a small predictor of constraints
against controlled interventions. High accuracy from a prescribed solver
alone cannot be credited to the generative model.

## Reproduce the retrospective control

Use the [two v37 panels](hy_decoy_joints.md#reproduce) with their original
image paths, encodings, maps, results and holdout scores. No weights are
loaded. The script checks image and capture signatures, disjoint panels
and all 96 previous Q/K scores in the three columns to 1e−12. An additional squared-distance calculation reproduced all
288 H, Q and K scores at block zero and across blocks within 8e−15.
The original maps came from the distilled HyNomas checkpoint bac719a8 at t = 0. Refresh
the panel after changing the weights, encoder, sites, scoring or fixtures.

~~~sh
export PYTHONPATH="$PWD/scripts"
python3 scripts/hy_decoy_ablation.py "$OUT" > ablation.json
python3 -m pytest -q -p no:cacheprovider spec/hy_decoy*_spec.py
~~~
