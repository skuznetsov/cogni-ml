# Isolated Coulomb tree on CogniGraph

Design boundary: optional standalone evaluator of the existing nonperiodic
direct Coulomb term only (nm, e, kJ/mol). No softening, cutoff, screening,
periodic images or changes to HarmonicWindow, Lennard-Jones or OBC2. A
literal exception replaces the pair charge product, including zero.

By default rebuild a Morton octree per frame, using fixed geometric cell centers
and signed moments through second order. At theta = 0 run full GPU
enumeration. At theta = 0.35, only approximate cells narrower than
theta times center distance, opening any cell containing the target or
one of its exceptions. Account for every other site once per target.
This approximates the numerical sum, not a different radial law. A directed
tree need not yield pairwise antisymmetric forces or the exact derivative
of the symmetrized approximate energy. No trajectory or default promotion.

Before measurement: require small-system agreement with an independent
Float64 all-pairs loop. On the mixed lattice require force relative L2
and absolute energy error divided by the sum of absolute pair energies
below 0.01 (direct: 0.00002). Check signed neutral cells with nonzero
dipole and quadrupole, distant exceptions, singularities, changed frames,
and nonzero accepted cells. Report actual errors, counts and wall/GPU
times separately on 7ST6, depth 5, theta 0.35 vs 0. Use synthetic signed
charges on all deposited sites: a computational load, not a parameterized
ribosome. No accuracy or speed guarantee for another input.

## Mutual mode: comparison contract

Opt in with `mutual: true`; keep the directed evaluator as the default and
theta zero as the independent direct path. At each level split both cells
unless the sum of widths is below theta times center separation and no
exception crosses the pair. Use the same Taylor polynomial in the relative offsets in both
directions: energy through degree three, force through degree two. Gather
cell fields on Metal rather than scattering floating-point atomics. No
subtraction of the mean force. The energy derivative holds at fixed cell
centers, membership and opening decisions. Even moving a box extremum
without changing membership can move the centers.

Before timing, require the existing mixed-lattice error limits, exact
coverage, and a nontrivial isolated cell pair with opposite group forces
(residual < 1e-6 of the sum of group norms). Check an energy derivative
without crossing a cell boundary, a distant exception, and a new frame.
Compare all three modes on the same 7ST6 sites and charges at depth 5,
theta 0.35, with ten timed samples per tree and five direct after warm-up.
Report net force relative to the sum of site force norms separately from
the error vs direct. Neither timing nor accuracy is a promotion gate.

The initial single-width opening rule failed on the first mixed lattice:
3.011% force error, reproduced by an independent Float64 pair polynomial
(GPU vs polynomial relative L2 2.1e-7). Unlike a point and a source cell,
the relative offset spans two cells. The sum-of-widths rule predicted
0.309% on the same lattice before the 7ST6 comparison. The numeric theta
is the same for both trees; the opening tests and work are not.

## Use and limits

Require `src/ml/physics/tree_coulomb`. Construct
`ML::Physics::TreeCoulomb.new(charges, theta: 0.35, depth: 5, exceptions: pairs)`
once for a fixed topology; call `evaluate(packed_xyz, profile_gpu: true)` for
each frame, then `close` in an ensure block. Use Float32 arrays and zero-based
`HarmonicWindow::PairException` endpoints; only the charge product is used.
Add `mutual: true` to the constructor for the cell-pair evaluator.
Theta is in [0, 0.5], depth in 2..6. Use molecular-scale inputs; absolute
coordinates above 1e6 nm and nonfinite results are rejected. This is not a
periodic or screened electrostatics solver.

The host validates the frame and bounds its cube. Metal bins and scatters
sites using SpatialIndex's block scans, reduces signed moments from leaves to
root, then traverses in Morton order. The directed walk evaluates singletons
exactly; both trees evaluate unresolved leaf pairs exactly. Atomic scatter
permits roundoff-level run-to-run variation.
The host reads site forces and half-sums the directed energies in Float64.
Storage is linear in sites and exceptions plus the dense tree (8^depth
leaves); a very crowded leaf can still require quadratic work.

### What is symmetric

For each accepted pair use center separation R and relative atom offset
u = a - b. Exchanging cells negates both vectors. With s = R·u/R² and
t = u·u/R² the energy polynomial, apart from the Coulomb prefactor, is
`(1 - s + (3s² - t + 3st - 5s³)/2)/|R|`. Its negative gradient in u is
odd under the exchange. The GPU gathers both orientations separately
without races, not a single atomic update of both cells. Float32 sums
need not cancel bit for bit.

Each occupied target cell stores the constant field and potential, six
linear and ten quadratic field coefficients. The reciprocal energy
half-sum replaces the missing pure source cubic by doubling the pure
target cubic. The independent Float64 test instead evaluates the scalar
polynomial and its gradient once per unordered pair. Near ranges cache
consecutive Morton ranks (up to 160 per occupied leaf, 40 MiB total cap);
overflow replays the full near walk. One SIMD group sums each site's
direct interactions. With exceptions, crossing checks can scan the smaller
cell's sites and their adjacency lists; the timings below exclude that cost.

## Mutual comparison on Apple M2 Max

Same pinned 7ST6 geometry, synthetic charges, no exceptions, depth 5,
theta 0.35 for both trees. One warm-up per mode; sequential directed,
direct, mutual. Times in ms, errors vs the same direct GPU result. Wall
includes tree rebuild, submission, waits and readback. GPU time sums
19 command intervals per evaluation. Accuracy and net force use the last
output per mode. Force units are kJ/(mol nm).

| mode | runs | wall median [p10, p90] | GPU median | force rel. L2 | energy rel. | norm of net force |
|---|---:|---:|---:|---:|---:|---:|
| directed | 10 | 137.27 [136.54, 137.87] | 129.52 | 0.09355% | 0.18907% | 1202.61 |
| direct | 5 | 436.07 [377.90, 478.64] | 428.89 | reference | reference | 0.05854 |
| mutual | 10 | 67.93 [65.42, 72.12] | 61.04 | 0.02343% | 0.00341% | 0.16726 |

All represented 21,898,524,342 directed contributions. Mutual evaluated
1,211,986,422 directly and used 504,804,939 site-to-cell contributions
from shared fields (not that many distinct cell translations). The net
force divided by the sum of site force norms was 2.64e-6 directed,
1.29e-10 direct and 3.68e-10 mutual. On 32 independent Float64 rows,
relative force L2 errors were 8.65e-4, 1.42e-7 and 1.92e-4 respectively.
A second timing observation with the same final kernels gave 146.23,
391.08 and 72.87 ms respectively. Compare modes within runs, not across
host loads. This is an isolated Coulomb benchmark, not a trajectory.

Action/reaction check: split at the bounding box x midpoint (86,234 and
61,748 sites). After timing, evaluate two extra charge masks per mode
keeping all coordinates and sites. Subtract each half's internal force
from its full force. The norm of the sum of the two cross forces divided
by the sum of their norms was **5.52e-3 directed, 3.19e-6 direct,
3.66e-6 mutual**. Subtracting separate Float32 runs also measures roundoff.
The stacked cross-force vectors still differed from direct by 1.49%
directed and 0.81% mutual in relative L2. Balance is not a guarantee of
collective-mode accuracy. On the isolated two-cell test with internal
pairs excluded, imbalance fell from 1.24e-3 to 3.74e-8. On the two mixed
lattice frames, mutual force error vs the Float64 pair polynomial was
below 1.8e-7; vs exact Coulomb it was below 0.00336.

## Moving-frame reuse: comparison contract

Only the positive-theta mutual solver may opt into a
positive displacement skin (nm). Freeze the build box, ranks, membership
and near/far lists, not the moments, fields, forces or energy. Pad each
cell width by twice the skin in the opening test. GPU displacement from
the last successful build, not from the last frame, must force a rebuild
at the skin; also rebuild on demand and after errors. A full cache must
fall back to traversal, never truncate a list. No change to the pair law,
exceptions, or the default evaluator.

Before timing, test a moving hit across a leaf face, cumulative drift,
forced refresh, singularity recovery, exceptions and reciprocal force.
Compare on the same 12 synthetic 7ST6 frames (0.0008 nm maximum motion per
frame, 0.005 nm skin, initial build and another at frame 7, zero-based).
Alternate warmed evaluation order and include all rebuilds in the total.
Report wall and GPU times, hit counts, force and energy errors vs fresh
mutual and direct, and action/reaction on a hit. A zero-hit run, missing
pairs, or stale moments disqualify reuse; do not infer MD speed or fidelity.

### Reuse on Apple M2 Max

Keep one solver per trajectory with `mutual: true, reuse_skin_nm: 0.005`.
Call `evaluate(xyz)` in order; `force_rebuild: true` resets the reference
on that call. The default skin is zero. Each frame still crosses the host
API. Metal decides whether to rebuild inside the first graph, without
an extra readback, using an inward-rounded squared displacement limit.
On a hit the leaf membership can differ from a newly binned frame. Each
offset component remains bounded by half the build width plus the skin.
Both cells use this expanded bound; exceptions still open both directions.

Private buffers retain Morton ranks, near ranges and far lists. Each far
word selects up to 16 nodes with a block index and a bit mask. The first
prototype stored contiguous runs; about 21% of populated target cells
needed a fresh walk and GPU time did not improve. Masks eliminated far
rewalks on this input. The cap is 512 words per target and 80 MiB for
far words overall. On hits, `replayed_cells` and `rewalked_cells` count
occupied target cells across levels 2 through depth, including cells with
no far partners. Neither counter measures the separate near-range overflow.
Both overflow paths are exercised by the Metal specs.

Two warmed runs, identical 147,982 sites, signed synthetic charges (seed
20261205) and synthetic per-site linear motion (seed 20261206), no
exceptions. As above, depth 5 and theta 0.35. Compare the ordinary rebuild
and reuse in alternating order, then force a rebuild with the same skin
as a control, then evaluate every pair directly on the GPU for each frame.
Each mode covered 21,898,524,342 directed interactions per frame. Reuse
rebuilt on frames 0 and 7 only, replaying 11,889 then 11,884 occupied cell
lists on the ten hits. Padding increases the initial direct count from
1,211,986,422 to 1,279,233,810; it does not change the Coulomb law.

| mode | wall total, ms (A / B) | GPU total, ms (A / B) | max force rel. L2 | max energy rel. | max net / sum of norms |
|---|---:|---:|---:|---:|---:|
| rebuild | 859.21 / 722.44 | 719.03 / 617.55 | 0.02346% | 0.03464% | 6.17e-10 |
| padded rebuild | 880.05 / 745.99 | 750.52 / 645.73 | 0.02175% | 0.03439% | 5.83e-10 |
| reuse | 693.80 / 598.79 | 583.78 / 500.21 | 0.02170% | 0.02189% | 6.62e-10 |
| direct | untimed | untimed | reference | reference | 3.13e-10 |

Errors are maxima across both runs vs the same-frame Float32 direct
result. Summing all 12 calls including both builds gives 1.24x / 1.21x
wall and 1.23x / 1.23x GPU vs ordinary rebuild. Relative to ordinary
rebuild, reuse differed by at most 0.01064% in forces and 0.01836% in
energy; vs padded rebuild, 0.00609% and 0.01668%. On rebuild frames the
two padded modes agreed to 1.1e-7 relative force L2. Do not attribute
the smaller worst-case error vs direct solely to caching.

On frame 1 the same two-group charge-mask test gave relative action/reaction
residuals of 2.40e-6 / 1.59e-6 (ordinary), 4.85e-6 / 3.62e-6 (padded),
4.01e-6 / 1.95e-6 (reuse), and 3.93e-6 (direct). The isolated two-cell
test gave 3.74e-8 with and without reuse. **Balance is not accuracy**:
the relative L2 error of the two group vectors vs direct increased from
about 0.723% to 0.798% with reuse (padded rebuild: 0.736%). This is one
partition and one hit, not a momentum-drift study or a complete MD step.
The force approximation may change discontinuously on rebuild. Measure
again for different motion, skin, geometry, charge topology or hardware.

## Resident dynamics: comparison contract

Opt in on a reciprocal solver with a positive skin. Use velocity Verlet
(half kick, drift, new force, half kick), Float32 nm, ps and Da, no
thermostat. A window starts with a fresh build, encodes all force batches
and integration into one Metal command buffer, and publishes the initial
and subsequent states only after the final wait. Recompute bounds, motion,
moments and validity on device. Reject the entire window on any failed
frame; never carry a window's cache into the next request. No other force
terms, softening, or changes to the stepwise API.

Before timing, check command and host access boundaries, intermediate
singularities, exceptions, per-frame forces against Float64 and a skin
crossing. On the same synthetic 7ST6 input as above, use 12 Da per site,
PCG64 seed 20261207 component velocities uniform in [-0.3,0.3] nm/ps,
skin 0.005 nm, depth 5, theta 0.35, three steps of 0.0001 ps (four force
evaluations). Warm both modes, alternate six timed pairs against stepwise
host Verlet using the same GPU tree, include initial builds and state
publication. Compare the last pair frame by frame against direct GPU
forces at the actual positions, measure endpoint state error, net force,
momentum drift and two-group action/reaction on the first hit. A shorter
wait count alone is not a speedup. This is not an all-term simulation.

### Resident results on Apple M2 Max

`TreeCoulomb#run_resident(x, v, masses, steps, dt_ps, profile_gpu: true)`
records the graphs on the host before submission. The device advances
the state and keeps the trace; host copies and Float64 energy reductions
occur only after completion. Trace storage is 40 bytes/site/frame
(22.58 MiB here), capped at 256 MiB and 256 steps. These limits do not
guarantee that a command will fit the device execution time limit.

Two runs of the same release benchmark on 147,982 sites, six alternating
pairs each. Times are medians in ms for the entire three-step window.
GPU time sums command intervals, not isolated kernel time.

| Run | Host wall / GPU | Resident wall / GPU | Median paired wall ratio | Resident faster |
|---|---:|---:|---:|---:|
| 1 | 978.59 / 945.18 | 895.57 / 892.16 | 1.101x | 4/6 |
| 2 | 1159.40 / 1118.78 | 894.58 / 890.42 | 1.283x | 6/6 |

Each window used one build and three hits (35,667 cell replays, no
rewalks). Synchronous waits fell from 76 to one. The median of all 12
paired ratios was 1.199x (range 0.883–1.548x). GPU utilization outside
the benchmark was 95–99%; this does not establish idle-device throughput.

Across the two final pairs, endpoint component RMS differences were at
most 2.87e-9 nm and 8.24e-9 nm/ps. Relative force L2 differences between
integrators never exceeded 1.58e-7. Against direct Float32 at each
path's own coordinates, both modes stayed below 0.02171% in force L2
and 0.00762% in net energy. For 32 evenly spaced final-frame targets
against all sources in Float64, relative force L2 was below 1.93e-4
for the tree and 1.15e-7 for direct.

Resident net force divided by the sum of force norms stayed below
3.61e-10; momentum drift divided by the initial sum of momentum norms
was below 2.12e-10. First-hit two-group action/reaction residuals were
3.13e-6 / 1.80e-6 (resident), 2.21e-6 / 9.73e-6 (host), and 2.71e-6
(direct). The two group force vectors still differed from direct by
about 0.81% in relative L2. This tests aggregate balance, not exact
pairwise cancellation. The 0.3 fs synthetic window does not establish
long-time stability or ribosome dynamics.

### Stage profile on Apple M2 Max

Same resident comparison input and potential (production revision `36dbea88`).
The standalone profiler attaches [Metal stage timestamps](https://developer.apple.com/documentation/metal/sampling-gpu-data-into-counter-sample-buffers)
to one compute pass per dispatch and [calibrates the clock](https://developer.apple.com/documentation/metal/converting-gpu-timestamps-into-cpu-time)
across the command. It changes pass boundaries, not shader code, launch
sizes or the single submission/wait. It reads the lists separately **after**
timing. Compare against the original encoder in-process, not against the
earlier busy-device measurements.

Two processes, each with one warm-up of each mode and six alternating
pairs. Ten pre-run utilization readings per process were 0–1%; the first
post-run reading was 97% both times, then 0–1%. No exclusive GPU claim.
Medians over 12 windows of four force evaluations, with one build and
three hits. GPU: 167.40 ms plain, 167.96 ms sampled (median paired
overhead 0.41%). Stage coverage 99.55%. Maximum sampled vs plain
relative L2 differences across all frames: positions 1.46e-10, velocities
4.56e-8, forces 1.57e-7; relative energy difference at most 2.05e-6.
These are instrumentation checks, not errors vs direct summation.

| Dispatch group | GPU ms/window | Share of sampled GPU |
|---|---:|---:|
| `tc_mutual`: direct near pairs, reduction and field evaluation | 127.98 | 76.24% |
| `tc_cell_fields`: tree walk/list construction or replay, plus translations | 33.68 | 20.04% |
| `tc_window_bounds` | 4.79 | 2.86% |
| `tc_moments`: six levels per frame | 0.30 | 0.18% |
| Motion check, reference and spatial index | 0.22 | 0.13% |
| `tc_window_advance` | 0.10 | 0.06% |

Independent medians need not add. Fields took 18.84 ms on the initial
build vs 5.00 ms per hit. The median within-window build minus mean hit
was 13.88 ms: an incremental cost **including** list writes instead of
replay, not a pure traversal timer. Level 5 accounted for 23,492,758 of
25,155,480 directed cell translations on the final frame. No far or near
overflow rewalks; the largest near list had 150 of 160 ranges.

The final frame in each run had 1,279,233,810 directed direct interactions
out of 21,898,524,342 represented. Their share of SIMD slots rounded up
per range was 85.32% (a loop-packing estimate, not hardware occupancy).
Across 18 full 8,192-target batches, Pearson r between direct pair count
and median `tc_mutual` duration was 0.996 in both runs. Exclude the last
526 targets from that correlation. First experiment to try: stage sources
in Morton order for coalesced reads, retaining the same ranges, exceptions
and accumulation order. Measure packing cost and the whole window before
claiming a gain. Recheck on other geometries and hardware.

### Morton near-field comparison on Apple M2 Max

Use `mutual: true, near_mode: :morton_grouped` to opt in. The default
`:baseline` keeps the original gathers. The packed modes refresh
a private 16-byte (position, charge) record per site in Morton rank order
**every frame**, including list hits. Results and exception lookups use
original site IDs. The opening rule, moments, near spans, per-lane order,
pair law and integrator are unchanged. Mixed/partial groups, overflow
rewalks and short tails use direct packed reads, never a partial barrier.

7ST6, 147,982 sites, synthetic charges and velocities as above. Two release
processes, one warm-up per mode per process, then all 24 permutations of
the four modes in each. Each window starts from the same state, with four
force evaluations (one build, three hits), one command buffer and one wait.
Times are whole-window medians including packing, not isolated kernel
times. Speed is the median paired baseline/mode GPU time ratio. Pre-run
GPU utilization was 0–4%; other GPU clients were present, not exclusive.

| Near mode | GPU ms | Wall ms | Speed | Force rel. L2 | Energy rel. | Net force ratio |
|---|---:|---:|---:|---:|---:|---:|
| `:baseline` | 168.23 | 171.35 | 1.000x | 2.170e-4 | 6.617e-5 | 4.74e-10 |
| `:morton`, one target | 145.95 | 148.89 | 1.152x | 2.170e-4 | 6.599e-5 | 4.40e-10 |
| `:morton_grouped`, four targets | 136.40 | 139.52 | 1.233x | 2.170e-4 | 6.582e-5 | 4.26e-10 |
| `:threadgroup`, four targets + tiles | 141.11 | 144.24 | 1.192x | 2.170e-4 | 6.555e-5 | 5.74e-10 |

Both four-target variants use the same pipeline, 128 threads and 2 KiB
of threadgroup memory. Explicitly staging 128-source tiles with two
barriers per tile lost to grouped loads in 48/48 comparisons (+3.45%
by median times). Only 51.27% of source slots were eligible for staging
on the final frame (geometry estimate before skipping self, not measured
memory traffic). The benchmark does not isolate barrier cost from caching.

All timed frames passed the 1e-5 comparison with the original tree;
maximum relative differences were 1.77e-7 for forces and 2.46e-6 for
energy. Table accuracy columns use the last window of each process:
worst final-frame errors vs full Float32 enumeration at each mode's own
positions, and maximum norm of total force divided by the sum of site
force norms over all four frames. All final lists matched in work:
1,279,233,810 near pairs of 21,898,524,342 directed interactions, no overflow.

A separate first-hit check split the sites at the initial x midrange
and subtracted masked within-group forces. The normalized action/reaction
residual for grouped loads was 3.17e-6 and 6.39e-6 (baseline 4.73e-6 and
4.06e-6; staged 4.52e-6 and 8.17e-6). The grouped cross-force vectors
differed from direct by 0.807% relative L2. Masked sums have their own
roundoff; this checks aggregate balance, not exact pairwise equality.
Research only: no default change or extrapolation to a full force field.
Run tag: `7st6-tree-packing-5e1f444b-20261223T0043Z`.

### Target width and batched near spans on Apple M2 Max

For positive-opening mutual trees, `:morton_grouped` and `:morton_short`
accept `group_targets: 2`, `4` (implicit), `8` or `16`. Each target
uses one SIMD group. The short-list path loads up to 32 cached range
descriptors together, then broadcasts them in order; it skips the
exception search only for targets with no exceptions. It handles long
spans too. Overflow or target-specific exceptions retain the original
path. No change to the pair law, opening, lane accumulation order or
runtime default. The experiment measures both optimizations together.

Same 7ST6 synthetic setup, no exceptions, depth 5, theta 0.35, skin
0.005 nm. Each of two release processes warmed all eight variants once,
then ran two balanced eight-order Williams squares (32 samples per
variant overall). Pre-run GPU utilization was 0–2%, not exclusive.
Whole-window medians in ms include packing, one build and three hits.
Speed is the median paired GPU ratio within each width.

| Targets | Grouped GPU | Short GPU | Grouped wall | Short wall | Speed |
|---:|---:|---:|---:|---:|---:|
| 2 | 136.33 | 106.59 | 139.54 | 109.98 | 1.279x |
| 4 | 136.09 | 107.03 | 139.46 | 110.56 | 1.271x |
| 8 | 136.38 | 107.70 | 139.62 | 111.38 | 1.266x |
| 16 | 139.07 | 109.94 | 142.57 | 113.33 | 1.265x |

The short path won all 128 matched pairs. Two targets beat four in
32/32 short-path comparisons but saved only 0.44 ms by medians.
Launches were checked for every batch (64–512 threads, 1–8 KiB scratch).
The report's `launches` records actual first-batch settings;
`matched_final_work.group_targets` is the fixed four-target tile estimate
from the previous experiment. Of 874,169 cached ranges, 57.07% had at
most 32 sources (10.04% of source slots including self). The 13,659,546
target-range visits fit in 500,676 descriptor batches, not a measurement
of memory traffic. Final work and coverage matched, with zero overflow.

Across all timed windows vs grouped four, maximum relative differences
were 1.58e-7 or less for forces and 2.46e-6 or less for energy. Using
the same last-window checks as above, worst final errors across modes
vs direct were 2.171e-4 (relative force L2) and 6.65e-5 (relative energy).
Peak normalized net force was 5.71e-10 or less. At two targets the short
path's two cross-group residuals were 4.55e-6 and 4.63e-6, vs 5.07e-6
and 3.15e-6 for grouped four. Cross-force vector error remained about
0.807% vs direct; small net force does not imply exact pairwise symmetry.
Research only: performance with many exceptions or other geometries
is unmeasured. Run tag: `7st6-tree-span-sweep-50695d57-20261223T0053Z`.

### SIMD near-list fusion: measurement contract

Compare the two-target `:morton_short` control with a rank-filtered
control and `:morton_fused` (the same filter plus filling SIMD packets
across disjoint spans). Keep the same resident window and 7ST6 synthetic
inputs as above. Test both the empty exception set and zero products on
declared direct bonds. All paths within a panel must use the same pair
list, including direct enumeration and masked group checks. No change to
the potential, opening test, cache policy or default. Reject any skipped
coverage, singularity or exception mismatch, or relative drift above
1e-5 vs short on any timed frame. Compare whole windows at matched
width, final direct and Float64 row errors, total and two-group balance.
A smaller padding estimate alone is not evidence of faster execution.

Use `mutual: true, near_mode: :morton_fused, group_targets: 2` to opt in.
One SIMD group still owns a single target. Low lanes keep pending Morton
ranks across span boundaries; each new span fills the packet before
starting another. Only the last partial packet needs padding. Gaps between
spans are never visited. This changes lane summation order, not the pair
law. `:morton_ranked` is the unmerged control. Both translate up to four
zero-product partners to current Morton ranks once per target, specialize
away the filter for empty sets and use the original walk on overflow,
larger sets or nonzero overrides.

Run the release packing benchmark via
`python3 -B scripts/bench_physics_tree_packing.py <7ST6.cif.gz> --binary <binary> --fusion`
with and without `--bonded`. Gemmi site order is checked against Float32
coordinates in nm. The bonded panel sets the Coulomb product to zero on
160,968 unique direct pairs from observed component bonds, 10,474 standard
polymer links and one explicit covalent link. All sites have 1–4 partners;
this is not a complete force-field topology, 1–3 or scaled 1–4 treatment.
These two panels test different exception rosters, not two potentials
within a timing comparison.

### SIMD fusion results on Apple M2 Max

Two release processes per panel, each warming the three modes once and
running every order twice. GPU medians (ms) include the full three-step
window. Ratios are medians of paired GPU times; wins compare with short.
Pre-run device utilization was 0–9%; other GPU clients were active.
The always-filtering pilot lost without exceptions (110.49 vs 106.75 ms);
it is separate from these measurements of the specialized kernel.

| Direct exclusions | Short | Ranked | Fused | Short/fused | Ranked/fused | Fused wins |
|---|---:|---:|---:|---:|---:|---:|
| None | 106.33 | 110.91 | 105.63 | 1.007x | 1.050x | 23/24 |
| 160,968 | 723.13 | 663.14 | 661.08 | 1.096x | 1.004x | 24/24 |

Fused wall medians: 108.97 and 667.13 ms. With exclusions, the ranked
control already gets 1.091x vs short. Fusion beat ranked only 15/24 times
there, too small a margin to count on independently. Identical final
work, all targets eligible: 1,499,262,592 padded lane slots become
1,281,666,176 (−14.51%, modeled, not a traffic counter). The cost of
checking for exceptions between cells is outside this optimization.

All 576 timed frames passed the short comparison (maximum relative force
L2 1.78e-7, energy 2.08e-6, rounded up). As above, direct checks use each
mode's own final positions in the last window per process. Full Float32
enumeration agreed with 32 independent Float64 rows within 1.27e-7
relative force L2. Worst fused results over both processes:

| Direct exclusions | Force rel. L2 | Energy rel. | Net force ratio | Cross-group residual | Cross-force rel. L2 |
|---|---:|---:|---:|---:|---:|
| None | 2.170e-4 | 6.576e-5 | 4.25e-10 | 5.79e-6 | 0.808% |
| 160,968 | 3.828e-4 | 2.612e-5 | 7.27e-10 | 4.12e-6 | 0.952% |

Net ratios cover four retained frames per process; the masked first-hit
test measures aggregate action/reaction, not exact pairwise symmetry.
Research only: one geometry and device, no full force-field speed claim.
Run tag: `7st6-tree-fusion-c8286944-20261223T0111Z`.

## Cross-cell exception lookup

Compare fused2 rank scans with an opt-in GPU exception-cell index on the
same pinned 7ST6 synthetic Coulomb window above (depth 5, theta 0.35,
skin 0.005 nm, one build and three hits). Profile the cell-field dispatches
with and without 160,968 direct exclusions, then with the indexed lookup
under the same exclusions. Include index construction and hit costs.
Pass times are not individual function timers. Use two release processes
per roster, 12 AB/BA pairs per process, no stage counters in timed comparisons.
Reject mismatched work or relative differences above 1e-5 in any timed
frame. Compare final full direct and 32 Float64 rows, net force and masked
intergroup action/reaction as above. Keep the opening rule, potential and
defaults unchanged. Run tag: `7st6-tree-index-a76fa21e-20261223T0123Z`.

### Exception index results on Apple M2 Max

`index_exceptions: true` is opt-in for positive-opening mutual trees.
On a tree build, one SIMD group per node maps the symmetric exception
roster to same-level Morton partners passing the identical geometric far
test. The row holds four distinct IDs; a fifth selects the exact old
`tc_crosses` scan, never a truncated set. Both zero and nonzero replacements
force opening. The private index (599,184 bytes at depth 5) follows the
tree's rebuild flag, including skin misses. Cached far lists normally
bypass the lookup; overflow walks still use it. An empty roster skips the
dispatch. Disable the flag to restore rank scans.

Use the release profiler with `--crosses`, then `--crosses --bonded`,
then `--crosses --bonded --index`. Six counter windows per profile:
the build-frame cell-field median went from 18.90 ms without exclusions
to 564.12 ms with exclusions (202.36 and 325.33 ms at levels 4 and 5).
With the same exclusions, indexed fields took 21.40 ms; building the
index took 0.89 ms. The median combined pass was 22.29 ms (25.3x).
The hit-frame index dispatch returned early in 0.077 ms; cell fields took
4.90 vs 5.01 ms. This isolates the cost of checking crossings by changing
the lookup, not by timing the inlined function. Near work still took
72.10 ms per indexed window, 62% of sampled GPU time.

Run the release packing benchmark with `--index`, with and without
`--bonded`. Both paths use `:morton_fused` with two targets. Uninstrumented
medians in ms per complete window; speed is the median paired GPU ratio.

| Direct exclusions | Scan GPU | Index GPU | Scan wall | Index wall | Speed | Index wins |
|---|---:|---:|---:|---:|---:|---:|
| None | 106.21 | 106.18 | 109.32 | 109.39 | 1.000x | 13/24 |
| 160,968 | 658.34 | 114.71 | 662.32 | 118.61 | 5.741x | 24/24 |

All 96 windows (384 frames) passed the matched comparisons. With
exclusions, maximum relative force L2 and energy differences against
scan were 1.04e-7 and 8.02e-7. Final work matched, with 35,667 cell
replays and no rewalks per window. Worst retained checks with exclusions:

| Lookup | Force rel. L2 vs direct | Energy rel. vs direct | Net force ratio | Cross-group residual | Cross-force rel. L2 |
|---|---:|---:|---:|---:|---:|
| Scan | 3.828e-4 | 2.588e-5 | 7.50e-10 | 5.99e-6 | 0.952% |
| Index | 3.828e-4 | 2.609e-5 | 6.41e-10 | 4.09e-6 | 0.952% |

Direct checks use each retained final state; Float32 direct vs 32
Float64 rows was within 1.27e-7 relative force L2. Net covers retained
frames; masked first-hit residuals test aggregate, not bit-exact pairwise
action/reaction. Research only: one device, synthetic Coulomb on one
geometry, other GPU clients present. Larger exception fan-out can fall
back to scans; longer reuse intervals amortize the original rebuild cost.

## Single-evaluation near pairs

Run tag: `7st6-tree-symmetric-61823f14-20261223T0141Z`. Compare opt-in
`:symmetric` against indexed fused2 on the identical synthetic 7ST6
four-frame window above, with and without the 160,968 exclusions. Keep
the opening rule, reuse, exception products, far field and Coulomb law.
Use two release processes per roster, 12 AB/BA pairs per process. Include
initialization, shared updates and reduction in the resident GPU and wall
times; profile dispatches separately on the bonded workload. Require
equal directed work, one owner and one reaction per unordered near pair,
and <=1e-5 matched relative deltas on every timed frame. Compare retained
final states with direct and 32 Float64 rows; check net force and masked
cross-group action/reaction. No default change or physical charge claim.

The lower Morton rank owns the pair, including across the 8,192-target
batch boundary. SIMD tiles reduce rows locally and deposit opposite column
forces and the same pair energy via striped Float32 atomics. Keep the
existing half-sum for energy. Clear once per frame and publish after all
19 batches, with 8 float4 stripes and one uint4 tally per site (21,309,408
extra bytes). The resident window still has one command and one host wait;
this is not the standalone batch API. Atomic addition order is not fixed.

Apple M2 Max, 147,982 sites. Use the release packing benchmark with
`--symmetric`, then add `--bonded`. Uninstrumented medians in ms per
window, including all synchronization; wall also includes host work.

| Exclusions | Indexed2 GPU | Symmetric GPU | Indexed2 wall | Symmetric wall | Symmetric wins |
|---|---:|---:|---:|---:|---:|
| None | 106.34 | 166.91 | 109.38 | 170.56 | 0/24 |
| 160,968 | 114.89 | 208.77 | 118.05 | 212.28 | 0/24 |

All 192 matched frame comparisons passed; maximum relative force L2
and energy deltas were 1.66e-7 and 2.94e-6. Each retained final frame
counted 639,616,905 unordered near visits and as many reactions versus
1,279,233,810 directed visits (including zero replacements). Worst retained
errors below; direct vs 32 Float64 rows stayed within 1.27e-7 force L2.

| Exclusions / mode | Force rel. L2 vs direct | Energy rel. vs direct | Net force ratio | Cross-group residual |
|---|---:|---:|---:|---:|
| None / indexed2 | 2.170e-4 | 6.497e-5 | 5.00e-10 | 8.45e-6 |
| None / symmetric | 2.170e-4 | 6.746e-5 | 5.38e-10 | 9.23e-6 |
| Bonded / indexed2 | 3.828e-4 | 2.586e-5 | 6.06e-10 | 3.29e-6 |
| Bonded / symmetric | 3.828e-4 | 2.606e-5 | 5.97e-10 | 3.94e-6 |

The masked first-hit probe tests aggregate action/reaction, not bitwise
conservation. No consistent improvement in Newton balance. Profile with
`--crosses --index --bonded` with and without `--symmetric`. In six
sampled windows per mode the near kernels took 72.05 vs 163.48 ms.
The clear took 0.191 ms (0.047 ms overlapping other work) and the
reduction 1.959 ms. Coverage uses interval union, not the sum of concurrent
stages. The near time includes atomic updates, counters, load imbalance
and generic exception scans instead of fused2's short exclusion fast
path. It does not isolate the cost of atomics.

Exploratory hybrid screen: on separate profiles with and without bonds,
divide indexed2 median batch time by directed visits. For each symmetric
owner batch, price each pair at its own directed rate plus the **highest**
directed rate of any same-or-later batch, ignoring clear, finalization
and routing. Even this favorable linear estimate gave no winning batch
(best symmetric/cost ratio 1.37 bonded, 1.12 without exclusions, 19 batches
each). This does not time a hybrid or rule out individual dense tiles.
A mixed scheme must choose one policy for both endpoints of a cell pair.
Research only: single geometry/device with other GPU clients present.
The run directory contains `results.tsv`, `report.json`, `profiles.json`
and `verify.py`; rerun the checker from the repository root with the
run directory argument. Recheck after layout, kernel or device changes.

## Hybrid leaf-pair contract

Run tag: `7st6-tree-hybrid-c7f92c04-20261223T0206Z`. Fix the routing before timing:
if both complete Morton leaves contain 16 to 32 sites inclusive, compute
the unordered near pair once, reducing reactions in threadgroup memory.
This covers at least half a SIMD row without spilling into another tile.
Use directed evaluation otherwise. Never use batch-truncated occupancies.
Do not change the potential, far field, exception products or defaults.

Compare indexed2, symmetric and hybrid on the same synthetic 7ST6
four-frame resident window (depth 5, theta 0.35, skin 0.005 nm), with
and without bonded exclusions. Two release processes per roster, each
running all six orders twice. Include routing, barriers and publication.
Require matched work, both routes active, correct reciprocal counts and
relative deltas <=1e-5 on every timed frame. Check retained final forces
and energy against direct, 32 Float64 rows, net force and cross-group
balance. This is a single-device research comparison.

### Hybrid results on Apple M2 Max

Use `near_mode: :hybrid` with positive mutual opening. A four-SIMD
threadgroup reduces the opposite forces through 2 KiB of local memory
before striped atomic publication. Directed work has its own stripe.
The per-site scratch including the routing flag is 148 bytes. Run the
release packing benchmark with `--hybrid`, then add `--bonded`.
Medians below are GPU / wall ms per window (24 samples per cell, one
build and three hits, one command and wait, 147,982 synthetic charges).

| Exclusions | Indexed2 | Symmetric | Hybrid | Hybrid GPU wins vs indexed2 |
|---|---:|---:|---:|---:|
| None | 106.21 / 109.85 | 166.48 / 170.00 | 251.48 / 255.17 | 0/24 |
| 160,968 | 114.77 / 118.32 | 208.12 / 211.79 | 283.65 / 287.25 | 0/24 |

On each retained final frame, 338,526,073 dense owners had exactly as
many reactions, plus 602,181,664 directed visits. This saves 26.46% of
1,279,233,810 near evaluations, counting zero replacements. All timed
frame deltas were below 2.44e-6. Worst retained errors and residuals:

| Exclusions / mode | Force rel. L2 vs direct | Energy rel. vs direct | Net force ratio | Cross-group residual |
|---|---:|---:|---:|---:|
| None / indexed2 | 2.170e-4 | 6.667e-5 | 3.85e-10 | 5.22e-6 |
| None / symmetric | 2.170e-4 | 6.664e-5 | 5.53e-10 | 6.22e-6 |
| None / hybrid | 2.170e-4 | 6.647e-5 | 4.45e-10 | 5.96e-6 |
| Bonded / indexed2 | 3.828e-4 | 2.601e-5 | 7.09e-10 | 4.65e-6 |
| Bonded / symmetric | 3.828e-4 | 2.576e-5 | 7.29e-10 | 4.94e-6 |
| Bonded / hybrid | 3.828e-4 | 2.563e-5 | 8.58e-10 | 5.04e-6 |

Net force is normalized by summed force norms. First-hit masked group
forces balance, but their combined vector error vs direct reaches 0.952%
for hybrid. This is not exact conservation or a Newton improvement.
Hybrid vs 32 Float64 rows stayed below 3.91e-4 relative force L2.

Separate profiler, `--crosses --index --hybrid` with and without
`--bonded`, six sampled windows each: median dense / directed times
118.10 / 89.29 ms without exclusions and 145.77 / 90.15 ms with them.
Classification and final reduction took about 0.20 and 1.95 ms. The
dense dispatch alone exceeded the full indexed2 window. Both passes
scan near ranges; these timings do not isolate barriers or atomics.
Keep this split opt-in, not a speedup. GPU access was not exclusive.
From the repository root run `python3 RUN/verify.py RUN` against the
tagged report, TSV, profiles and benchmark build. Recheck on other
devices, workloads or kernel changes.

## Reusable near-pair queues

Run tag: `7st6-tree-queued-57eb9086-20261223T0219Z`. Test opt-in `:queued` against
`:hybrid` and indexed2 on the same four-frame synthetic 7ST6 window,
with and without bonded exclusions. Keep the hybrid 16..32 occupancy
rule, potential, exception products, opening and skin unchanged. Build
disjoint directed spans and dense upper-triangle tile queues on device
when the tree is rebuilt. Reuse only the work description, never forces.
Sparse targets already have directed spans. Overflow must use the complete
original traversal. No host scheduling between frames or default change.

Use the same two release processes per roster and six orders twice per
process. Count construction, replay, synchronization and reduction in
GPU and wall time. Require one build and three hits, actual queue use,
unchanged reciprocal work and <=1e-5 relative frame deltas. Compare
retained final forces and energy vs direct, 32 independent Float64 rows,
net force and first-hit masked group balance. Reject a speedup claim if
the full window loses, regardless of reduced routing work.

Use `near_mode: :queued` with positive mutual opening. The first graph
checks the same GPU rebuild flag as the Morton partition. On a miss,
each dense target leaf counts its runs and tiles, reserves an exact slice
of a shared arena and emits the two lists in Morton order. Each 16-byte
header indexes an offset, directed run count and dense tile count. An
8-byte entry is a half-open interval of source ranks. The directed pass
can now pack sparse sources without filtering out dense sites. The dense
pass reads whole tiles without splitting merged ranges. Neither pass
caches positions, moments, charges or force contributions in the queues.

The arena reserves at most 32 entries per site, capped at 64 MiB.
An overfull near list or failed reservation leaves a sentinel, not a
partial list. Both passes then use the existing hybrid route for that
target leaf. No CPU readback is needed to choose or size dispatches.
The Metal specs exercise both overflow paths, including an 8,704-site
case with mixed cached/fallback work across the 8,192-rank batch boundary.

### Queue results on Apple M2 Max

Release packing benchmark with `--queued`, repeated with `--bonded`.
147,982 synthetic charges on 7ST6 coordinates, depth 5, theta 0.35,
0.005 nm skin, three 0.0001 ps advances. Each window used one command
buffer, one wait, one build and three hits. Medians are GPU / wall ms
per four-frame window, 24 samples per cell (144 windows overall).

| Exclusions | Indexed2 | Hybrid | Queued | Queued GPU wins vs hybrid / indexed2 |
|---|---:|---:|---:|---:|
| None | 106.23 / 109.74 | 251.55 / 255.54 | 206.39 / 209.97 | 24/24 / 0/24 |
| 160,968 | 114.71 / 118.31 | 283.60 / 287.56 | 236.80 / 240.44 | 24/24 / 0/24 |

All 4,593 dense leaves fit: 676,665 directed runs and 645,877 dense
tiles (10.09 MiB used of 36.13 MiB reserved, plus 0.50 MiB headers).
No fallback. Retained final frames matched hybrid: 338,526,073 dense
owners and as many reactions, plus 602,181,664 directed visits. All
timed relative frame deltas vs indexed2 were below 2.10e-6. Worst
retained errors and residuals on this run:

| Exclusions / mode | Force rel. L2 vs direct | Energy rel. vs direct | Net force ratio | Cross-group residual |
|---|---:|---:|---:|---:|
| None / indexed2 | 2.170e-4 | 6.625e-5 | 5.99e-10 | 5.07e-6 |
| None / hybrid | 2.170e-4 | 6.479e-5 | 4.23e-10 | 5.77e-6 |
| None / queued | 2.170e-4 | 6.553e-5 | 5.50e-10 | 7.52e-6 |
| Bonded / indexed2 | 3.828e-4 | 2.585e-5 | 6.98e-10 | 3.40e-6 |
| Bonded / hybrid | 3.828e-4 | 2.574e-5 | 7.78e-10 | 4.06e-6 |
| Bonded / queued | 3.828e-4 | 2.589e-5 | 7.57e-10 | 2.61e-6 |

Net force ratio is the norm of summed forces divided by summed norms.
The same ratio for the two masked group forces at the first hit is
small but not zero. Their combined vector error vs direct reached
0.952% for queued. Queued force error vs 32 Float64 rows stayed below
3.91e-4. No claim of exact conservation or improved accuracy.

Separate `--crosses --index --queued` profiles (six sampled windows
per roster): the queue builder took 5.27 / 5.29 ms on rebuild and
0.0038 ms on hits (guarded dispatch only). Dense / directed passes
took 115.86 / 44.54 ms per window without exclusions and 141.76 /
45.77 ms with them. The dense pass alone still exceeded the full
indexed2 time. Queuing cut hybrid GPU time by 18.0% / 16.5% but took
1.94x / 2.06x the indexed2 time. Keep it opt-in, research only.
GPU access was not exclusive. Recheck on new devices or workloads;
run `python3 RUN/verify.py RUN` from the repository root with the
tagged report, TSV, profiles and original benchmark build.

## Directed dense queues

Run tag: `7st6-tree-queued-simd-5da72154-20261223T0318Z`. Test opt-in
`:queued_simd` against `:queued` and indexed2 on the same 7ST6
four-frame workload above, with and without the 160,968 replacements.
Keep the radial law, tree, exceptions, 16..32 routing, overflow fallback
and sparse pass fixed. Queue both orientations of distinct dense leaves
and each self tile once. Each SIMD lane owns a target, sums in registers
and reads source lanes by broadcast. No opposite-force deposit.

Require all expected dense visits, no incoming deposits, matching sparse
counts, one build plus three hits, frame deltas <=1e-5 vs indexed2 and
no missing or double-counted pairs on fallback. Time the entire window
in two release processes per roster, all six orders twice each. Compare
retained final forces and energy vs direct, 32 independent Float64 rows,
net force and masked cross-group residuals. No default change; a faster
dense kernel alone does not establish an end-to-end speedup.

### Directed queue results on Apple M2 Max

Use `--queued-simd` on the release packing benchmark, with and without
`--bonded`. Median GPU / wall ms per four-frame window (24 samples per
cell, 144 windows; one command buffer, one wait, one build, three hits):

| Exclusions | Indexed2 | Symmetric queue | Directed SIMD queue |
|---|---:|---:|---:|
| None | 106.22 / 109.76 | 206.42 / 210.18 | 262.78 / 266.59 |
| 160,968 | 114.74 / 118.42 | 237.12 / 241.17 | 268.11 / 272.01 |

All 4,593 dense leaves fit without fallback in both modes. Directed
queues kept 676,665 sparse runs but grew from 645,877 to 1,287,161 dense
tiles (twice the tiles minus the diagonal). Total entries used 14.98
instead of 10.09 MiB in the same arena. Each retained final frame had
602,181,664 sparse visits and 677,052,146 dense visits instead of
338,526,073 dense evaluations plus reactions. The CPU reconstructed
expected directed counts for each target from the unsplit near ranges.

Worst retained errors (same-position final direct comparison; net ratio
over retained frames; masked group ratio on the first hit):

| Exclusions / mode | Force rel. L2 | Energy rel. | Net force ratio | Cross-group residual |
|---|---:|---:|---:|---:|
| None / indexed2 | 2.170e-4 | 6.625e-5 | 5.50e-10 | 3.08e-6 |
| None / queued | 2.170e-4 | 6.544e-5 | 5.28e-10 | 9.40e-6 |
| None / queued_simd | 2.170e-4 | 6.570e-5 | 5.25e-10 | 6.41e-6 |
| Bonded / indexed2 | 3.828e-4 | 2.587e-5 | 6.29e-10 | 4.01e-6 |
| Bonded / queued | 3.828e-4 | 2.551e-5 | 7.98e-10 | 3.71e-6 |
| Bonded / queued_simd | 3.828e-4 | 2.606e-5 | 7.02e-10 | 3.58e-6 |

All timed frame deltas vs indexed2 were below 3.39e-6. For directed
queues, force error vs 32 Float64 rows stayed below 3.91e-4; masked
group vector error vs direct reached 0.952%. These are aggregate
action/reaction checks, not a guarantee of exact pairwise cancellation.

Separate profiles (`--crosses --index` plus `--queued` or `--queued-simd`,
six sampled windows per combination) locate the loss in the dense pass.
GPU ms per four frames, except the last two columns in ms per frame:

| Exclusions / mode | Dense | Sparse | Queue build | Queue hit |
|---|---:|---:|---:|---:|
| None / queued | 115.78 | 44.64 | 5.27 | 0.0039 |
| None / queued_simd | 170.88 | 44.67 | 5.31 | 0.0038 |
| Bonded / queued | 142.12 | 45.75 | 5.26 | 0.0039 |
| Bonded / queued_simd | 170.60 | 45.78 | 5.31 | 0.0040 |

One 32-lane group per dense target leaf removes the 2 KiB threadgroup
reduction but serializes the source loop per target and visits both
directions. This comparison does not isolate those effects. Directed
queues lost all 48 paired windows to both alternatives, taking 27.3%
and 13.1% more GPU time than symmetric queues and 2.47x and 2.34x
the indexed2 time. Research only. The GPU was not exclusive. Recheck
for other devices, partitions or workloads. Replay the evidence checks
with `python3 RUN/verify.py RUN` as above.

## Independent SIMD groups per dense leaf

Run tag: `7st6-tree-simd-split-71466fa9-20261223T0332Z`. Compare indexed2,
symmetric `:queued`, and directed queues with one, two and four
independent 32-lane groups per leaf (`:queued_simd`, `:queued_simd2`,
`:queued_simd4`). Keep sparse work, tree, charges, exclusions, potential,
steps, and the 7ST6 workload above fixed. Split the source tiles, never
the force law. Each partial has its own stripe. Require full coverage
even with uneven tiles, empty partitions and both overflow paths.

Predeclare two release processes per roster (zero or 160,968 exclusions),
ten orders per process: five rotations of 0,1,4,2,3 and their reversals.
One build and three hits per window. Check <=1e-5 relative frame deltas
vs indexed2, per-rank dense counts, direct final forces and energy,
32 Float64 rows, net force and masked group balance. Time whole windows
including reduction, then profile separately. No default changes.

### Split results on Apple M2 Max

`--queued-split` on the release packing benchmark, with and without
`--bonded`. Median GPU / wall ms per four-frame window; 20 windows per
cell, 200 total. The GPU was not exclusive. Same 147,982 positions and
synthetic charges as above, not a physical ribosome parameterization.

| Mode | No exclusions | 160,968 exclusions |
|---|---:|---:|
| Indexed2 | 106.29 / 110.78 | 114.78 / 118.85 |
| Symmetric queue | 205.96 / 210.31 | 236.62 / 241.39 |
| Directed, 1 group | 262.98 / 266.89 | 267.66 / 271.82 |
| Directed, 2 groups | 200.68 / 204.56 | 205.77 / 210.31 |
| Directed, 4 groups | 180.37 / 185.07 | 185.36 / 189.82 |

The two new modes stride through the same 1,287,161 dense tiles across
4,593 dense leaves. No extra floating-point atomics or dispatches: the
existing final pass combines stripes 1 through 2 or 4 with sparse stripe
0. Only integer counts and error flags are shared. On overflow, group
zero alone recovers the original list. No fallback on this workload.
Each directed variant retained 677,052,146 dense and 602,181,664 sparse
visits per final frame, with dense counts checked per target.

Worst retained errors: relative force L2 and relative energy vs direct
on each mode's final positions, net force divided by the sum of force
norms over all retained frames, and the same ratio between two masked
groups on the first hit (86,234 vs 61,748 sites).

| Exclusions / mode | Force | Energy | Net | Group |
|---|---:|---:|---:|---:|
| None / indexed2 | 2.170e-4 | 6.476e-5 | 5.91e-10 | 4.48e-6 |
| None / symmetric | 2.170e-4 | 6.583e-5 | 4.80e-10 | 4.34e-6 |
| None / 1 group | 2.170e-4 | 6.648e-5 | 3.80e-10 | 3.28e-6 |
| None / 2 groups | 2.170e-4 | 6.506e-5 | 3.13e-10 | 3.14e-6 |
| None / 4 groups | 2.170e-4 | 6.577e-5 | 3.99e-10 | 5.02e-6 |
| Bonded / indexed2 | 3.828e-4 | 2.559e-5 | 6.83e-10 | 4.51e-6 |
| Bonded / symmetric | 3.828e-4 | 2.572e-5 | 7.85e-10 | 4.16e-6 |
| Bonded / 1 group | 3.828e-4 | 2.613e-5 | 6.31e-10 | 5.69e-6 |
| Bonded / 2 groups | 3.828e-4 | 2.600e-5 | 5.03e-10 | 3.85e-6 |
| Bonded / 4 groups | 3.828e-4 | 2.596e-5 | 7.14e-10 | 5.52e-6 |

All timed frame deltas vs indexed2 stayed below 2.72e-6. Relative L2
against 32 independent Float64 rows stayed below 3.91e-4. Small group
imbalance does not imply an exact group force: the masked vector error
vs direct still reached 0.952%. Nor does a small net imply pairwise
cancellation throughout the approximate tree.

For a separate pairwise check, `RUN/pair_probe.cr` isolated one pair
at a time among five dense leaves, including the diagonal, zero
exclusions and nonzero replacements. All 15 cases per split mode had
exactly opposing endpoint forces and zero spectator forces; maximum
energy/component error divided by max(1, abs(reference)) was 9.29e-8
or less vs the analytic Coulomb result. See `RUN/pair_probe.json`.

Separate Metal profiles (`--crosses --index --queued-simd`, or suffix
`2` / `4`, six sampled windows each) measured the dense pass at
170.96 / 109.49 / 88.50 ms without exclusions and 171.05 / 109.27 /
89.04 ms with them. Sparse times stayed at 44.50–44.61 and 45.69–45.82
ms respectively; final reduction took 1.95–1.98 ms per window.

Four groups beat symmetric queues in all 40 paired GPU windows and lost
all 40 to indexed2. Median elapsed times were 1.70x and 1.61x indexed2.
Research only; the dense-pass gain did not win the whole comparison.
Recheck with other workloads or devices. Run `python3 RUN/verify.py RUN`
from this checkout to check the raw profiles, counters and timing ledger.

## Wider directed queues: final scheduling check

Run tag: `7st6-tree-simd-wide-551668b5-20261223T0348Z`. Opt-in only:
compare indexed2 and the four-group control with 8, 16 and adaptive
independent SIMD groups per dense leaf (`--queued-wide`). Adaptive
launches 16 groups, enabling ceil(dense tiles / 32), capped at 16;
inactive groups return. Overflow still recovers the unsplit list once.
Reserve stripe 0 for sparse contributions and a distinct stripe per
group. Include clear, reduction and adaptive activity recording in the
window. Test uneven tails, reuse, overflow, exclusions, per-rank ownership
and the active mask against original ranges. No potential or tree change.

Repeat the split benchmark's two processes per roster and ten balanced
orders per process, one build plus three hits, with the same numerical
checks, direct oracle and force-balance diagnostics. Require lower median
whole-window GPU and wall times than indexed2 on both rosters, reproduced
in both processes, with comparable accuracy and balance. Otherwise keep
indexed2 for subsequent experiments and stop tuning this path.

### Wide results on Apple M2 Max

Keep indexed2 for subsequent work and pause queue tuning. Every new
variant beat four groups in all 40 paired GPU windows but lost all 40
to indexed2. Indexed2 won on both GPU and wall medians in each process.
No library default or potential changed. The test used 147,982 7ST6
positions with synthetic charges, not a parameterized ribosome.

Release `--queued-wide`, with and without `--bonded`. Median GPU / wall
ms per four-frame window, 20 windows per cell (200 total), non-exclusive
GPU. Each process used one warm-up per mode, then the balanced orders
above. Profiling and direct comparisons were outside the timers.

| Mode | No exclusions | 160,968 exclusions |
|---|---:|---:|
| Indexed2 | 106.31 / 110.14 | 114.91 / 118.50 |
| 4 groups | 180.23 / 184.24 | 185.77 / 189.81 |
| 8 groups | 166.11 / 170.07 | 171.05 / 174.94 |
| 16 groups | 160.12 / 163.98 | 165.30 / 168.95 |
| Adaptive | 163.37 / 167.22 | 168.48 / 172.36 |

The adaptive pass used all widths from 1 to 16 (42,477 active groups
across 4,593 eligible leaves, mean 9.25). Per-leaf activity matched a
separate reconstruction from the original near ranges. Every queue mode
covered the same 1,287,161 dense tiles without fallback, with 677,052,146
dense and 602,181,664 sparse directed visits on the final frame.

Maximum relative errors vs direct on the retained final frames and
maximum normalized force imbalance (all four retained frames per
process; masked two-group check on the first reuse frame):

| Roster / mode | Force L2 | Energy | Net / sum of norms | Masked group imbalance |
|---|---:|---:|---:|---:|
| Plain / indexed2 | 2.170e-4 | 6.719e-5 | 5.75e-10 | 5.32e-6 |
| Plain / 8 | 2.170e-4 | 6.506e-5 | 5.00e-10 | 5.27e-6 |
| Plain / 16 | 2.170e-4 | 6.554e-5 | 5.84e-10 | 3.45e-6 |
| Plain / adaptive | 2.170e-4 | 6.588e-5 | 5.69e-10 | 4.85e-6 |
| Bonded / indexed2 | 3.828e-4 | 2.593e-5 | 8.04e-10 | 4.95e-6 |
| Bonded / 8 | 3.828e-4 | 2.601e-5 | 6.94e-10 | 4.30e-6 |
| Bonded / 16 | 3.828e-4 | 2.610e-5 | 6.88e-10 | 4.23e-6 |
| Bonded / adaptive | 3.828e-4 | 2.621e-5 | 7.01e-10 | 2.46e-6 |

Relative frame deltas vs indexed2 stayed below 2.51e-6. Force error vs
32 Float64 rows was below 3.91e-4. Masked group force error vs direct
reached 0.952% despite the small imbalance. In a separate 65-leaf test,
15 isolated pairs per new mode (including exclusions and replacements)
gave exactly opposing endpoint forces and zero spectator forces. This
does not imply exact pairwise cancellation across the approximate tree.

With exclusions, separate Metal profiles (six sampled windows per
variant) put the dense pass at 74.82 / 68.83 / 71.86 ms for 8 / 16 /
adaptive groups. Sparse work still took 45.79–45.84 ms and the field
pass 36.39–36.49 ms. The two near passes alone took 114.60 ms together
at 16 groups, about as long as the entire indexed2 window. This is a
workload-specific scheduling result, not a general GPU limit.

The run directory under `/opt/biodata_ssd/folding/artifacts/workspace-main/autoresearch_folding`
contains the commands and source hashes in `report.json`, timings in
`results.tsv`, raw counters in `profiles.json` and the isolated pair
probe. Run `python3 RUN/verify.py RUN` from the measured checkout with
the same bridge object to recheck the saved results.

## Earlier directed benchmark on Apple M2 Max

Seven focused tests passed on Metal. Across two frames of 210 mixed sites,
the largest force L2 error vs Float64 was 0.001799 or less for the tree
and 1.55e-7 or less for direct. Corresponding energy errors divided by
sum of absolute pair energies were below 1.08e-5 and 6.1e-10. Opening the
entire tree also matched the existing Coulomb-only HarmonicWindow at depths
2 and 6. The suite includes a tilted neutral quadrupole and an exception
across an 8192-target batch boundary.

7ST6: 147,982 unique Float32 sites, **synthetic** PCG64 charges (seed
20261205), no exceptions. All formal charge entries were unknown. One
warm-up per mode, then ten tree and five direct samples per comparison,
depth 5. Each row uses its own direct measurement. Times in ms; wall
includes bounds, rebuild if applicable, submission, waits and readback.
GPU is the sum of Metal execution intervals. Errors use the last paired
outputs and here divide by the direct force norm and absolute net energy.

| theta | tree wall median [p10, p90] | direct wall median | tree / direct GPU medians | wall speedup | force rel. L2 | energy rel. |
|---|---:|---:|---:|---:|---:|---:|
| 0.35 | 148.03 [138.57, 308.03] | 1063.66 | 138.15 / 1046.74 | 7.19x | 0.09355% | 0.18906% |
| 0.20 (sensitivity) | 1311.49 [1233.32, 1410.16] | 938.56 | 1303.25 / 931.54 | 0.72x | 0.01098% | 0.08140% |

All modes represented 21,898,524,342 directed contributions. At 0.35,
196,014,137 direct interactions and 145,838,122 accepted cells sufficed.
On 32 full-source rows checked independently in Float64, the direct GPU
force relative L2 error was 1.42e-7. The norm of the net force in
kJ/(mol nm) was 1202.61 (0.35), 149.27 (0.20), and 0.05854 (direct),
respectively 2.64e-6, 3.28e-7 and 1.29e-10 of the sum of force norms.
Do not infer momentum conservation, trajectory accuracy, or a full-step
speedup. No force correction or subtraction of center-of-mass drift.

An earlier unbatched comparison was interrupted by Metal
(`Impacting Interactivity`); the table uses only the final batched code.
Both modes submit 19 synchronous commands, sharing device buffers with no
intermediate force or coordinate readback. Timing is sensitive to GPU load.

Run from cogni-ml with Crystal, Metal and a Python with NumPy, SciPy and
Gemmi. Supply the pinned 7ST6 CIF path as the last argument:

```sh
sh ../folding/scripts/with_folding_scratch.sh sh -ec '
  make build/bridge.o
  flags="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
  COGNI_TREE_METRICS=1 crystal spec spec/physics_tree_coulomb_spec.cr --link-flags="$flags"
  crystal build scripts/bench_physics_tree_coulomb.cr --release --no-debug --link-flags="$flags" -o "$TMPDIR/tree"
  python3 -B scripts/bench_physics_tree_coulomb.py "$1" --binary "$TMPDIR/tree" --mutual --theta 0.35 --tree-iterations 10 --direct-iterations 5
' sh /path/to/7ST6.cif.gz
```

Omit `--mutual` for the original two-mode comparison.

For the moving-frame comparison replace the two benchmark lines inside
the same scratch wrapper with:

```sh
crystal build scripts/bench_physics_tree_reuse.cr --release --no-debug --link-flags="$flags" -o "$TMPDIR/tree"
python3 -B scripts/bench_physics_tree_reuse.py "$1" --binary "$TMPDIR/tree"
```

For the resident comparison use these lines instead:

```sh
crystal spec spec/physics_tree_dynamics_spec.cr --link-flags="$flags"
crystal build scripts/bench_physics_tree_dynamics.cr --release --no-debug --link-flags="$flags" -o "$TMPDIR/tree"
python3 -B scripts/bench_physics_tree_dynamics.py "$1" --binary "$TMPDIR/tree"
```

For the four-way near-field comparison use:

```sh
crystal spec spec/physics_tree_packing_spec.cr --link-flags="$flags"
crystal build scripts/bench_physics_tree_packing.cr --release --no-debug --link-flags="$flags" -o "$TMPDIR/tree"
python3 -B scripts/bench_physics_tree_packing.py "$1" --binary "$TMPDIR/tree"
```

For the eight-way target-width comparison, append `--sweep` to the
Python packing command. Its `reference_mode` is `grouped4`.

For the stage profile replace the last two resident benchmark lines with:

```sh
xcrun clang++ -std=c++17 -fobjc-arc -O2 -c scripts/profile_physics_tree.mm -o "$TMPDIR/counters.o"
crystal build scripts/profile_physics_tree.cr --release --no-debug --link-flags="\"$TMPDIR/counters.o\" $flags" -o "$TMPDIR/tree"
python3 -B scripts/profile_physics_tree.py "$1" --binary "$TMPDIR/tree"
```

The JSON includes all pass timings in frame-major order, the name layout
for one frame, per-batch counts and per-frame numerical deltas. A missing
counter, incompatible schedule, overlapping timestamps, stage coverage
outside 95–100.1% or a relative difference above 1e-5 rejects the profile.
