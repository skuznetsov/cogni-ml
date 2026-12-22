# Isolated Coulomb tree on CogniGraph

Design boundary: optional standalone evaluator of the existing nonperiodic
direct Coulomb term only (nm, e, kJ/mol). No softening, cutoff, screening,
periodic images or changes to HarmonicWindow, Lennard-Jones or OBC2. A
literal exception replaces the pair charge product, including zero.

Rebuild a Morton octree per frame, using fixed geometric cell centers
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

## Use and limits

Require `src/ml/physics/tree_coulomb`. Construct
`ML::Physics::TreeCoulomb.new(charges, theta: 0.35, depth: 5, exceptions: pairs)`
once for a fixed topology; call `evaluate(packed_xyz, profile_gpu: true)` for
each frame, then `close` in an ensure block. Use Float32 arrays and zero-based
`HarmonicWindow::PairException` endpoints; only the charge product is used.
Theta is in [0, 0.5], depth in 2..6. Use molecular-scale inputs; absolute
coordinates above 1e6 nm and nonfinite results are rejected. This is not a
periodic or screened electrostatics solver.

The host validates the frame and bounds its cube. Metal bins and scatters
sites using SpatialIndex's block scans, reduces signed moments from leaves to
root, then traverses in Morton order. Singletons and unresolved leaf pairs
are exact. Atomic scatter permits roundoff-level run-to-run variation.
The host reads site forces and half-sums the directed energies in Float64.
Storage is linear in sites and exceptions plus the dense tree (8^depth
leaves); a very crowded leaf can still require quadratic work.

## Measured on Apple M2 Max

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
  for theta in 0.35 0.20; do
    python3 -B scripts/bench_physics_tree_coulomb.py "$1" --binary "$TMPDIR/tree" --theta "$theta" --tree-iterations 10 --direct-iterations 5
  done
' sh /path/to/7ST6.cif.gz
```
