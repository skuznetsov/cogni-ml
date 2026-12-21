# Physics on CogniGraph: harmonic window

Opt-in Metal experiment. Require `src/ml/physics/harmonic_window` explicitly;
the default ML entry point and inference workloads do not load it.

`ML::Physics::HarmonicWindow` takes a fixed list of masses (Da), zero-based
bonds (equilibrium distance in nm, stiffness in kJ/mol/nm²), maximum steps,
dt in ps, friction in ps⁻¹ and kT in kJ/mol. Pass `angles:` as an optional
list of `HarmonicWindow::Angle.new(a, b, c, rest_rad, k)` and `torsions:`
as a list of `HarmonicWindow::Torsion.new(a, b, c, d, n, phase_rad, k)`.
At least one bond, angle or torsion is required. Each `run` supplies fresh flat
Float64 xyz positions (nm), velocities (nm/ps), standard-normal innovations
(step, atom, xyz), and optionally one tether to a fixed point. Empty noise
requests just the force and energy. Close the window in an `ensure` block.
See [the matched example](../spec/physics_harmonic_window_spec.cr) for usage.

Two compiled graphs share the same buffers:

- Evaluate bonds, angles, periodic torsions and the tether from one snapshot into
  disjoint ranges of a private Metal scratch page. Each bond has one
  signed slot, each angle three endpoint slots and each torsion four.
  Only the first site carries energy. Gather contributions in fixed order
  without atomics on forces. Absent bonded channels dispatch no kernel.
- Kick, drift, thermostat, drift, reevaluate the force channels and kick.
  The GPU advances the noise index. The host encodes this graph once per
  step into the same command buffer; it does not read intermediate states.
  One completion wait precedes validation and publication. Sum final energy
  on the host in Float64; device state and force arithmetic are Float32.

The workspace is fixed at construction. No model-specific pool, per-step
Metal buffer allocation, or CPU force fallback. Only the final state is
returned. This is not a force-field replacement: no nonbonded interactions,
solvent, constraints, or growth. Before using another
term in a trajectory, compare its isolated forces and energy at fixed
coordinates. Measure speed only against an equivalent model and output policy.

## Angle extension: verification contract

Triplets use vertex **b**, radians, kJ/mol/rad² and U = k (theta - theta0)² / 2.
The kernel computes theta by atan2 of cross-product length and dot product,
and applies the analytic negative gradient. The tests differentiate the
Float64 scalar energy independently, then combine bonds, angles and tether
in a 100-step resident window. Zero-length arms or sin²(theta) ≤ 10⁻¹² at
any step invalidate the entire window (`SingularAngle`); no clamping.

External check: compare isolated energies and Cartesian components to
OpenMM Reference on the original Float64 AG-2L snapshots, both arms of
all four cases (steps 0–2000). Require max absolute energy error ≤ 0.005
kJ/mol, max absolute component error ≤ 0.05 and component RMSE ≤ 0.005
kJ/mol/nm. Never fit parameters to snapshots. This checks fixed-state
parity, not full-potential trajectory equivalence or throughput. On Apple
M2 Max vs OpenMM 8.6.1 Reference, the 16,008-frame replay in the sibling
`folding/scripts/check_ag2l_angles.py` measured 0.00016135 kJ/mol max
energy error, 0.009453 kJ/mol/nm max force-component error and 0.000921
kJ/mol/nm component RMSE (rounded up). Recheck after changes to precision,
parameter export, kernel, or scratch layout.

## Periodic torsions: verification contract

Preserve each ordered OpenMM periodic torsion, including repeated quartets
and impropers. U = k (1 + cos(n theta - phase)), with k in kJ/mol, positive
integer n, and signed theta in radians (cis = 0). No minimum-image convention.
The Metal kernel differentiates the angle analytically. A collapsed axis or
sin² ≤ 10⁻¹² in either defining plane invalidates the window
(`SingularTorsion`). The [tests](../spec/physics_periodic_torsion_spec.cr)
cover asymmetric phases, reflected poses, both sides of the trans branch cut,
periodicities 1–4, and an independent Float64 energy gradient in isolated
and mixed 12-step windows.

At fixed coordinates, the sibling `folding/scripts/check_ag2l_angles.py
--channel torsions` replay on Apple M2 Max against OpenMM 8.6.1 Reference
passed the angle limits above on all 16,008 AG-2L frames. Maximum errors
were 0.00010850 kJ/mol and 0.005105 kJ/mol/nm, with component RMSE
0.00025403 kJ/mol/nm (rounded up). Separate backbone and side-chain axis
replays also passed. This covers the nonperiodic capped SA/SAS panel only;
recheck when the kernel, packing, precision or force-field export changes.

## Check on Apple Silicon

```sh
make build/bridge.o
crystal spec spec/physics_harmonic_window_spec.cr spec/physics_periodic_torsion_spec.cr \
  spec/compute_graph_spec.cr spec/compute_graph_schedule_spec.cr \
  --link-flags="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
```

Require zero failures, errors **and pending** for device evidence. The suite
includes an independent Float64 scatter/integrator check at 100 and 200
steps and a 2,000-step final-innovation check across threadgroups.
`-Dcpu_only` checks input validation and refusal to simulate without Metal.
