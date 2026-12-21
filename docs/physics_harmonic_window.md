# Physics on CogniGraph: harmonic window

Opt-in Metal experiment. Require `src/ml/physics/harmonic_window` explicitly;
the default ML entry point and inference workloads do not load it.

`ML::Physics::HarmonicWindow` takes a fixed list of masses (Da), zero-based
bonds (equilibrium distance in nm, stiffness in kJ/mol/nm²), maximum steps,
dt in ps, friction in ps⁻¹ and kT in kJ/mol. Each `run` supplies fresh flat
Float64 xyz positions (nm), velocities (nm/ps), standard-normal innovations
(step, atom, xyz), and optionally one tether to a fixed point. Empty noise
requests just the force and energy. Close the window in an `ensure` block.
See [the matched example](../spec/physics_harmonic_window_spec.cr) for usage.

Two compiled graphs share the same buffers:

- Evaluate harmonic edges and the tether from one snapshot into disjoint
  ranges of a private Metal scratch page. Gather signed incidence lists in
  declaration order, counting each bond energy once.
- Kick, drift, thermostat, drift, reevaluate both force channels and kick.
  The GPU advances the noise index. The host encodes this graph once per
  step into the same command buffer; it does not read intermediate states.
  One completion wait precedes validation and publication. Sum final energy
  on the host in Float64; device state and force arithmetic are Float32.

The workspace is fixed at construction. No model-specific pool, per-step
Metal buffer allocation, or CPU force fallback. Only the final state is
returned. This is not a force-field replacement: no angles, torsions,
nonbonded interactions, solvent, constraints, or growth. Before using another
term in a trajectory, compare its isolated forces and energy at fixed
coordinates. Measure speed only against an equivalent model and output policy.

## Check on Apple Silicon

```sh
make build/bridge.o
crystal spec spec/physics_harmonic_window_spec.cr spec/compute_graph_spec.cr spec/compute_graph_schedule_spec.cr \
  --link-flags="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
```

Require zero failures, errors **and pending** for device evidence. The suite
includes an independent Float64 scatter/integrator check at 100 and 200
steps and a 2,000-step final-innovation check across threadgroups.
`-Dcpu_only` checks input validation and refusal to simulate without Metal.
