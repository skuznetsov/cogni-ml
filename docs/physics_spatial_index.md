# Spatial index on CogniGraph

Design boundary: standalone, nonperiodic radius queries on a moving roster
of packed Float32 xyz coordinates. One unit throughout (e.g. nm or Å).
Each unordered pair i < j at squared distance <= cutoff² must occur once;
there is no top-k truncation, topology exclusion or per-cell occupancy cap.
Use a buffered list at cutoff + skin; refresh active neighbors on every
query, rebuild from scratch at half-skin displacement from the last build,
on roster length changes or an explicit rebuild. A failed build must not
expose partial lists or permit reuse of stale rows.

Acceptance: compare pair identities to exhaustive enumeration on small moving
systems, including a pair entering from the buffer, wrapped hash collisions,
coincident sites, growth, and an intentionally undersized pool. Check the
deposited 7ST6 first model independently at 10 Å with 2 Å skin. Time warm
rebuilds and reuses separately, including upload and the final wait.
No force evaluation, approximate search, periodic images, or changes to
HarmonicWindow, NoCutoff, OBC2 or inference defaults.

## Using the index

```crystal
require "./src/ml/physics/spatial_index"

index = ML::Physics::SpatialIndex.new(1000, cutoff: 10.0, skin: 2.0, capacity: 100_000)
begin
  result = index.update([0_f32, 0_f32, 0_f32, 9_f32, 0_f32, 0_f32])
  # result.pair_count == 1. Call update again with the next frame.
  # index.pairs and index.active_counts copy diagnostics to the host.
ensure
  index.close
end
```

Each update uploads one frame and submits one command buffer. A spatial
hash bins atoms into cells slightly larger than the padded radius. Hash
collisions cause extra distance tests, not periodic neighbors. The 27-bin
search counts and reserves one span per row before writing any candidate
IDs. On reuse the build passes return early. One SIMD group per atom
compacts active IDs every frame; only four summary words return to the host.
The two ID pools and scratch buffers persist until close.

GPU consumers can use `with_active_rows { |n, rows, counts, ids| ... }`
after update. The buffers are read-only loans: finish the consumer command
inside the block and do not reenter the index. For row `i`, read
`ids[rows[i].x + k]` for `0 <= k < counts[i]` (Metal uint2 rows, uint
counts and IDs). The padded length `rows[i].y` is **not** the active length.
Row offsets and neighbor order are unspecified. See the consumer in
`spec/physics_spatial_index_spec.cr`.

Capacity counts padded pairs, not atoms. Overflow raises `CapacityExceeded`;
use a larger index if needed. Any failed update invalidates published rows.
Coordinates must be finite, each scaled component strictly inside ±8192
cell widths. The Float32 cutoff must be at least 1e-15 and the padded
radius at most 1e15. A small roundoff guard rebuilds just before half-skin;
zero or negligible skin always rebuilds. Memory scales with atom and pair
capacity plus the fixed grid; dense occupancy can still cost quadratic work.
This is a geometric lookup, not permission to truncate long-range interactions.

## Reproducing the measurement

From the repository root on Apple Silicon, with Crystal, Python 3.11+,
gemmi, NumPy and SciPy, set `CIF` to the deposited 7ST6.cif.gz (the
driver pins its SHA-256). Use a scratch directory for the executable.

```sh
make build/bridge.o
flags="$PWD/build/bridge.o -framework Metal -framework Foundation -lc++ -fuse-ld=/usr/bin/ld"
crystal spec spec/physics_spatial_index_spec.cr --link-flags="$flags"
crystal build scripts/bench_physics_spatial_index.cr --release --no-debug \
  --link-flags="$flags" -o "$TMPDIR/spatial-7st6"
python3 scripts/bench_physics_spatial_index.py "$CIF" \
  --binary "$TMPDIR/spatial-7st6" --iterations 100
```

The small fixtures compare sorted pair IDs to exhaustive enumeration.
The large check uses cKDTree with a slightly enlarged search sphere followed
by the same Float32 distance predicate. It compares every active row's
count (not identities) in two frames and the total build candidate count.
The synthetic second frame shifts even indices +0.375 Å along x and odd
indices −0.375 Å along y. It is not an MD trajectory.

## 7ST6 observation (Apple M2 Max)

147,982 sites; 11,534,264 active pairs at 10 Å out of 18,886,915 padded
pairs at 12 Å. After the shift: 11,533,380 active pairs and 109,036
changed row counts, without a rebuild. All active counts and candidate
totals matched. The 24M-pair capacity uses 200,760,040 bytes of explicit
Metal buffer payload, excluding allocator and driver overhead.

The benchmark warms all paths, then cycles through all six submission
orders. Rebuild always resets the reference to the deposited coordinates.
Both filters use that reference. Host time includes upload, submission,
wait and summary; the GPU interval is from Metal command timestamps.
Both exclude compilation, the CPU oracle and diagnostic row copies.
These measurements cover the index only, not a force or integration step.

Two consecutive release runs, 100 samples per mode per run. Milliseconds;
host columns give median [p10, p90]. The host was not reserved.

| Mode | Host A | Host B | GPU median A / B |
| --- | ---: | ---: | ---: |
| Rebuild + filter | 4.425 [4.160, 5.091] | 17.136 [4.505, 37.508] | 4.103 / 16.611 |
| Filter reference | 0.914 [0.878, 1.011] | 4.827 [0.927, 22.321] | 0.652 / 4.436 |
| Filter shifted | 0.916 [0.884, 0.993] | 1.436 [0.931, 20.142] | 0.655 / 1.026 |

All summaries matched in both runs. Timings varied substantially even
within the GPU intervals. An earlier fixed-order profiling run also had
high variance (host medians 30.574, 6.262, 21.811 ms respectively).
Do not infer a latency guarantee, a causal effect of coordinate movement
on timing, or a speedup over a full force calculation from these samples.
