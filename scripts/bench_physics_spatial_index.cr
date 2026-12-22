require "json"
require "../src/ml/physics/spatial_index"

# Driven by bench_physics_spatial_index.py. Input is packed little-endian
# Float32 XYZ in Å; the Python driver validates the source and dimensions.
ATOM_COUNT = 147982

def sample(index : ML::Physics::SpatialIndex, xyz : Array(Float32), mode : String)
  rebuild = mode == "build"
  start = Time.instant
  result = index.update(xyz, force_rebuild: rebuild, profile_gpu: true)
  elapsed = (Time.instant - start).total_milliseconds
  raise "Unexpected rebuild state" unless result.rebuilt == rebuild
  {mode: mode, ms: elapsed, gpu_ms: result.gpu_seconds.not_nil! * 1000,
   candidate_count: result.candidate_count, pair_count: result.pair_count}
end

iterations = (ARGV[0]? || "10").to_i
raise "Iterations must be positive" unless iterations > 0

def read_frame
  bytes = Bytes.new(ATOM_COUNT * 3 * sizeof(Float32))
  STDIN.read_fully(bytes)
  bytes.to_unsafe.as(Float32*).to_slice(ATOM_COUNT * 3).to_a
end

xyz = read_frame
moved = read_frame
raise "Unexpected trailing input" if STDIN.read_byte
{% unless flag?(:aarch64) && flag?(:darwin) %}
  {% raise "This Metal benchmark requires little-endian Apple Silicon" %}
{% end %}

index = ML::Physics::SpatialIndex.new(ATOM_COUNT, cutoff: 10.0, skin: 2.0, capacity: 24_000_000)
begin
  # Warm the paths; update includes upload, GPU wait and summary readback.
  sample(index, xyz, "build")
  sample(index, xyz, "reuse")
  sample(index, moved, "moving")
  # Counterbalance submission order. Only build resets the reference and
  # always does so at xyz, so the two filters use the same candidate pool.
  orders = ["build", "reuse", "moving"].permutations
  samples = (0...iterations).flat_map do |i|
    orders[i % orders.size].map do |mode|
      sample(index, mode == "moving" ? moved : xyz, mode)
    end
  end
  # Full per-row readback is a correctness check, outside timed samples.
  sample(index, moved, "moving")
  moved_counts = index.active_counts
  sample(index, xyz, "reuse")
  counts = index.active_counts
  puts({device: ML::Metal::Device.instance.name, atom_count: ATOM_COUNT,
        cutoff_angstrom: 10, skin_angstrom: 2,
        timing: "ms: host update incl. upload, wait, summary; gpu_ms: Metal command interval. Excludes row readback.",
        samples: samples, active_counts: counts, moved_counts: moved_counts}.to_json)
ensure
  index.close
end
