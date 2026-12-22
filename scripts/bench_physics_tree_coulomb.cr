require "json"
require "../src/ml/physics/tree_coulomb"

# Binary protocol: little-endian Float32 charges, then interleaved XYZ in nm.
# Output: one JSON header line, then tree and direct force arrays, optionally mutual.
ATOM_COUNT = 147982

{% unless flag?(:aarch64) && flag?(:darwin) %}
  {% raise "This Metal benchmark requires little-endian Apple Silicon" %}
{% end %}

def read_floats(count : Int32) : Array(Float32)
  bytes = Bytes.new(count * sizeof(Float32))
  STDIN.read_fully(bytes)
  bytes.to_unsafe.as(Float32*).to_slice(count).to_a
end

def run_mode(charges : Array(Float32), xyz : Array(Float32), theta : Float64,
             depth : Int32, iterations : Int32, mutual : Bool = false)
  solver = ML::Physics::TreeCoulomb.new(charges, theta: theta, depth: depth, mutual: mutual)
  begin
    # Warm compilation, allocations and GPU execution before collecting samples.
    solver.evaluate(xyz, profile_gpu: true)
    samples = [] of NamedTuple(wall_ms: Float64, gpu_ms: Float64, energy: Float64,
      direct_interactions: Int64, accepted_cells: Int64, represented_interactions: Int64, command_buffers: Int32)
    forces = [] of Float32
    iterations.times do
      start = Time.instant
      result = solver.evaluate(xyz, profile_gpu: true)
      wall_ms = (Time.instant - start).total_milliseconds
      raise "Invalid force size" unless result.forces.size == xyz.size
      raise "Non-finite force or energy" unless result.forces.all?(&.finite?) && result.energy.finite?
      raise "Incomplete interaction coverage" unless result.represented_interactions == ATOM_COUNT.to_i64 * (ATOM_COUNT - 1)
      if theta == 0
        raise "Direct mode accepted cells" unless result.accepted_cells == 0
        raise "Direct interaction count mismatch" unless result.direct_interactions == result.represented_interactions
      end
      gpu_ms = result.gpu_seconds.not_nil! * 1000
      raise "Invalid timing" unless wall_ms > 0 && gpu_ms.finite? && gpu_ms > 0
      samples << {wall_ms: wall_ms, gpu_ms: gpu_ms, energy: result.energy,
                  direct_interactions: result.direct_interactions, accepted_cells: result.accepted_cells,
                  represented_interactions: result.represented_interactions,
                  command_buffers: result.command_buffers}
      forces = result.forces
    end
    {samples, forces}
  ensure
    solver.close
  end
end

# Geometry and tree membership do not depend on charge. Subtract the force
# internal to each half from its force with all sites charged. Keep the
# inactive sites in the tree, including the box extrema. No exceptions here.
def cross_forces(charges, xyz, forces, theta, depth, mutual, split)
  [true, false].map do |left|
    subset = Array.new(charges.size) { |i| (xyz[3*i] < split) == left ? charges[i] : 0_f32 }
    solver = ML::Physics::TreeCoulomb.new(subset, theta: theta, depth: depth, mutual: mutual)
    begin
      internal = solver.evaluate(xyz).forces
      Array.new(3) do |axis|
        charges.size.times.sum do |i|
          k = i*3 + axis
          (xyz[3*i] < split) == left ? forces[k].to_f64 - internal[k].to_f64 : 0.0
        end
      end
    ensure
      solver.close
    end
  end
end

tree_iterations = ARGV[0].to_i
direct_iterations = ARGV[1].to_i
theta = ARGV[2].to_f64
depth = ARGV[3].to_i
mutual = ARGV[4]? == "--mutual"
raise "Invalid mode" if ARGV.size > 4 && (!mutual || ARGV.size != 5)
raise "Invalid arguments" unless tree_iterations > 0 && direct_iterations > 0 && theta > 0 && depth > 0
charges = read_floats(ATOM_COUNT)
xyz = read_floats(ATOM_COUNT * 3)
raise "Unexpected trailing input" if STDIN.read_byte
tree_samples, tree_forces = run_mode(charges, xyz, theta, depth, tree_iterations)
direct_samples, direct_forces = run_mode(charges, xyz, 0.0, depth, direct_iterations)
mutual_forces = [] of Float32
if mutual
  mutual_samples, mutual_forces = run_mode(charges, xyz, theta, depth, tree_iterations, mutual: true)
  # Untimed action/reaction probe after all timing loops.
  xmin, xmax = charges.size.times.minmax_of { |i| xyz[3*i].to_f64 }
  split = (xmin + xmax)/2
  cross = {
    tree:   cross_forces(charges, xyz, tree_forces, theta, depth, false, split),
    direct: cross_forces(charges, xyz, direct_forces, 0.0, depth, false, split),
    mutual: cross_forces(charges, xyz, mutual_forces, theta, depth, true, split),
  }
  puts({atom_count: ATOM_COUNT, theta: theta, depth: depth,
        tree: tree_samples, direct: direct_samples, mutual: mutual_samples,
        split_x_nm: split, cross_forces: cross}.to_json)
else
  puts({atom_count: ATOM_COUNT, theta: theta, depth: depth,
        tree: tree_samples, direct: direct_samples}.to_json)
end
[tree_forces, direct_forces].each do |forces|
  STDOUT.write(forces.to_unsafe.as(UInt8*).to_slice(forces.size * sizeof(Float32)))
end
if mutual
  STDOUT.write(mutual_forces.to_unsafe.as(UInt8*).to_slice(mutual_forces.size * sizeof(Float32)))
end
