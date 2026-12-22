require "json"
require "../src/ml/physics/tree_coulomb"

# Input: little-endian Float32 charges followed by 12 packed XYZ frames (nm).
# Output: JSON sample line and four force arrays per frame; final JSON cross probe.
ATOM_COUNT = 147982
FRAMES     =     12
SKIN       =  0.005

{% unless flag?(:aarch64) && flag?(:darwin) %}
  {% raise "This benchmark requires little-endian Apple Silicon Metal" %}
{% end %}

def read_floats(count : Int32) : Array(Float32)
  bytes = Bytes.new(count * sizeof(Float32))
  STDIN.read_fully(bytes)
  bytes.to_unsafe.as(Float32*).to_slice(count).to_a
end

def timed(solver, xyz, force_rebuild = false)
  start = Time.instant
  result = solver.evaluate(xyz, profile_gpu: true, force_rebuild: force_rebuild)
  wall_ms = (Time.instant - start).total_milliseconds
  raise "Invalid result" unless result.forces.size == xyz.size && result.energy.finite? && result.forces.all?(&.finite?)
  raise "Incomplete coverage" unless result.represented_interactions == ATOM_COUNT.to_i64 * (ATOM_COUNT - 1)
  gpu_ms = result.gpu_seconds.not_nil! * 1000
  raise "Invalid timing" unless wall_ms > 0 && gpu_ms.finite? && gpu_ms > 0
  sample = {wall_ms: wall_ms, gpu_ms: gpu_ms, energy: result.energy,
            direct_interactions: result.direct_interactions, accepted_cells: result.accepted_cells,
            represented_interactions: result.represented_interactions,
            rebuilt: result.rebuilt, replayed_cells: result.replayed_cells,
            rewalked_cells: result.rewalked_cells}
  {result, sample}
end

# Fixed partition and full topology, including uncharged sites. Seed a reuse
# solver at frame zero before evaluating the hit, just as in the timed run.
def cross_forces(charges, first, hit, forces, split, theta, skin, reuse = false)
  [true, false].map do |left|
    subset = Array.new(charges.size) { |i| (first[3*i].to_f64 < split) == left ? charges[i] : 0_f32 }
    solver = ML::Physics::TreeCoulomb.new(subset, theta: theta, mutual: !theta.zero?,
      reuse_skin_nm: skin)
    begin
      if reuse
        seed = solver.evaluate(first, force_rebuild: true)
        raise "Masked seed did not rebuild" unless seed.rebuilt
      end
      internal = solver.evaluate(hit)
      raise "Masked probe was not a cache hit" if reuse && (internal.rebuilt || internal.replayed_cells == 0)
      Array.new(3) do |axis|
        charges.size.times.sum do |i|
          k = i*3 + axis
          (first[3*i].to_f64 < split) == left ? forces[k].to_f64 - internal.forces[k].to_f64 : 0.0
        end
      end
    ensure
      solver.close
    end
  end
end

charges = read_floats(ATOM_COUNT)
frames = Array.new(FRAMES) { read_floats(ATOM_COUNT * 3) }
raise "Unexpected trailing input" if STDIN.read_byte
ct = ML::Physics::TreeCoulomb
rebuild = ct.new(charges, mutual: true)
padded = ct.new(charges, mutual: true, reuse_skin_nm: SKIN)
reuse = ct.new(charges, mutual: true, reuse_skin_nm: SKIN)
direct = ct.new(charges, theta: 0.0)
begin
  # Warm pipelines and buffers; the first timed reuse explicitly rebuilds.
  rebuild.evaluate(frames[0], profile_gpu: true)
  padded.evaluate(frames[0], profile_gpu: true, force_rebuild: true)
  reuse.evaluate(frames[0], profile_gpu: true, force_rebuild: true)
  direct.evaluate(frames[0], profile_gpu: true)
  hit_forces = nil
  FRAMES.times do |frame|
    xyz = frames[frame]
    if frame.even?
      full, full_sample = timed(rebuild, xyz)
      cached, cached_sample = timed(reuse, xyz, frame.zero?)
    else
      cached, cached_sample = timed(reuse, xyz)
      full, full_sample = timed(rebuild, xyz)
    end
    # A third, always-rebuilt tree isolates the change in opening rule.
    guard, guard_sample = timed(padded, xyz, true)
    exact = direct.evaluate(xyz)
    raise "Invalid direct result" unless exact.forces.size == xyz.size && exact.energy.finite? && exact.forces.all?(&.finite?)
    raise "Incomplete direct coverage" unless exact.accepted_cells == 0 && exact.direct_interactions == ATOM_COUNT.to_i64 * (ATOM_COUNT - 1)
    hit_forces = {full.forces, cached.forces, guard.forces, exact.forces} if frame == 1
    puts({frame: frame, skin_nm: SKIN, rebuild: full_sample, reuse: cached_sample,
          padded: guard_sample, direct_energy: exact.energy}.to_json)
    [full.forces, cached.forces, guard.forces, exact.forces].each do |forces|
      STDOUT.write(forces.to_unsafe.as(UInt8*).to_slice(forces.size * sizeof(Float32)))
    end
    STDOUT.flush
  end
  lo, hi = ATOM_COUNT.times.minmax_of { |i| frames[0][3*i].to_f64 }
  split = (lo + hi)/2
  full, cached, guard, exact = hit_forces.not_nil!
  cross = {
    rebuild: cross_forces(charges, frames[0], frames[1], full, split, 0.35, 0.0),
    reuse:   cross_forces(charges, frames[0], frames[1], cached, split, 0.35, SKIN, true),
    padded:  cross_forces(charges, frames[0], frames[1], guard, split, 0.35, SKIN),
    direct:  cross_forces(charges, frames[0], frames[1], exact, split, 0.0, 0.0),
  }
  puts({probe_frame: 1, split_x_nm: split, cross: cross}.to_json)
ensure
  rebuild.close
  padded.close
  reuse.close
  direct.close
end
