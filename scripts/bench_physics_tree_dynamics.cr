require "json"
require "../src/ml/physics/tree_coulomb"

# Input: packed Float32 charges, positions and velocities. Output: JSON lines
# interleaved with packed Float32 arrays (see the Python reader).
ATOM_COUNT = 147982
STEPS      =      3
DT         = 0.0001
SKIN       =  0.005
WINDOWS    =      6
MASS       = 12_f32

{% unless flag?(:aarch64) && flag?(:darwin) %}
  {% raise "This benchmark requires little-endian Apple Silicon Metal" %}
{% end %}

alias HostFrame = ML::Physics::TreeCoulomb::Frame

def read_floats(count : Int32) : Array(Float32)
  bytes = Bytes.new(count * sizeof(Float32))
  STDIN.read_fully(bytes)
  bytes.to_unsafe.as(Float32*).to_slice(count).to_a
end

def write_floats(values : Array(Float32))
  STDOUT.write(values.to_unsafe.as(UInt8*).to_slice(values.size * sizeof(Float32)))
end

# Host velocity Verlet. Both paths use the same Float32 update and potential.
def stepwise(solver, initial_x, initial_v, masses)
  x, v = initial_x.dup, initial_v.dup
  dt = DT.to_f32
  half = masses.map { |m| (0.5_f32 * dt) / m }
  frames = [] of HostFrame
  commands = 0
  gpu = 0.0
  result = solver.evaluate(x, profile_gpu: true, force_rebuild: true)
  commands += result.command_buffers
  gpu += result.gpu_seconds.not_nil!
  frames << HostFrame.new(x.dup, v.dup, result.forces, result.energy, result.rebuilt,
    result.replayed_cells, result.rewalked_cells)
  STEPS.times do
    v.each_index do |k|
      v[k] += half[k // 3] * result.forces[k]
      x[k] += dt * v[k]
    end
    result = solver.evaluate(x, profile_gpu: true)
    commands += result.command_buffers
    gpu += result.gpu_seconds.not_nil!
    v.each_index { |k| v[k] += half[k // 3] * result.forces[k] }
    frames << HostFrame.new(x.dup, v.dup, result.forces, result.energy, result.rebuilt,
      result.replayed_cells, result.rewalked_cells)
  end
  ML::Physics::TreeCoulomb::Window.new(frames, commands, gpu)
end

def timed(mode, &)
  start = Time.instant
  run = yield
  wall_ms = (Time.instant - start).total_milliseconds
  frames = run.frames
  gpu_ms = run.gpu_seconds.not_nil! * 1000
  raise "Invalid timing or frame count" unless wall_ms > 0 && gpu_ms.finite? && gpu_ms > 0 && frames.size == STEPS + 1
  raise "Missing initial build" unless frames[0].rebuilt
  builds = frames.count(&.rebuilt)
  hits = frames.size - builds
  raise "No replay on first step" if frames[1].rebuilt || frames[1].replayed_cells.zero?
  if mode == "resident"
    raise "Resident run must use one command buffer" unless run.command_buffers == 1
  end
  sample = {wall_ms: wall_ms, gpu_ms: gpu_ms, command_buffers: run.command_buffers,
            waits: run.command_buffers, builds: builds, hits: hits,
            replayed_cells: frames.sum(&.replayed_cells), rewalked_cells: frames.sum(&.rewalked_cells)}
  {run, sample}
end

# Partition by the initial x coordinate. Subtract each group's internal force
# from the full force on that group; seed the reuse tree at frame zero.
def cross_forces(charges, first, hit, forces, split, direct = false)
  [true, false].map do |left|
    subset = Array.new(charges.size) { |i| (first[3*i].to_f64 < split) == left ? charges[i] : 0_f32 }
    solver = ML::Physics::TreeCoulomb.new(subset, theta: direct ? 0.0 : 0.35,
      mutual: !direct, reuse_skin_nm: direct ? 0.0 : SKIN)
    begin
      unless direct
        seed = solver.evaluate(first, force_rebuild: true)
        raise "Masked seed did not rebuild" unless seed.rebuilt
      end
      internal = solver.evaluate(hit)
      raise "Masked probe did not reuse" if !direct && internal.rebuilt
      Array.new(3) do |axis|
        charges.size.times.sum do |i|
          k = 3*i + axis
          (first[3*i].to_f64 < split) == left ? forces[k].to_f64 - internal.forces[k].to_f64 : 0.0
        end
      end
    ensure
      solver.close
    end
  end
end

charges = read_floats(ATOM_COUNT)
x = read_floats(ATOM_COUNT * 3)
v = read_floats(ATOM_COUNT * 3)
raise "Unexpected trailing input" if STDIN.read_byte
masses = Array.new(ATOM_COUNT, MASS)
host = ML::Physics::TreeCoulomb.new(charges, mutual: true, reuse_skin_nm: SKIN)
resident = ML::Physics::TreeCoulomb.new(charges, mutual: true, reuse_skin_nm: SKIN)
direct = ML::Physics::TreeCoulomb.new(charges, theta: 0.0)
begin
  puts({steps: STEPS, dt_ps: DT, mass_da: MASS, skin_nm: SKIN, paired_windows: WINDOWS}.to_json)
  # Warm both paths before collecting paired windows. Every run starts from
  # the same initial state and explicitly builds its first tree.
  timed("host") { stepwise(host, x, v, masses) }
  timed("resident") { resident.run_resident(x, v, masses, STEPS, DT, profile_gpu: true) }
  last_host = nil
  last_resident = nil
  WINDOWS.times do |window|
    order = window.even? ? ["host", "resident"] : ["resident", "host"]
    order.each do |mode|
      if mode == "host"
        last_host, sample = timed("host") { stepwise(host, x, v, masses) }
      else
        last_resident, sample = timed("resident") { resident.run_resident(x, v, masses, STEPS, DT, profile_gpu: true) }
      end
      puts({window: window, mode: mode, sample: sample}.to_json)
      STDOUT.flush
    end
  end
  h = last_host.not_nil!.frames
  r = last_resident.not_nil!.frames
  direct_host = [] of ML::Physics::TreeCoulomb::Result
  direct_resident = [] of ML::Physics::TreeCoulomb::Result
  (STEPS + 1).times do |i|
    hd = direct.evaluate(h[i].positions)
    rd = h[i].positions == r[i].positions ? hd : direct.evaluate(r[i].positions)
    [hd, rd].each do |result|
      raise "Incomplete direct traversal" unless result.accepted_cells == 0 && result.direct_interactions == ATOM_COUNT.to_i64 * (ATOM_COUNT - 1)
    end
    direct_host << hd
    direct_resident << rd
    puts({frame: i, host_energy: h[i].energy, resident_energy: r[i].energy,
          host_direct_energy: hd.energy, resident_direct_energy: rd.energy}.to_json)
    [{h[i], hd}, {r[i], rd}].each do |frame, exact|
      write_floats(frame.positions)
      write_floats(frame.velocities)
      write_floats(frame.forces)
      write_floats(exact.forces)
    end
    STDOUT.flush
  end
  lo, hi = ATOM_COUNT.times.minmax_of { |i| x[3*i].to_f64 }
  split = (lo + hi)/2
  host_exact = cross_forces(charges, x, h[1].positions, direct_host[1].forces, split, true)
  resident_exact = if r[1].positions == h[1].positions
                     host_exact
                   else
                     cross_forces(charges, x, r[1].positions, direct_resident[1].forces, split, true)
                   end
  cross = {host: cross_forces(charges, x, h[1].positions, h[1].forces, split),
           resident: cross_forces(charges, x, r[1].positions, r[1].forces, split),
           host_direct: host_exact, resident_direct: resident_exact}
  puts({probe_frame: 1, split_x_nm: split, cross: cross}.to_json)
ensure
  host.close
  resident.close
  direct.close
end
