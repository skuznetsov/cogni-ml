require "json"
require "./physics_tree_work"

# Packed input/output follows bench_physics_tree_dynamics.cr.
ATOM_COUNT      = 147982
STEPS           =      3
DT              = 0.0001
SKIN            =  0.005
MASS            = 12_f32
DEFAULT_MODES   = [:baseline, :morton, :morton_grouped, :threadgroup]
SWEEP_MODES     = [:grouped2, :grouped4, :grouped8, :grouped16, :short2, :short4, :short8, :short16]
FUSION_MODES    = [:short2, :ranked2, :fused2]
INDEX_MODES     = [:fused2, :indexed2]
SYMMETRIC_MODES = [:indexed2, :symmetric]
HYBRID_MODES    = [:indexed2, :symmetric, :hybrid]
QUEUED_MODES    = [:indexed2, :hybrid, :queued]
SIMD_MODES      = [:indexed2, :queued, :queued_simd]
SPLIT_MODES     = [:indexed2, :queued, :queued_simd, :queued_simd2, :queued_simd4]
WIDE_MODES      = [:indexed2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive]
QUEUE_MODES     = [:queued, :queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive]
SPLIT_WILLIAMS  = [0, 1, 4, 2, 3]
WILLIAMS        = [0, 1, 7, 2, 6, 3, 5, 4]

{% unless flag?(:aarch64) && flag?(:darwin) %}
  {% raise "This benchmark requires little-endian Apple Silicon Metal" %}
{% end %}

alias Solver = ML::Physics::TreeCoulomb

def read_floats(count : Int32) : Array(Float32)
  bytes = Bytes.new(count * sizeof(Float32))
  STDIN.read_fully(bytes)
  bytes.to_unsafe.as(Float32*).to_slice(count).to_a
end

def write_floats(values : Array(Float32))
  STDOUT.write(values.to_unsafe.as(UInt8*).to_slice(values.size * sizeof(Float32)))
end

def timed(solver, x, v, masses, queued = false)
  before = solver.profile_queue if queued
  start = Time.instant
  run = solver.run_resident(x, v, masses, STEPS, DT, profile_gpu: true)
  wall = (Time.instant - start).total_milliseconds
  gpu = run.gpu_seconds.not_nil! * 1000
  frames = run.frames
  raise "Invalid resident window" unless wall > 0 && gpu.finite? && gpu > 0 &&
                                         run.command_buffers == 1 && frames.size == STEPS + 1 && frames[0].rebuilt
  raise "No replay on first step" if frames[1].rebuilt || frames[1].replayed_cells.zero?
  builds = frames.count(&.rebuilt)
  sample = {wall_ms: wall, gpu_ms: gpu, command_buffers: run.command_buffers,
            waits: run.command_buffers, builds: builds, hits: frames.size - builds,
            replayed_cells: frames.sum(&.replayed_cells), rewalked_cells: frames.sum(&.rewalked_cells)}
  if queued
    after = solver.profile_queue
    queue_builds = after[:builds].to_i64 - before.not_nil![:builds].to_i64
    queue_hits = after[:hits].to_i64 - before.not_nil![:hits].to_i64
    raise "Unexpected queue reuse" unless queue_builds == 1 && queue_hits == STEPS &&
                                          after[:fallback_dense_leaves] == 0 && after[:queued_dense_leaves] > 0 &&
                                          after[:used_entries] == after[:directed_spans] + after[:dense_tiles]
    return {run, sample.merge({queue: after.merge({builds: queue_builds, hits: queue_hits})})}
  end
  {run, sample}
end

def solver_for(charges, mode, grouped, exceptions, direct = false)
  near_mode = case mode
              when :ranked2           then :morton_ranked
              when :fused2, :indexed2 then :morton_fused
              when :symmetric         then :symmetric
              when :hybrid            then :hybrid
              when :queued            then :queued
              when :queued_simd       then :queued_simd
              when :queued_simd2      then :queued_simd2
              when :queued_simd4      then :queued_simd4
              when :queued_simd8      then :queued_simd8
              when :queued_simd16     then :queued_simd16
              when :queued_adaptive   then :queued_adaptive
              else
                grouped ? (mode.to_s.starts_with?("grouped") ? :morton_grouped : :morton_short) : mode
              end
  group = grouped && !mode.in?(:symmetric, :hybrid, :queued, :queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive) ? {:ranked2 => 2, :fused2 => 2, :indexed2 => 2, :grouped2 => 2, :grouped4 => 4, :grouped8 => 8, :grouped16 => 16,
                                                                                                                                                             :short2 => 2, :short4 => 4, :short8 => 8, :short16 => 16}[mode] : nil
  Solver.new(charges, theta: direct ? 0.0 : 0.35, mutual: !direct,
    reuse_skin_nm: direct ? 0.0 : SKIN, near_mode: direct ? :baseline : near_mode,
    group_targets: direct ? nil : group, exceptions: exceptions, index_exceptions: !direct && mode.in?(:indexed2, :symmetric, :hybrid, :queued, :queued_simd, :queued_simd2, :queued_simd4, :queued_simd8, :queued_simd16, :queued_adaptive))
end

# Subtract masked within-group forces from the full force on each group.
# The seed and probe match the resident cache corridor used at frame one.
def cross_forces(charges, first, hit, forces, split, mode, grouped, exceptions, direct = false)
  [true, false].map do |left|
    subset = Array.new(charges.size) { |i| (first[3*i].to_f64 < split) == left ? charges[i] : 0_f32 }
    solver = solver_for(subset, mode, grouped, exceptions, direct)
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

raise "Usage: benchmark [--sweep|--fusion|--index|--symmetric|--hybrid|--queued|--queued-simd|--queued-split|--queued-wide]" unless ARGV.empty? || ARGV == ["--sweep"] || ARGV == ["--fusion"] || ARGV == ["--index"] || ARGV == ["--symmetric"] || ARGV == ["--hybrid"] || ARGV == ["--queued"] || ARGV == ["--queued-simd"] || ARGV == ["--queued-split"] || ARGV == ["--queued-wide"]
sweep = ARGV == ["--sweep"]
fusion = ARGV == ["--fusion"]
index = ARGV == ["--index"]
symmetric = ARGV == ["--symmetric"]
hybrid = ARGV == ["--hybrid"]
queued = ARGV == ["--queued"]
queued_simd = ARGV == ["--queued-simd"]
queued_split = ARGV == ["--queued-split"]
queued_wide = ARGV == ["--queued-wide"]
grouped = sweep || fusion || index || symmetric || hybrid || queued || queued_simd || queued_split || queued_wide
modes, reference = if queued_wide
                     {WIDE_MODES, :indexed2}
                   elsif queued_split
                     {SPLIT_MODES, :indexed2}
                   elsif queued_simd
                     {SIMD_MODES, :indexed2}
                   elsif queued
                     {QUEUED_MODES, :indexed2}
                   elsif hybrid
                     {HYBRID_MODES, :indexed2}
                   elsif symmetric
                     {SYMMETRIC_MODES, :indexed2}
                   elsif index
                     {INDEX_MODES, :fused2}
                   elsif fusion
                     {FUSION_MODES, :short2}
                   elsif sweep
                     {SWEEP_MODES, :grouped4}
                   else
                     {DEFAULT_MODES, :baseline}
                   end
orders = if queued_split || queued_wide
           rotations = Array.new(5) { |rotation| SPLIT_WILLIAMS.map { |i| modes[(i + rotation) % 5] } }
           rotations + rotations.map(&.reverse)
         elsif hybrid || queued || queued_simd
           modes.permutations * 2
         elsif index || symmetric
           modes.permutations * 6
         elsif fusion
           modes.permutations * 2
         elsif sweep
           # Modular label shifts form a Williams square; repeat for 16 windows.
           Array.new(16) { |rotation| WILLIAMS.map { |i| modes[(i + rotation) % 8] } }
         else
           modes.permutations
         end
charges = read_floats(ATOM_COUNT)
x = read_floats(3 * ATOM_COUNT)
v = read_floats(3 * ATOM_COUNT)
exceptions = (fusion || index || symmetric || hybrid || queued || queued_simd || queued_split || queued_wide) ? read_direct_exclusions(ATOM_COUNT) : [] of ML::Physics::HarmonicWindow::PairException
raise "Unexpected trailing input" if STDIN.read_byte
masses = Array.new(ATOM_COUNT, MASS)
solvers = {} of Symbol => Solver
direct = nil.as(Solver?)
begin
  modes.each { |mode| solvers[mode] = solver_for(charges, mode, grouped, exceptions) }
  direct = Solver.new(charges, theta: 0.0, exceptions: exceptions)
  puts({steps: STEPS, dt_ps: DT, mass_da: MASS, skin_nm: SKIN, theta: 0.35, depth: 5,
        orders: orders.size, reference_mode: reference, exclusions: exceptions.size}.to_json)
  modes.each { |mode| timed(solvers[mode], x, v, masses, QUEUE_MODES.includes?(mode)) }
  last = {} of Symbol => Solver::Window
  maxima = {} of Symbol => Float64
  orders.each_with_index do |order, window|
    order.each do |mode|
      run, sample = timed(solvers[mode], x, v, masses, QUEUE_MODES.includes?(mode))
      last[mode] = run
      puts({window: window, mode: mode, sample: sample}.to_json)
      STDOUT.flush
    end
    # Compare every frame only after all timers stop.
    modes.reject { |mode| mode == reference }.each do |mode|
      compare_frames(last[mode].frames, last[reference].frames).each do |errors|
        errors.each do |key, value|
          raise "Diverging #{mode} #{key}: #{value}" unless 0 <= value <= 1e-5
          maxima[key] = Math.max(maxima.fetch(key, 0.0), value)
        end
      end
    end
  end
  puts maxima.to_json

  # Inspect the last real resident lists, outside the timed windows. The
  # resident kernel also checks each site's coverage at every step.
  modes.each do |mode|
    work = solvers[mode].profile_work(last[mode].frames.last.replayed_cells)
    launch = grouped ? solvers[mode].profile_grouping((mode.in?(:indexed2, :symmetric, :hybrid) || QUEUE_MODES.includes?(mode)) && !exceptions.empty?) : nil
    symmetry = mode == :symmetric ? solvers[mode].profile_symmetry : nil
    if symmetry
      pairs = work[:direct_pairs].sum
      raise "Symmetric ownership count mismatch" unless symmetry[:owned_pairs] * 2 == pairs && symmetry[:incoming_pairs] * 2 == pairs
    end
    if QUEUE_MODES.includes?(mode)
      mixed = solvers[mode].profile_hybrid(work[:direct_pairs].sum)
      row = {coverage: mode, work: work, launch: launch, hybrid: mixed, queue: solvers[mode].profile_queue}
      puts (mode == :queued_adaptive ? row.merge({adaptive_groups: solvers[mode].profile_adaptive_groups}) : row).to_json
    elsif mode == :hybrid
      mixed = solvers[mode].profile_hybrid(work[:direct_pairs].sum)
      puts({coverage: mode, work: work, launch: launch, hybrid: mixed}.to_json)
    elsif symmetry
      puts({coverage: mode, work: work, launch: launch, symmetry: symmetry}.to_json)
    else
      puts({coverage: mode, work: work, launch: launch}.to_json)
    end
  end

  final_refs = {} of Symbol => Solver::Result
  modes.each_with_index do |mode, index|
    pos = last[mode].frames.last.positions
    same = modes[0...index].find { |other| last[other].frames.last.positions == pos }
    result = same ? final_refs[same] : direct.not_nil!.evaluate(pos)
    raise "Incomplete direct traversal" unless result.accepted_cells == 0 &&
                                               result.direct_interactions == ATOM_COUNT.to_i64 * (ATOM_COUNT - 1)
    final_refs[mode] = result
  end
  (STEPS + 1).times do |i|
    modes.each do |mode|
      frame = last[mode].frames[i]
      puts({frame: i, mode: mode, energy: frame.energy,
            direct_energy: i == STEPS ? final_refs[mode].energy : nil}.to_json)
      write_floats(frame.positions)
      write_floats(frame.velocities)
      write_floats(frame.forces)
      write_floats(final_refs[mode].forces) if i == STEPS
    end
  end
  STDOUT.flush

  lo, hi = ATOM_COUNT.times.minmax_of { |i| x[3*i].to_f64 }
  split = (lo + hi) / 2
  cross = {} of Symbol => Array(Array(Float64))
  exact = {} of Symbol => Array(Array(Float64))
  modes.each_with_index do |mode, index|
    frame = last[mode].frames[1]
    cross[mode] = cross_forces(charges, x, frame.positions, frame.forces, split, mode, grouped, exceptions)
    same = modes[0...index].find { |other| last[other].frames[1].positions == frame.positions &&
      last[other].frames[1].forces == frame.forces }
    exact[mode] = same ? exact[same] : cross_forces(charges, x, frame.positions,
      direct.not_nil!.evaluate(frame.positions).forces, split, mode, grouped, exceptions, true)
  end
  puts({probe_frame: 1, split_x_nm: split, cross: cross, direct_cross: exact}.to_json)
ensure
  solvers.each_value(&.close)
  direct.try(&.close)
end
