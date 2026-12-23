require "json"
require "../src/ml/physics/tree_coulomb"

# Only this executable changes the pass boundaries. No modified shaders,
# intermediate reads, command buffer splits or host dispatch timers.
lib TreeCounter
  fun create = tree_samples_new(command : Void*, passes : UInt32) : Void*
  fun encoder = tree_sample_encoder(trace : Void*, command : Void*, index : UInt32) : Void*
  fun resolve = tree_sample_times(trace : Void*, times : Float64*, count : UInt32) : Float64
  fun release = tree_samples_delete(trace : Void*)
end

class TreeTrace
  class_property active : TreeTrace?
  getter names = [] of String
  @handle = Pointer(Void).null
  @command = Pointer(Void).null

  def initialize(@passes : Int32)
  end

  def encoder(command, name)
    if @handle.null?
      @command = command
      @handle = TreeCounter.create(command, @passes.to_u32)
      raise "Stage-boundary Metal timestamps unavailable" if @handle.null?
    end
    raise "Unexpected command buffer" unless command == @command
    handle = TreeCounter.encoder(@handle, command, @names.size.to_u32)
    raise "Missing Metal encoder or unexpected dispatch" if handle.null?
    @names << name
    handle
  end

  def resolve(gpu_ms)
    raise "Incomplete dispatch trace" unless @names.size == @passes
    times = Array.new(@passes, 0.0)
    ns = TreeCounter.resolve(@handle, times.to_unsafe, @passes.to_u32)
    raise "Invalid Metal timestamps" unless ns.finite? && ns > 0 && times.all? { |ms| ms.finite? && ms > 0 }
    raise "Stage counters disagree with command GPU time" unless 0.95 <= times.sum / gpu_ms <= 1.001
    {ns_per_tick: ns, names: @names, ms: times}
  end

  def close
    TreeCounter.release(@handle)
    @handle = Pointer(Void).null
  end
end

struct ML::Metal::ComputeEncoder
  def initialize(cmd : ML::Metal::CommandBuffer, trace : TreeTrace, name : String)
    @cmd_buffer = cmd.handle
    @encoder = trace.encoder(@cmd_buffer, name)
    @pipeline = nil
    @ended = false
  end
end

class ML::Metal::ComputeGraph
  def encode(cmd : ML::Metal::CommandBuffer) : Nil
    trace = TreeTrace.active
    return previous_def(cmd) unless trace
    compile! unless @waves
    @waves.not_nil!.each do |wave|
      wave.each do |index|
        op = @ops[index]
        enc = ML::Metal::ComputeEncoder.new(cmd, trace, op.pipeline.name)
        begin
          encode_op(enc, op)
        ensure
          enc.end_encoding
        end
      end
    end
  end
end

# Untimed: inspect the actual lists retained by the last resident window.
# No replay of forces. Read only populated TCNode/TCLocal entries, then
# cross-check the raw word offsets against the solver's own site counters.
class ML::Physics::TreeCoulomb
  def profile_work(replayed : Int64)
    copies = {} of Symbol => ML::MetalBuffer
    begin
      [:nodes, :fields, :near, :ids].each do |key|
        copies[key] = ML::MetalBuffer.new(@buffers[key].size, ML::StorageMode::Shared)
      end
      ML::Metal::Dispatch.execute_blit do |enc|
        copies.each { |k, dst| enc.copy_buffer(@buffers[k], 0, dst, 0, dst.size.to_i32) }
      end
      nodes = copies[:nodes].contents.as(UInt32*).to_slice(copies[:nodes].size.to_i // 4)
      fields = copies[:fields].contents.as(UInt32*).to_slice(copies[:fields].size.to_i // 4)
      ranges = copies[:near].contents.as(UInt32*).to_slice(copies[:near].size.to_i // 4)
      ids = copies[:ids].contents.as(UInt32*).to_slice(@n)
      counts = @buffers[:counts].contents.as(UInt32*).to_slice(4*@n)
      lanes = pipeline("mutual").thread_execution_width
      pairs = Array.new(@graphs.size, 0_i64)
      slots = Array.new(@graphs.size, 0_i64)
      weighted = overflow = range_count = 0_i64
      max_ranges = 0
      levels = (2..@depth).map do |level|
        occupied = cursor = 0
        translations = 0_i64
        length = 1 << (3*level)
        length.times do |key|
          idx = (length - 1)//7 + key
          lo, hi = nodes[16*idx + 7].to_i, nodes[16*idx + 11].to_i
          raise "Invalid Morton partition" unless cursor == lo && lo <= hi <= @n
          cursor = hi
          next if lo == hi
          occupied += 1
          cells = fields[24*idx + 20].to_i64
          translations += cells
          weighted += cells * (hi - lo)
          next unless level == @depth
          nr = fields[24*idx + 22].to_i
          max_ranges = Math.max(max_ranges, nr)
          sources = padded = 0
          if nr > near_capacity
            overflow += hi - lo
          else
            range_count += nr
            nr.times do |r|
              at = 2*(Math.min(key, lo)*near_capacity + r)
              a, b = ranges[at].to_i, ranges[at + 1].to_i
              raise "Invalid near span" unless 0 <= a < b <= @n
              sources += b - a
              padded += ((b - a + lanes - 1)//lanes)*lanes
            end
          end
          (lo...hi).each do |rank|
            direct = counts[4*ids[rank].to_i].to_i64
            raise "Near list/count mismatch" if nr <= near_capacity && sources != direct + 1
            pairs[rank//TARGET_BATCH] += direct
            slots[rank//TARGET_BATCH] += padded
          end
        end
        raise "Incomplete partition" unless cursor == @n
        {level: level, occupied: occupied, translations: translations}
      end
      measured = read_result(nil)
      raise "Work counters disagree" unless levels.sum(&.[:occupied]) == replayed &&
                                            weighted == measured.accepted_cells && pairs.sum == measured.direct_interactions &&
                                            measured.represented_interactions == @n.to_i64 * (@n - 1)
      {levels: levels, lanes: lanes, max_ranges: max_ranges, near_capacity: near_capacity,
       cached_ranges: range_count, near_rewalk_sites: overflow, direct_pairs: pairs,
       padded_slots: overflow.zero? ? slots : nil, weighted_cells: weighted,
       represented: measured.represented_interactions}
    ensure
      copies.each_value(&.release)
    end
  end
end

SITES  = 147982
STEPS  =      3
PAIRS  =      6
PASSES = (STEPS + 1) * (2 + 7 + 6 + 4 + 19)

def unpack(count)
  values = Array.new(count, 0_f32)
  STDIN.read_fully(values.to_unsafe.as(UInt8*).to_slice(count*4))
  values
end

def measure(solver, x, v, masses, sampled)
  trace = TreeTrace.new(PASSES) if sampled
  TreeTrace.active = trace
  start = Time.instant
  window = solver.run_resident(x, v, masses, STEPS, 0.0001, profile_gpu: true)
  wall = (Time.instant - start).total_milliseconds
  gpu = window.gpu_seconds.not_nil! * 1000
  frames = window.frames
  unless window.command_buffers == 1 && gpu.finite? && gpu > 0 && frames.size == STEPS + 1 &&
         frames.first.rebuilt && frames.first.replayed_cells == 0 &&
         frames.skip(1).all? { |f| !f.rebuilt && f.replayed_cells > 0 } &&
         frames.all? { |f| f.rewalked_cells == 0 }
    raise "Expected one build and three full far-list replays in one command"
  end
  {frames, {gpu_ms: gpu, wall_ms: wall, replayed: frames.map(&.replayed_cells), trace: trace.try(&.resolve(gpu))}}
ensure
  TreeTrace.active = nil
  trace.try(&.close)
end

def relative_l2(a, b)
  num = den = 0.0
  a.each_index do |i|
    num += (a[i].to_f64 - b[i].to_f64)**2
    den += b[i].to_f64**2
  end
  Math.sqrt(num / den)
end

def compare_frames(a, b)
  a.zip(b).map do |f, g|
    raise "Different replay counts" unless f.replayed_cells == g.replayed_cells
    {x: relative_l2(f.positions, g.positions), v: relative_l2(f.velocities, g.velocities),
     force: relative_l2(f.forces, g.forces), energy: (f.energy - g.energy).abs / g.energy.abs}
  end
end

charges = unpack(SITES)
x, v = unpack(3*SITES), unpack(3*SITES)
raise "Unexpected trailing input" if STDIN.read_byte
masses = Array.new(SITES, 12_f32)
solver = ML::Physics::TreeCoulomb.new(charges, mutual: true, theta: 0.35, depth: 5, reuse_skin_nm: 0.005)
begin
  [false, true].each { |mode| measure(solver, x, v, masses, mode) }
  PAIRS.times do |i|
    order = i.even? ? [false, true] : [true, false]
    runs = order.to_h { |mode| {mode, measure(solver, x, v, masses, mode)} }
    plain, sampled = runs[false], runs[true]
    errors = compare_frames(sampled[0], plain[0])
    raise "Profile diverged from uninstrumented path: #{errors}" unless errors.all? { |e| e.values.all? { |d| d <= 1e-5 } }
    puts({pair: i, sampled_first: order.first, plain: plain[1], sampled: sampled[1], errors: errors}.to_json)
    puts(solver.profile_work(sampled[0].last.replayed_cells).to_json) if i == PAIRS - 1
  end
ensure
  solver.close
end
