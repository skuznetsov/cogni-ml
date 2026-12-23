require "json"
require "./physics_tree_work"

# Only this executable changes the pass boundaries. No modified shaders,
# intermediate reads, command buffer splits or host dispatch timers.
lib TreeCounter
  fun create = tree_samples_new(command : Void*, passes : UInt32) : Void*
  fun encoder = tree_sample_encoder(trace : Void*, command : Void*, index : UInt32) : Void*
  fun resolve = tree_sample_times(trace : Void*, ticks : UInt64*, count : UInt32) : Float64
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
    ticks = Array.new(2 * @passes, 0_u64)
    ns = TreeCounter.resolve(@handle, ticks.to_unsafe, @passes.to_u32)
    raise "Invalid Metal timestamps" unless ns.finite? && ns > 0
    # A hybrid clear needs moments but can overlap index/field construction.
    # Count its overlap once, without forcing extra GPU synchronization.
    previous = 0_u64
    last_clear = 0_u64
    overlap = 0_u64
    times = @names.map_with_index do |name, i|
      first, last = ticks[2*i], ticks[2*i + 1]
      if name.in?("tc_symmetric_clear", "tc_hybrid_clear", "tc_queued_clear")
        raise "Overlapping clears" if first < last_clear
        last_clear = last
        @names.each_with_index do |other, j|
          next if j == i
          lo, hi = Math.max(first, ticks[2*j]), Math.min(last, ticks[2*j + 1])
          next if hi <= lo
          if name.in?("tc_hybrid_clear", "tc_queued_clear")
            raise "Overlapping hybrid dependency" unless other.in?("tc_exception_index", "tc_cell_fields")
          elsif other.starts_with?("tc_symmetric")
            raise "Overlapping dependent pass"
          end
          overlap += hi - lo
        end
      else
        raise "Overlapping sequential passes" if first < previous
        previous = last
      end
      (last - first) * ns * 1e-6
    end
    overlap_ms = overlap * ns * 1e-6
    covered_ms = times.sum - overlap_ms
    unless 0.95 <= covered_ms / gpu_ms <= 1.001
      raise "Stage counters disagree with command GPU time: #{covered_ms} of #{gpu_ms} ms (#{ns} ns/tick)"
    end
    {ns_per_tick: ns, names: @names, ms: times, ticks: ticks, overlap_ms: overlap_ms}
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

SITES  = 147982
STEPS  =      3
PAIRS  =      6
PASSES = (STEPS + 1) * (2 + 7 + 6 + 4 + 19)

class ML::Physics::TreeCoulomb
  # Untimed final frame only. A rank batch owns work for both endpoints;
  # its directed count alone is not a fair denominator for hybrid screening.
  def near_ownership(directed)
    return unless @near_mode == :symmetric
    tally = @buffers[:tallies].contents.as(UInt32*).to_slice(4*@n)
    owners = directed.map_with_index do |count, batch|
      ranks = (batch*TARGET_BATCH...Math.min(@n, (batch + 1)*TARGET_BATCH))
      owned = ranks.sum(0_i64) { |i| tally[4*i].to_i64 }
      incoming = ranks.sum(0_i64) { |i| tally[4*i + 1].to_i64 }
      raise "Mismatched near endpoints" unless count == owned + incoming
      owned
    end
    raise "Unbalanced pair ownership" unless 2*owners.sum == directed.sum
    owners
  end
end

def unpack(count)
  values = Array.new(count, 0_f32)
  STDIN.read_fully(values.to_unsafe.as(UInt8*).to_slice(count*4))
  values
end

def measure(solver, x, v, masses, sampled, passes)
  trace = TreeTrace.new(passes) if sampled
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

symmetric = ARGV == ["--crosses", "--index", "--symmetric"]
simd_mode = case ARGV
            when ["--crosses", "--index", "--queued-simd"]     then :queued_simd
            when ["--crosses", "--index", "--queued-simd2"]    then :queued_simd2
            when ["--crosses", "--index", "--queued-simd4"]    then :queued_simd4
            when ["--crosses", "--index", "--queued-simd8"]    then :queued_simd8
            when ["--crosses", "--index", "--queued-simd16"]   then :queued_simd16
            when ["--crosses", "--index", "--queued-adaptive"] then :queued_adaptive
            end
queued = !simd_mode.nil? || ARGV == ["--crosses", "--index", "--queued"]
hybrid = queued || ARGV == ["--crosses", "--index", "--hybrid"]
raise "Usage: profile [--crosses [--index [--symmetric|--hybrid|--queued|--queued-simd[2|4|8|16]|--queued-adaptive]]]" unless ARGV.empty? || ARGV == ["--crosses"] || ARGV == ["--crosses", "--index"] || symmetric || hybrid
indexed = ARGV.includes?("--index")
packed = !ARGV.empty?
charges = unpack(SITES)
x, v = unpack(3*SITES), unpack(3*SITES)
exceptions = packed ? read_direct_exclusions(SITES) : [] of ML::Physics::HarmonicWindow::PairException
raise "Unexpected trailing input" if STDIN.read_byte
masses = Array.new(SITES, 12_f32)
solver = ML::Physics::TreeCoulomb.new(charges, mutual: true, theta: 0.35, depth: 5, reuse_skin_nm: 0.005,
  near_mode: simd_mode || (hybrid ? (queued ? :queued : :hybrid) : (symmetric ? :symmetric : (packed ? :morton_fused : :baseline))),
  group_targets: packed && !symmetric && !hybrid ? 2 : nil, exceptions: exceptions, index_exceptions: indexed)
begin
  solver.profile_grouping(indexed && !exceptions.empty?) if packed
  passes = PASSES + (STEPS + 1) * ((packed ? 1 : 0) + (indexed && !exceptions.empty? ? 1 : 0) + (hybrid ? 19 + 2 : (symmetric ? 2 : 0)) + (queued ? 1 : 0))
  [false, true].each { |mode| measure(solver, x, v, masses, mode, passes) }
  PAIRS.times do |i|
    order = i.even? ? [false, true] : [true, false]
    runs = order.to_h { |mode| {mode, measure(solver, x, v, masses, mode, passes)} }
    plain, sampled = runs[false], runs[true]
    errors = compare_frames(sampled[0], plain[0])
    raise "Profile diverged from uninstrumented path: #{errors}" unless errors.all? { |e| e.values.all? { |d| d <= 1e-5 } }
    puts({pair: i, sampled_first: order.first, plain: plain[1], sampled: sampled[1], errors: errors}.to_json)
    if i == PAIRS - 1
      work = solver.profile_work(sampled[0].last.replayed_cells)
      if hybrid
        puts(work.merge(hybrid: solver.profile_hybrid(work[:direct_pairs].sum)).to_json)
      else
        puts(work.merge(owned_pairs: solver.near_ownership(work[:direct_pairs])).to_json)
      end
    end
  end
ensure
  solver.close
end
