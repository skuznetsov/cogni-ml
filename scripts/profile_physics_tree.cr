require "json"
require "./physics_tree_work"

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

SITES  = 147982
STEPS  =      3
PAIRS  =      6
PASSES = (STEPS + 1) * (2 + 7 + 6 + 4 + 19)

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

raise "Usage: profile [--crosses [--index]]" unless ARGV.empty? || ARGV == ["--crosses"] || ARGV == ["--crosses", "--index"]
indexed = ARGV.includes?("--index")
packed = !ARGV.empty?
charges = unpack(SITES)
x, v = unpack(3*SITES), unpack(3*SITES)
exceptions = packed ? read_direct_exclusions(SITES) : [] of ML::Physics::HarmonicWindow::PairException
raise "Unexpected trailing input" if STDIN.read_byte
masses = Array.new(SITES, 12_f32)
solver = ML::Physics::TreeCoulomb.new(charges, mutual: true, theta: 0.35, depth: 5, reuse_skin_nm: 0.005,
  near_mode: packed ? :morton_fused : :baseline, group_targets: packed ? 2 : nil, exceptions: exceptions, index_exceptions: indexed)
begin
  solver.profile_grouping(indexed && !exceptions.empty?) if packed
  passes = PASSES + (STEPS + 1) * ((packed ? 1 : 0) + (indexed && !exceptions.empty? ? 1 : 0))
  [false, true].each { |mode| measure(solver, x, v, masses, mode, passes) }
  PAIRS.times do |i|
    order = i.even? ? [false, true] : [true, false]
    runs = order.to_h { |mode| {mode, measure(solver, x, v, masses, mode, passes)} }
    plain, sampled = runs[false], runs[true]
    errors = compare_frames(sampled[0], plain[0])
    raise "Profile diverged from uninstrumented path: #{errors}" unless errors.all? { |e| e.values.all? { |d| d <= 1e-5 } }
    puts({pair: i, sampled_first: order.first, plain: plain[1], sampled: sampled[1], errors: errors}.to_json)
    puts(solver.profile_work(sampled[0].last.replayed_cells).to_json) if i == PAIRS - 1
  end
ensure
  solver.close
end
