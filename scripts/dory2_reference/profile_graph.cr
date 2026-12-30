# Standalone L=2 profiler. Only this executable splits a serial command
# into one sampled compute pass per dispatch. The production graph runs
# unchanged for warmup and control, including GPU argmax and state updates.
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"
require "./g32_stage_clock"
require "./prefill_gemm"

private alias Gemm = Dory2Reference::PrefillGemm
private alias StageClock = Dory2Reference::G32::StageClock

private alias DoryMetal = ML::Dory2::Metal

lib DoryCounters
  fun sample = dory_profile_clock(device : Void*, cpu : UInt64*, gpu : UInt64*) : Void
  fun create = dory_profile_create(device : Void*, capacity : UInt32) : Void*
  fun release = dory_profile_release(samples : Void*)
  fun encoder = dory_profile_encoder(command : Void*, samples : Void*, index : UInt32) : Void*
  fun resolve = dory_profile_resolve(samples : Void*, count : UInt32, ticks : UInt64*) : Int32
end

private def uptime_ns
  raise "Clock unavailable" unless LibC.clock_gettime(LibC::CLOCK_UPTIME_RAW, out stamp) == 0
  stamp.tv_sec.to_i64 * 1_000_000_000 + stamp.tv_nsec
end

private def clock_anchor
  before = uptime_ns
  DoryCounters.sample(MetalDeviceFFI.get_device, out cpu, out gpu)
  StageClock::Anchor.new(cpu, gpu, before, uptime_ns)
end

class DoryProfile
  @work = Hash(String, Int64).new(0)
  class_property active : DoryProfile?
  @current = Pointer(Void).null
  @names = [] of String
  @weights = {} of Tuple(UInt64, Int64) => String
  getter totals = Hash(String, UInt64).new(0_u64)
  getter counts = Hash(String, Int32).new(0)
  @dispatched = false
  @samples : Pointer(Void)

  def initialize(weights : DoryMetal::Weights)
    gdp = weights.inspector.config.layout(2, ML::Dory2::CacheMode::PerLoop).layers.select(&.kind.gdp?).map(&.physical)
    weights.inspector.gguf.tensors.each do |tensor|
      next unless tensor.dims.size == 2
      w = weights[tensor.name]
      label = tensor.name.sub(/^blk\.\d+\./, "").chomp(".weight")
      if label == "attn_v" && gdp.includes?(tensor.name.split('.')[1].to_i)
        label = "gdp_v"
      end
      @weights[{w.buffer.handle.address, w.offset}] = label
    end
    @samples = DoryCounters.create(MetalDeviceFFI.get_device, 2048_u32)
    raise "Metal stage timestamps unavailable" if @samples.null?
  end

  def close
    DoryCounters.release(@samples)
  end

  def current : Void*
    raise "Expected a live sampled pipeline" if @current.null?
    @current
  end

  def select(command : Void*, original : Void*, name : String) : Void*
    if @current.null?
      # The caller has opened an empty ordinary encoder for this command.
      MetalDispatchFFI.encoder_end_encoding(original)
    else
      finish
    end
    @current = DoryCounters.encoder(command, @samples, @names.size.to_u32)
    raise "Cannot allocate a sampled Metal pass" if @current.null?
    @names << name
    @dispatched = false
    @current
  end

  def bind(buffer : ML::MetalBuffer, offset : Int64)
    # Attribute shared pipelines by the actual weight window and offset.
    if label = @weights[{buffer.handle.address, offset}]?
      # A grouped GDP dispatch binds V first even when a separate Q6_K
      # GEMV produces V. Only attribute individual GEMVs to that tensor.
      return if @names.last.starts_with?("dory2_gdp_")
      @names[-1] = "#{label}/#{@names.last}"
    end
  end

  def dispatch
    raise "Expected one dispatch per sampled pipeline" if @current.null? || @dispatched
    @dispatched = true
  end

  def dispatch(grid : {Int32, Int32, Int32}, threads : {Int32, Int32, Int32})
    dispatch
    name = @names.last
    if ops = Gemm.flops(name, grid, threads)
      @work[name] += ops
    end
  end

  def report_gemm(left : StageClock::Anchor, right : StageClock::Anchor, gpu_ms : Float64)
    return if @work.empty?
    scale = StageClock.ns_per_tick(left, right)
    StageClock.check_duration!(totals.values.sum, scale, gpu_ms / 1000)
    @work.each do |name, ops|
      ticks = totals[name]
      rate = Gemm.tflops(ops, ticks, scale)
      puts "gemm=#{name} matrix_flops=#{ops} sampled_ms=#{(ticks * scale / 1e6).round(6)} tflops=#{rate.round(4)}"
    end
    @work.clear
  end

  def finish
    return if @current.null?
    MetalDispatchFFI.encoder_end_encoding(@current)
    @current = Pointer(Void).null
    raise "Unused sampled pipeline" unless @dispatched
  end

  def collect
    # The suffix wait resolves both submissions on the ordered queue.
    # The subsequent prefix status check has no outstanding samples.
    return if @names.empty?
    ticks = Slice(UInt64).new(@names.size)
    unless DoryCounters.resolve(@samples, @names.size.to_u32, ticks.to_unsafe) == 1
      raise "Missing or invalid GPU counter sample"
    end
    @names.each_with_index do |name, i|
      totals[name] += ticks[i]
      counts[name] += 1
    end
    @names.clear
  end
end

# ComputeEncoder is a value type copied into Ops and into each helper.
# Route every binding and dispatch through the current sampled encoder.
# These overrides are private to the standalone, single-session program.
module ML::Metal
  # The M2 Max accepts at most 4096 timestamp samples per buffer.
  # Resolve each completed chunk before reusing the same slots.
  class CommandBuffer
    def wait_gpu_elapsed_seconds? : Float64?
      elapsed = previous_def
      DoryProfile.active.try &.collect
      elapsed
    end
  end

  struct ComputeEncoder
    def set_pipeline(pipeline : ComputePipeline) : self
      if profile = DoryProfile.active
        @encoder = profile.select(@cmd_buffer, @encoder, pipeline.name)
      end
      previous_def
    end

    def set_buffer(buffer : MetalBuffer, index : Int32, access : BufferAccess = BufferAccess::Read,
                   offset : Int64 = 0, length : Int64 = -1, partition : Int32 = -1) : self
      if profile = DoryProfile.active
        @encoder = profile.current
        profile.bind(buffer, offset) if index == 0
      end
      previous_def
    end

    def set_bytes(data : Pointer(Void), length : Int32, index : Int32) : self
      if profile = DoryProfile.active
        @encoder = profile.current
      end
      previous_def
    end

    def memory_barrier : self
      if profile = DoryProfile.active
        @encoder = profile.current
      end
      previous_def
    end

    def dispatch(grid_size : {Int32, Int32, Int32}, threadgroup_size : {Int32, Int32, Int32}) : self
      if profile = DoryProfile.active
        profile.dispatch
        @encoder = profile.current
      end
      previous_def
    end

    def dispatch_threadgroups(threadgroup_count : {Int32, Int32, Int32}, threadgroup_size : {Int32, Int32, Int32}) : self
      if profile = DoryProfile.active
        profile.dispatch(threadgroup_count, threadgroup_size)
        @encoder = profile.current
      end
      previous_def
    end

    def end_encoding : Nil
      if profile = DoryProfile.active
        profile.finish
      else
        previous_def
      end
    end
  end
end

private def measure(session : DoryMetal::Session, prompt : Array(Int32), steps : Int32, profile : DoryProfile? = nil)
  session.reset
  rows = [] of Array(Float32)
  gpu_ms = wall_ms = 0.0
  (0..steps).each do |i|
    ids = i == 0 ? prompt : [prompt[i - 1]]
    before = session.gpu_seconds
    left = clock_anchor if profile && i == 0
    DoryProfile.active = profile
    begin
      start = Time.instant
      session.append(ids)
      wall_ms += (Time.instant - start).total_milliseconds
    ensure
      DoryProfile.active = nil
    end
    right = clock_anchor if profile && i == 0
    elapsed = session.gpu_seconds - before
    raise "Missing GPU command duration" unless elapsed > 0
    gpu_ms += elapsed * 1000
    row = session.logits
    raise "Invalid logits" unless row.size == 131072 && row.all?(&.finite?)
    rows << row
    if i == 0 || i == steps
      phase = i == 0 ? "prefill" : "decode"
      puts "phase=#{phase} tokens=#{i == 0 ? prompt.size : steps} sampled=#{!profile.nil?} wall_ms=#{wall_ms.round(3)} gpu_ms=#{gpu_ms.round(3)}"
      if profile
        totals, counts = profile.totals, profile.counts
        total = totals.values.sum
        totals.to_a.sort_by { |_, ticks| ticks }.reverse_each do |name, ticks|
          puts "  #{name} dispatches=#{counts[name]} ticks=#{ticks} pct=#{(100.0 * ticks / total).round(3)}"
        end
        puts "  total_dispatches=#{counts.values.sum} total_ticks=#{total}"
        profile.report_gemm(left.not_nil!, right.not_nil!, gpu_ms) if i == 0
        totals.clear
        counts.clear
      end
      gpu_ms = wall_ms = 0.0
    end
  end
  rows
end

abort "Usage: profile_graph Q4_K_M.gguf IDS_FILE PROMPT_LENGTH DECODE_STEPS" unless ARGV.size == 4
ids = File.read(ARGV[1]).strip.split(',').map(&.strip.to_i)
n, steps = ARGV[2].to_i, ARGV[3].to_i
unless n.in?(1..4095) && n <= ids.size && steps.in?(1..Math.min(128, n)) && steps <= 4096 - n
  abort "Expected a valid prompt and 1..128 forced tokens within context"
end
prompt = ids.first(n)
lease = ML::Metal::ProcessLease.acquire
begin
  weights = DoryMetal::Weights.new(ARGV[0])
  begin
    raise "Expected Q4_K_M" unless weights.inspector.quantized?
    session = DoryMetal::Session.new(weights, 2)
    begin
      profile = DoryProfile.new(weights)
      begin
        puts "warmup"
        measure(session, prompt, 1)
        puts "control"
        reference = measure(session, prompt, steps)
        puts "instrumented"
        actual = measure(session, prompt, steps, profile)
        actual.each_with_index do |row, i|
          unless Slice.new(row.to_unsafe, row.size).to_unsafe_bytes == Slice.new(reference[i].to_unsafe, row.size).to_unsafe_bytes
            raise "Profile changed logits at step #{i}"
          end
        end
        puts "verified_rows=#{actual.size} bitwise_equal=true"
      ensure
        profile.close
      end
    ensure
      session.close
    end
  ensure
    weights.close
  end
ensure
  lease.close
end
