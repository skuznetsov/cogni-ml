# This file and the counter bridge are linked only into the benchmark runner.
lib BenchmarkKernelFFI
  fun create = gs_benchmark_kernel_counters_create(command : Void*, capacity : Int32) : Void*
  fun destroy = gs_benchmark_kernel_counters_destroy(session : Void*) : Void
  fun info = gs_benchmark_kernel_counters_info(session : Void*) : UInt8*
  fun method = gs_benchmark_kernel_counters_method(session : Void*) : Int32
  fun stage_encoder = gs_benchmark_kernel_stage_encoder(session : Void*, command : Void*, slot : Int32) : Void*
  fun sample = gs_benchmark_kernel_dispatch_sample(session : Void*, encoder : Void*, index : Int32) : Void
  fun resolve = gs_benchmark_kernel_counters_resolve(session : Void*, count : Int32) : UInt8*
end

class BenchmarkKernelProfile
  class_property current : self? = nil
  class_property prose_verify : self? = nil

  CAPACITY = 8192
  alias Dims = Tuple(Int32, Int32, Int32)
  record Launch, name : String, dispatch : String, grid : Dims?, group : Dims,
    simd_width : Int32, max_threads_per_group : Int32, static_threadgroup_bytes : Int64,
    dynamic_threadgroup_bytes : Int64 do
    include JSON::Serializable
  end

  getter launch_count : Int32 = 0
  getter method : Int32 = 0
  @session = Pointer(Void).null
  @launches = [] of Launch
  @pipeline_limits = {} of String => {Int32, Int32, Int64}

  def capture(&)
    raise "Nested benchmark kernel profile" if self.class.current
    self.class.current = self
    begin
      yield
    ensure
      self.class.current = nil
    end
  end

  def prepare(command : Pointer(Void)) : Nil
    return unless @session.null?
    @session = BenchmarkKernelFFI.create(command, CAPACITY)
    raise "Failed to initialize benchmark kernel counters" if @session.null?
    @method = BenchmarkKernelFFI.method(@session)
  end

  def record(pipeline : ML::Metal::ComputePipeline, kind : String, grid : Dims?,
             group : Dims, dynamic_bytes : Int64) : Int32?
    slot = @launch_count
    @launch_count += 1
    return if slot >= CAPACITY

    simd, max_threads, static_bytes = @pipeline_limits[pipeline.name] ||= {
      pipeline.thread_execution_width, pipeline.max_total_threads_per_threadgroup,
      pipeline.static_threadgroup_memory_length,
    }
    @launches << Launch.new(pipeline.name, kind, grid, group, simd, max_threads, static_bytes, dynamic_bytes)
    slot
  end

  def stage_encoder(command : Pointer(Void), slot : Int32?) : Pointer(Void)
    if slot
      encoder = BenchmarkKernelFFI.stage_encoder(@session, command, slot)
      return encoder unless encoder.null?
    end
    MetalDispatchFFI.create_compute_encoder(command)
  end

  def sample(encoder : Pointer(Void), index : Int32) : Nil
    BenchmarkKernelFFI.sample(@session, encoder, index)
  end

  def report : Hash(String, JSON::Any)
    raise "No Metal compute dispatches captured" if @launches.empty?

    data = JSON.parse(String.new(BenchmarkKernelFFI.resolve(@session, @launches.size))).as_h
    report = JSON.parse(String.new(BenchmarkKernelFFI.info(@session))).as_h
    times = data["gpu_ns"].as_a
    counters = data["hardware_counters"].as_h.transform_values(&.as_a)
    groups = @launches.each_with_index.to_a.group_by { |(launch, _)| launch }
    kernels = groups.map do |launch, entries|
      indices = entries.map(&.[1])
      samples = indices.compact_map { |i| times[i].as_i64? }
      hardware = counters.transform_values { |values| indices.map { |i| values[i] } }
      {launch: launch, launches: indices.size, timed_launches: samples.size,
       gpu_ms: samples.empty? ? nil : samples.sum.to_f64 / 1_000_000,
       hardware_counters: hardware}
    end
    kernels.sort_by! { |kernel| -(kernel[:gpu_ms] || 0.0) }
    report["dispatches"] = JSON::Any.new(@launch_count.to_i64)
    report["omitted_dispatches"] = JSON::Any.new((@launch_count - @launches.size).to_i64)
    report["kernels"] = JSON.parse(kernels.to_json)
    report
  end

  def close : Nil
    BenchmarkKernelFFI.destroy(@session) unless @session.null?
    @session = Pointer(Void).null
  end

  # Metal copies setBytes payloads immediately. Keep the same lifetime
  # semantics when reconstructing bindings for one-dispatch encoders.
  class EncoderState
    getter bindings = {} of Int32 => ({ML::MetalBuffer, Int64} | Bytes)
    getter memory = {} of Int32 => Int32

    def initialize(@profile : BenchmarkKernelProfile)
    end

    delegate record, stage_encoder, sample, method, to: @profile
  end
end

struct ML::Metal::ComputeEncoder
  @kernel_profile : BenchmarkKernelProfile::EncoderState?

  def initialize(command_buffer : ML::Metal::CommandBuffer, concurrent : Bool = false)
    if profile = BenchmarkKernelProfile.current
      @cmd_buffer = command_buffer.handle
      profile.prepare(@cmd_buffer)
      @kernel_profile = BenchmarkKernelProfile::EncoderState.new(profile)
      if profile.method == 2
        # Ordered replay on devices that sample only at encoder boundaries.
        @encoder = Pointer(Void).null
        @pipeline = nil
        @ended = false
        return
      end
    end
    previous_def
  end

  def set_pipeline(pipeline : ML::Metal::ComputePipeline) : self
    return previous_def unless @encoder.null?
    @pipeline = pipeline
    self
  end

  def set_buffer(buffer : ML::MetalBuffer, index : Int32, access : ML::Metal::BufferAccess = ML::Metal::BufferAccess::Read,
                 offset : Int64 = 0, length : Int64 = -1, partition : Int32 = -1) : self
    return previous_def unless @encoder.null?
    @kernel_profile.not_nil!.bindings[index] = {buffer, offset}
    self
  end

  def set_bytes(data : Pointer(Void), length : Int32, index : Int32) : self
    return previous_def unless @encoder.null?
    @kernel_profile.not_nil!.bindings[index] = Slice.new(data.as(UInt8*), length).dup
    self
  end

  def set_threadgroup_memory(length : Int32, index : Int32) : self
    @kernel_profile.try { |profile| profile.memory[index] = length }
    return previous_def unless @encoder.null?
    self
  end

  def memory_barrier : self
    return previous_def unless @encoder.null?
    self
  end

  def dispatch(grid_size : BenchmarkKernelProfile::Dims, threadgroup_size : BenchmarkKernelProfile::Dims) : self
    profiled_dispatch("threads", grid_size, threadgroup_size) { previous_def }
    self
  end

  def dispatch_threadgroups(threadgroup_count : BenchmarkKernelProfile::Dims,
                            threadgroup_size : BenchmarkKernelProfile::Dims) : self
    profiled_dispatch("threadgroups", threadgroup_count, threadgroup_size) { previous_def }
    self
  end

  def dispatch_threadgroups_indirect(indirect_buffer : ML::MetalBuffer, offset : Int64,
                                     threadgroup_size : BenchmarkKernelProfile::Dims) : self
    profiled_dispatch("indirect", nil, threadgroup_size) { previous_def }
    self
  end

  private def profiled_dispatch(kind, grid, group, &)
    unless profile = @kernel_profile
      yield
      return
    end
    pipeline = @pipeline.not_nil!
    slot = profile.record(pipeline, kind, grid, group, profile.memory.values.sum(0_i64))
    if profile.method == 2
      @encoder = profile.stage_encoder(@cmd_buffer, slot)
      raise "Failed to create benchmark compute encoder" if @encoder.null?
      begin
        MetalDispatchFFI.encoder_set_pipeline(@encoder, pipeline.handle)
        profile.bindings.each do |index, binding|
          case binding
          when Bytes
            MetalDispatchFFI.encoder_set_bytes(@encoder, binding.to_unsafe.as(Void*), binding.size, index)
          else
            buffer, offset = binding
            MetalDispatchFFI.encoder_set_buffer(@encoder, buffer.handle, offset, index)
          end
        end
        profile.memory.each do |index, length|
          MetalDispatchFFI.encoder_set_threadgroup_memory(@encoder, length, index)
        end
        yield
      ensure
        MetalDispatchFFI.encoder_end_encoding(@encoder)
        @encoder = Pointer(Void).null
      end
    else
      sample = slot * 2 if slot && profile.method == 1
      profile.sample(@encoder, sample) if sample
      yield
      profile.sample(@encoder, sample + 1) if sample
    end
  end
end

class ML::GGUF::Qwen4::Metal::Graph
  def verify_draft(position : Int32, *, capture : Bool,
                   &inputs : -> {Array(Array(Float32)), Array(Array(Float32))}) : Nil
    if profile = BenchmarkKernelProfile.prose_verify
      BenchmarkKernelProfile.prose_verify = nil
      profile.capture { previous_def { inputs.call } }
    else
      previous_def { inputs.call }
    end
  end
end
