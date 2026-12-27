# Standalone serial-pass timing for queued Dory2 greedy decode. Two Metal
# counter buffers cover the live command and its single queued successor.
# Reclaim a slot only after the normal completion wait for its prior owner.
require "../../src/ml/models/dory2/metal/queued"
require "./g32_command_capture"
require "./g32_stage_labels"

lib DoryStageCounters
  fun create = dory_profile_create(device : Void*, capacity : UInt32) : Void*
  fun release = dory_profile_release(samples : Void*)
  fun encoder = dory_profile_encoder(command : Void*, samples : Void*, index : UInt32) : Void*
  fun resolve = dory_profile_resolve(samples : Void*, count : UInt32, ticks : UInt64*) : Int32
end

module Dory2Reference::G32
  class StageCapture
    PASS_CAPACITY = 1024

    alias StageSample = StageLabels::Pass
    alias Pass = NamedTuple(stage: String, layer: Int32, pipeline: String, calls: Int32)

    @@active : StageCapture?

    @samples = [] of Pointer(Void)
    @passes : Array(Array(Pass))
    @ticks : Array(Slice(UInt64))
    @read_count = 0
    @command = Pointer(Void).null
    @command_count = 0
    @command_capture : CommandCapture? = nil
    @command_base = 0
    @current_encoder = Pointer(Void).null
    @current_stage = ""
    @current_layer = -1
    @current_pipeline_names = [] of String
    @current_calls = 0
    @run_finished = false
    @run_succeeded = false
    @closed = false
    @resolved : Array(Array(StageSample))? = nil

    def initialize(@steps : Int32, @grouped : Bool)
      raise ArgumentError.new("Stage capture requires a positive step count") unless @steps > 0
      @passes = Array(Array(Pass)).new(@steps) { [] of Pass }
      @ticks = Array(Slice(UInt64)).new(@steps) { Slice(UInt64).new(PASS_CAPACITY) }

      begin
        Math.min(@steps, 2).times do
          samples = DoryStageCounters.create(MetalDeviceFFI.get_device, PASS_CAPACITY.to_u32)
          raise "Metal stage timestamps unavailable" if samples.null?
          @samples << samples
        end
      rescue ex
        @samples.each { |samples| DoryStageCounters.release(samples) unless samples.null? }
        @samples.clear
        raise ex
      end
    end

    def self.active : StageCapture?
      @@active
    end

    # CommandCapture must be the outer wrapper so its original command
    # timeline remains authoritative while greedy keeps one command queued
    # ahead. Command identity lasts only until its encoder is ended, so
    # the driver can recycle an older command handle.
    def run(&block : -> T) : T forall T
      raise "Cannot run a closed stage capture" if @closed
      raise "Nested stage capture is unsupported" if @@active
      raise "Stage capture can only run once" if @run_finished
      commands = CommandCapture.active
      raise "Stage capture requires an active command capture" unless commands

      @command_capture = commands
      @command_base = commands.timelines.size
      @@active = self
      begin
        result = yield
        raise "Stage capture ended with an open sampled encoder" unless @command.null? && @current_encoder.null?
        @run_succeeded = true
        result
      ensure
        abandon_current unless @current_encoder.null?
        @run_finished = true
        @@active = nil
      end
    end

    # Read the last live slots after greedy has waited for its commands.
    # Materialize the per-pass report outside the measured window.
    def resolve : Array(Array(StageSample))
      raise "Cannot resolve a closed stage capture" if @closed
      raise "Stage capture has not completed successfully" unless @run_finished && @run_succeeded
      return @resolved.not_nil! if @resolved

      commands = @command_capture.not_nil!
      observed_commands = commands.timelines.size - @command_base
      unless observed_commands == @command_count == @steps
        raise "Expected #{@steps} commands, encoded #{@command_count}, completed #{observed_commands}"
      end

      while @read_count < @command_count
        read_completed(@read_count)
      end
      result = Array(Array(StageSample)).new(@command_count) { [] of StageSample }
      @command_count.times do |step|
        ticks = @ticks[step]
        @passes[step].each_with_index do |pass, index|
          result[step] << {
            stage:    pass[:stage],
            layer:    pass[:layer],
            pipeline: pass[:pipeline],
            calls:    pass[:calls],
            ticks:    ticks[index],
          }
        end
      end
      @resolved = result
      result
    end

    private def read_completed(step : Int32) : Nil
      timeline = @command_capture.not_nil!.timelines[@command_base + step]?
      unless @read_count == step && timeline && timeline.completion_status == 0 && timeline.gpu_timing_valid
        raise "Metal counter slot still in flight for command #{step}"
      end
      count = @passes[step].size
      unless count > 0 && DoryStageCounters.resolve(@samples[step % 2], count.to_u32, @ticks[step].to_unsafe) == 1
        raise "Missing or invalid GPU stage timestamp for command #{step}"
      end
      @read_count += 1
    end

    def close : Nil
      return if @closed
      raise "Cannot close an active stage capture" if @@active == self
      @samples.each { |samples| DoryStageCounters.release(samples) unless samples.null? }
      @samples.clear
      @closed = true
    end

    # Called from the private ComputeEncoder hooks below.
    def select(command : Pointer(Void), original : Pointer(Void), pipeline : String) : Pointer(Void)
      if @command.null?
        raise "Missing Metal command or encoder" if command.null? || original.null?
        raise "Stage capture step capacity exceeded" if @command_count >= @steps
        read_completed(@command_count - 2) if @command_count >= 2
        @command = command
        @command_count += 1
        MetalDispatchFFI.encoder_end_encoding(original)
      elsif @command != command
        raise "Previous command still has an open sampled encoder"
      end
      step = @command_count - 1
      stage = StageLabels.stage
      layer = StageLabels.layer
      raise "Empty semantic stage for #{pipeline}" if stage.empty?

      if !@current_encoder.null?
        if @grouped && @current_stage == stage && @current_layer == layer
          add_pipeline_name(pipeline)
          return @current_encoder
        end
        finish_current
      end

      pass_index = @passes[step].size
      raise "Stage capture capacity exceeded for command #{step}" if pass_index >= PASS_CAPACITY
      sampled = DoryStageCounters.encoder(command, @samples[step % 2], pass_index.to_u32)
      raise "Cannot allocate a sampled Metal pass" if sampled.null?

      @current_encoder = sampled
      @current_stage = stage
      @current_layer = layer
      @current_pipeline_names.clear
      @current_calls = 0
      add_pipeline_name(pipeline)
      sampled
    end

    # ComputeEncoder is a value type. Copies must use the active encoder,
    # never an old pointer retained from the original unsampled pass.
    def route(command : Pointer(Void)) : Pointer(Void)
      raise "No live sampled stage" if @command != command || @current_encoder.null?
      @current_encoder
    end

    def dispatch(command : Pointer(Void)) : Pointer(Void)
      encoder = route(command)
      raise "Multiple dispatches in a fine pass" if !@grouped && @current_calls != 0
      @current_calls += 1
      encoder
    end

    def end_encoding(command : Pointer(Void)) : Bool
      return false if @command.null?
      raise "Mismatched sampled command" unless @command == command
      finish_current
      true
    ensure
      @command = Pointer(Void).null
    end

    private def add_pipeline_name(name : String) : Nil
      @current_pipeline_names << name unless @current_pipeline_names.includes?(name)
    end

    private def finish_current : Nil
      return if @current_encoder.null?
      step = @command_count - 1
      encoder = @current_encoder
      @current_encoder = Pointer(Void).null
      MetalDispatchFFI.encoder_end_encoding(encoder)

      unless @current_calls > 0
        raise "Unused sampled pipeline for #{@current_stage} command #{step}"
      end

      @passes[step] << {
        stage:    @current_stage,
        layer:    @current_layer,
        pipeline: @current_pipeline_names.join("|"),
        calls:    @current_calls,
      }
    end

    private def abandon_current : Nil
      return if @current_encoder.null?
      encoder = @current_encoder
      @current_encoder = Pointer(Void).null
      MetalDispatchFFI.encoder_end_encoding(encoder)
    end
  end
end

# These hooks exist only in the standalone stage-capture executable. When the
# scope is inactive every method continues through its original implementation.
module ML::Metal
  struct ComputeEncoder
    def set_pipeline(pipeline : ComputePipeline) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.select(@cmd_buffer, @encoder, pipeline.name)
      end
      previous_def
    end

    def set_buffer(buffer : MetalBuffer, index : Int32, access : BufferAccess = BufferAccess::Read,
                   offset : Int64 = 0, length : Int64 = -1, partition : Int32 = -1) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.route(@cmd_buffer)
      end
      previous_def
    end

    def set_bytes(data : Pointer(Void), length : Int32, index : Int32) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.route(@cmd_buffer)
      end
      previous_def
    end

    def set_threadgroup_memory(length : Int32, index : Int32) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.route(@cmd_buffer)
      end
      previous_def
    end

    def memory_barrier : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.route(@cmd_buffer)
      end
      previous_def
    end

    def dispatch(grid_size : {Int32, Int32, Int32}, threadgroup_size : {Int32, Int32, Int32}) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.dispatch(@cmd_buffer)
      end
      previous_def
    end

    def dispatch_threadgroups(threadgroup_count : {Int32, Int32, Int32}, threadgroup_size : {Int32, Int32, Int32}) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.dispatch(@cmd_buffer)
      end
      previous_def
    end

    def dispatch_threadgroups_indirect(indirect_buffer : ML::MetalBuffer, offset : Int64,
                                       threadgroup_size : {Int32, Int32, Int32}) : self
      if capture = Dory2Reference::G32::StageCapture.active
        @encoder = capture.dispatch(@cmd_buffer)
      end
      previous_def
    end

    def end_encoding : Nil
      if capture = Dory2Reference::G32::StageCapture.active
        return if capture.end_encoding(@cmd_buffer)
      end
      previous_def
    end
  end
end
