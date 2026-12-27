require "../../src/ml/models/dory2/metal/queued"

module Dory2Reference::G32
  # Standalone, single-threaded diagnostic scope. The caller allocates the
  # capture before measuring and consumes the timelines after greedy returns.
  # Each entry corresponds to one completed command, including a discarded
  # suffix when greedy stops early. GPU timestamps use Metal's Mach clock.
  class CommandCapture
    @@active : CommandCapture?

    getter timelines : Array(ML::Metal::CommandTimeline)

    def initialize(@capacity : Int32)
      raise ArgumentError.new("Negative command capture capacity") if @capacity < 0
      @timelines = Array(ML::Metal::CommandTimeline).new(@capacity)
    end

    def self.active : CommandCapture?
      @@active
    end

    def run(&block : -> T) : T forall T
      raise "Nested command capture is unsupported" if @@active
      @timelines.clear
      @@active = self
      begin
        yield
      ensure
        @@active = nil
      end
    end

    def record(timeline : ML::Metal::CommandTimeline) : Nil
      raise "Command capture capacity exceeded" if @timelines.size >= @capacity
      @timelines << timeline
    end
  end
end

# Only executables explicitly requiring this file see these overrides.
# Commit and wait retain the same command ownership and synchronization as
# the ordinary path. Timeline reads occur after the existing completion wait.
module ML::Metal
  class CommandBuffer
    def commit : Nil
      if Dory2Reference::G32::CommandCapture.active
        commit_with_timeline
        nil
      else
        previous_def
      end
    end

    def wait_gpu_elapsed_seconds? : Float64?
      capture = Dory2Reference::G32::CommandCapture.active
      return previous_def unless capture
      return previous_def if @completed

      result = nil.as(CommandTimeline?)
      wait_with_timeline { |timeline| result = timeline; nil }
      timeline = result.not_nil!
      capture.record(timeline)

      # Match the elapsed-only API's availability rule. The richer timeline
      # separately certifies its host/GPU clock bounds with gpu_timing_valid.
      seconds = timeline.gpu_end_s - timeline.gpu_start_s
      if timeline.gpu_start_s > 0.0 && seconds.finite? && seconds > 0.0
        @gpu_elapsed_seconds = seconds
      end
      @gpu_elapsed_seconds
    end
  end
end
