# Compiled only into the benchmark runner. A pass collects Metal's passive
# command-buffer timestamps without inserting encoders, barriers, or waits.
class BenchmarkWarmupProfile
  class_property current : self? = nil

  record Command, stage : Symbol, interval : Tuple(Float64, Float64)?
  record Stage, gpu_ms : Float64?, command_buffers : Int32, untimed_command_buffers : Int32 do
    include JSON::Serializable
  end
  record Phase, wall_ms : Float64, gpu_ms : Float64?, gpu_busy_pct : Float64?,
    uncovered_ms : Float64?, stages : Hash(Symbol, Stage) do
    include JSON::Serializable
  end

  getter phase : Symbol = :prefill
  @commands = {:prefill => [] of Command, :decode => [] of Command}

  def decoding! : Nil
    @phase = :decode
  end

  def record(phase : Symbol, stage : Symbol, timeline : ML::Metal::CommandTimeline) : Nil
    interval = {timeline.gpu_start_s, timeline.gpu_end_s} if timeline.gpu_timing_valid
    @commands[phase] << Command.new(stage, interval)
  end

  def summary(prefill_ms : Float64, decode_ms : Float64?) : Hash(Symbol, Phase)
    phases = {:prefill => summarize(:prefill, prefill_ms)}
    phases[:decode] = summarize(:decode, decode_ms) if decode_ms
    phases
  end

  private def summarize(phase : Symbol, wall_ms : Float64) : Phase
    commands = @commands[phase]
    stages = commands.group_by(&.stage).transform_values do |group|
      Stage.new(gpu_ms(group), group.size, group.count(&.interval.nil?))
    end
    gpu = gpu_ms(commands)
    busy = gpu && wall_ms > 0 ? 100.0 * gpu / wall_ms : nil
    uncovered = wall_ms - gpu if gpu
    Phase.new(wall_ms, gpu, busy, uncovered, stages)
  end

  private def gpu_ms(commands : Array(Command)) : Float64?
    return nil if commands.empty? || commands.any?(&.interval.nil?)

    # Intervals can overlap when a model submits to multiple queues.
    last_end = 0.0
    seconds = 0.0
    commands.map(&.interval.not_nil!).sort!.each do |(start, finish)|
      seconds += Math.max(0.0, finish - Math.max(start, last_end))
      last_end = Math.max(last_end, finish)
    end
    seconds * 1_000.0
  end
end

class ML::Metal::CommandBuffer
  property benchmark_stage : Symbol = :target
  @benchmark_timing : {BenchmarkWarmupProfile, Symbol}?

  def commit : Nil
    if !committed? && (profile = BenchmarkWarmupProfile.current)
      @benchmark_timing = {profile, profile.phase}
      commit_with_timeline
    else
      previous_def
    end
  end

  def wait : Nil
    if !completed? && (timing = @benchmark_timing)
      profile, phase = timing
      wait_with_timeline { |timeline| profile.record(phase, @benchmark_stage, timeline) }
    else
      previous_def
    end
  end

  def commit_and_wait : Nil
    if BenchmarkWarmupProfile.current
      commit
      wait
    else
      previous_def
    end
  end
end
