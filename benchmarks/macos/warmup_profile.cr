# Compiled only into the benchmark runner. A pass collects Metal's passive
# command-buffer timestamps without inserting encoders, barriers, or waits.
class BenchmarkWarmupProfile
  class_property current : self? = nil

  alias Interval = Tuple(Float64, Float64)
  alias HostTiming = Tuple(BenchmarkWarmupProfile, Symbol, Time::Instant)

  record Command, stage : Symbol, interval : Interval?, commit : Interval
  record Stage, gpu_ms : Float64?, command_buffers : Int32, untimed_command_buffers : Int32 do
    include JSON::Serializable
  end
  record Phase, wall_ms : Float64, gpu_ms : Float64?, gpu_busy_pct : Float64?,
    uncovered_ms : Float64?, ple_read_ms : Float64, command_encode_ms : Float64,
    gpu_start_wait_ms : Float64?, first_gpu_start_wait_ms : Float64?, first_commit_ms : Float64?,
    stages : Hash(Symbol, Stage) do
    include JSON::Serializable
  end

  getter phase : Symbol = :prefill
  @commands = {:prefill => [] of Command, :decode => [] of Command}
  @ple_reads = {:prefill => [] of Interval, :decode => [] of Interval}
  @encodes = {:prefill => [] of Interval, :decode => [] of Interval}
  @origin = Time.instant
  @ple_lock = Thread::Mutex.new

  def self.start_host : HostTiming?
    if profile = current
      {profile, profile.phase, Time.instant}
    end
  end

  def self.finish_ple(timing : HostTiming) : Nil
    profile, phase, start = timing
    profile.record_ple(phase, start, Time.instant)
  end

  def self.finish_encode(timing : HostTiming) : Nil
    profile, phase, start = timing
    profile.record_encode(phase, start, Time.instant)
  end

  protected def record_ple(phase : Symbol, start : Time::Instant, finish : Time::Instant) : Nil
    interval = host_interval(start, finish)
    # Wide mmap and read-ahead workers share this profile. Their callers join
    # them before the phase can end, but their reads can overlap one another.
    @ple_lock.synchronize { @ple_reads[phase] << interval }
  end

  protected def record_encode(phase : Symbol, start : Time::Instant, finish : Time::Instant) : Nil
    @encodes[phase] << host_interval(start, finish)
  end

  private def host_interval(start : Time::Instant, finish : Time::Instant) : Interval
    {(start - @origin).total_seconds, (finish - @origin).total_seconds}
  end

  def decoding! : Nil
    @phase = :decode
  end

  def record(phase : Symbol, stage : Symbol, timeline : ML::Metal::CommandTimeline) : Nil
    interval = {timeline.gpu_start_s, timeline.gpu_end_s} if timeline.gpu_timing_valid
    commit = {timeline.host_before_commit_s, timeline.host_after_commit_s}
    @commands[phase] << Command.new(stage, interval, commit)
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
    first = commands.min_by? { |command| command.commit[0] }
    first_commit_ms = if first && first.commit[0] > 0.0 && first.commit[1] >= first.commit[0]
                        (first.commit[1] - first.commit[0]) * 1_000.0
                      end
    gpu_start_wait_ms = commands.sum { |command| start_wait_ms(command).not_nil! } if gpu
    Phase.new(wall_ms, gpu, busy, uncovered,
      union_ms(@ple_reads[phase]), union_ms(@encodes[phase]),
      gpu_start_wait_ms, first.try { |command| start_wait_ms(command) }, first_commit_ms, stages)
  end

  private def gpu_ms(commands : Array(Command)) : Float64?
    return nil if commands.empty? || commands.any?(&.interval.nil?)

    union_ms(commands.map(&.interval.not_nil!))
  end

  private def start_wait_ms(command : Command) : Float64?
    if interval = command.interval
      (interval[0] - command.commit[0]) * 1_000.0
    end
  end

  private def union_ms(intervals : Array(Interval)) : Float64
    last_end = 0.0
    seconds = 0.0
    intervals.sort.each do |(start, finish)|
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

struct ML::Metal::ComputeEncoder
  @benchmark_encode : BenchmarkWarmupProfile::HostTiming?

  def initialize(command_buffer : ML::Metal::CommandBuffer, concurrent : Bool = false)
    @benchmark_encode = BenchmarkWarmupProfile.start_host
    previous_def
  end

  def end_encoding : Nil
    previous_def
    if timing = @benchmark_encode
      BenchmarkWarmupProfile.finish_encode(timing)
      @benchmark_encode = nil
    end
  end
end

struct ML::Metal::BlitEncoder
  @benchmark_encode : BenchmarkWarmupProfile::HostTiming?

  def initialize(command_buffer : ML::Metal::CommandBuffer)
    @benchmark_encode = BenchmarkWarmupProfile.start_host
    previous_def
  end

  def end_encoding : Nil
    previous_def
    if timing = @benchmark_encode
      BenchmarkWarmupProfile.finish_encode(timing)
      @benchmark_encode = nil
    end
  end
end

class ML::GGUF::Qwen4::Checkpoint
  def gather_ple(tokens : Indexable(Int32), destination : Bytes, previous : Int32? = nil,
                 previous_previous : Int32? = nil) : {Int32?, Int32?}
    timing = BenchmarkWarmupProfile.start_host
    result = previous_def
    BenchmarkWarmupProfile.finish_ple(timing) if timing
    result
  end
end

struct ML::GGUF::Qwen4::Checkpoint::MappedPle
  def each_row(token : Int32, previous : Int32?, previous_previous : Int32?, &) : Nil
    # The block dereferences mmap bytes while dequantizing directly into the
    # destination. Measuring slice construction alone would miss page faults.
    timing = BenchmarkWarmupProfile.start_host
    previous_def { |row| yield row }
    BenchmarkWarmupProfile.finish_ple(timing) if timing
  end
end
