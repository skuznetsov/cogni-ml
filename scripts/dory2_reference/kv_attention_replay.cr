# Replay production Dory2 attention over captured final queries and FP16 KV
# rows. The benchmark deliberately starts from the already reconstructed FP16
# slots; it does not time or report any KV codec work.
#
# Usage: kv_attention_replay FOLDER [--reps N] [--chunk-steps N]
#        [--target-gpu-ms N] [--batches N] [--validate-only]
#
# FOLDER contains slot2.kv/slot3.kv/slot4.kv, each 4096 token-major rows of
# [K:8x128,V:8x128] FP16, and matching .q files of [steps,24,128] Float32.
# Each query row is paired with the corresponding final KV row at 4096-steps+i.
#
# A replay file is raw concatenated Float32 attention output before the output
# projection. Timed samples include the production FP16 cache append and
# attention dispatches. They do not include model projections or a codec.
require "json"
require "option_parser"
require "../../src/ml/models/dory2/metal/ops"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private alias View = ML::Dory2::View

private CONTEXT      =  4096
private KV_WIDTH     =  1024
private KV_ROW_BYTES =  4096
private Q_WIDTH      =  3072
private INPUT_STRIDE = 11264
private SLOT_IDS     = {2, 3, 4}
private MAX_BATCHES  = 4096

private def raw_ns : Int64
  unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
    raise RuntimeError.from_errno("clock_gettime")
  end
  stamp.tv_sec.to_i64 * 1_000_000_000_i64 + stamp.tv_nsec.to_i64
end

private def u16_le(data : Bytes, offset : Int32) : UInt16
  data[offset].to_u16 | (data[offset + 1].to_u16 << 8)
end

private def u32_le(data : Bytes, offset : Int32) : UInt32
  data[offset].to_u32 |
    (data[offset + 1].to_u32 << 8) |
    (data[offset + 2].to_u32 << 16) |
    (data[offset + 3].to_u32 << 24)
end

private def f32_le(data : Bytes, offset : Int32) : Float32
  u32_le(data, offset).unsafe_as(Float32)
end

private def half_to_float(bits : UInt16) : Float32
  raw = bits.to_u32
  sign = (raw & 0x8000_u32) << 16
  exponent = (raw >> 10) & 0x1f_u32
  mantissa = raw & 0x03ff_u32

  if exponent == 0
    return sign.unsafe_as(Float32) if mantissa == 0
    unbiased = -14
    while (mantissa & 0x0400_u32) == 0
      mantissa <<= 1
      unbiased -= 1
    end
    mantissa &= 0x03ff_u32
    ((sign | ((unbiased + 127).to_u32 << 23)) | (mantissa << 13)).unsafe_as(Float32)
  elsif exponent == 0x1f_u32
    (sign | 0x7f80_0000_u32 | (mantissa << 13)).unsafe_as(Float32)
  else
    (sign | ((exponent + 112_u32) << 23) | (mantissa << 13)).unsafe_as(Float32)
  end
end

private class SlotInput
  getter slot : Int32
  getter steps : Int32
  getter kv : String
  getter queries : String

  def initialize(@slot : Int32, @steps : Int32, @kv : String, @queries : String)
  end

  def validate_values! : Nil
    kv_bytes = @kv.to_slice
    q_bytes = @queries.to_slice
    (CONTEXT * KV_WIDTH * 2).times do |index|
      value = half_to_float(u16_le(kv_bytes, index * 2))
      raise "slot#{@slot}.kv contains nonfinite FP16 at element #{index}" unless value.finite?
    end
    (@steps * Q_WIDTH).times do |index|
      value = f32_le(q_bytes, index * 4)
      raise "slot#{@slot}.q contains nonfinite Float32 at element #{index}" unless value.finite?
    end
  end
end

private def load_slot_input(folder : String, slot : Int32) : SlotInput
  kv_path = File.join(folder, "slot#{slot}.kv")
  q_path = File.join(folder, "slot#{slot}.q")
  raise "Missing input file #{kv_path}" unless File.file?(kv_path)
  raise "Missing input file #{q_path}" unless File.file?(q_path)

  kv = File.read(kv_path)
  expected_kv_bytes = CONTEXT * KV_ROW_BYTES
  raise "slot#{slot}.kv must be exactly #{expected_kv_bytes} bytes" unless kv.bytesize == expected_kv_bytes

  queries = File.read(q_path)
  query_row_bytes = Q_WIDTH * 4
  unless queries.bytesize > 0 && queries.bytesize % query_row_bytes == 0
    raise "slot#{slot}.q must contain one or more complete Float32 [24,128] rows"
  end
  steps = queries.bytesize // query_row_bytes
  raise "slot#{slot}.q has more rows than the 4096-position cache" unless steps.in?(1..CONTEXT)
  SlotInput.new(slot, steps, kv, queries)
end

private class SlotWork
  getter slot : Int32
  getter steps : Int32
  getter qs : Array(Dory::Rows)
  getter ks : Array(Dory::Rows)
  getter vs : Array(Dory::Rows)
  getter outputs : Array(Dory::Rows)

  @cache : ML::MetalBuffer? = nil
  @input : ML::MetalBuffer? = nil
  @output : ML::MetalBuffer? = nil
  @closed = false

  def initialize(input : SlotInput)
    @slot = input.slot
    @steps = input.steps
    @qs = [] of Dory::Rows
    @ks = [] of Dory::Rows
    @vs = [] of Dory::Rows
    @outputs = [] of Dory::Rows

    begin
      @cache = ML::MetalBuffer.new(CONTEXT.to_i64 * KV_ROW_BYTES, ML::StorageMode::Private)
      @input = ML::MetalBuffer.new(@steps.to_i64 * INPUT_STRIDE * 4, ML::StorageMode::Shared)
      @output = ML::MetalBuffer.new(@steps.to_i64 * Q_WIDTH * 4, ML::StorageMode::Shared)
      copy_prefix(input.kv)
      stage_inputs(input)
    rescue ex
      close
      raise ex
    end
  end

  def cache_view : View
    View.new(cache)
  end

  def cache : ML::MetalBuffer
    @cache.not_nil!
  end

  def input_buffer : ML::MetalBuffer
    @input.not_nil!
  end

  def output_buffer : ML::MetalBuffer
    @output.not_nil!
  end

  def output_hash : String
    words = output_buffer.contents.as(UInt32*)
    count = @steps * Q_WIDTH
    hash = 0xcbf2_9ce4_8422_2325_u64
    count.times do |index|
      bits = words[index]
      value = bits.unsafe_as(Float32)
      raise "slot#{@slot} attention output is nonfinite or unwritten at #{index}" unless value.finite?
      hash = (hash ^ bits.to_u64) &* 0x100_0000_01b3_u64
    end
    hash.to_s(16)
  end

  def write_replay(folder : String) : Nil
    path = File.join(folder, "slot#{@slot}.replay")
    bytes = @steps.to_i64 * Q_WIDTH * 4
    File.open(path, "wb") do |file|
      file.write(output_buffer.contents.as(UInt8*).to_slice(bytes.to_i))
    end
  end

  def close : Nil
    return if @closed
    @closed = true
    @output.try &.release
    @input.try &.release
    @cache.try &.release
  end

  private def copy_prefix(kv : String) : Nil
    prefix_rows = CONTEXT - @steps
    return if prefix_rows == 0
    staging = ML::MetalBuffer.new(kv.bytesize.to_i64, ML::StorageMode::Shared)
    begin
      Bytes.new(staging.contents.as(UInt8*), kv.bytesize).copy_from(kv.to_slice)
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(staging, 0, cache, 0, prefix_rows * KV_ROW_BYTES)
      end
    ensure
      staging.release
    end
  end

  private def stage_inputs(input : SlotInput) : Nil
    q_bytes = input.queries.to_slice
    kv_bytes = input.kv.to_slice
    staged = input_buffer.contents.as(Float32*)
    sentinel = output_buffer.contents.as(UInt32*)
    (@steps * Q_WIDTH).times { |index| sentinel[index] = UInt32::MAX }
    first_position = CONTEXT - @steps

    @steps.times do |step|
      row = step * INPUT_STRIDE
      q_offset = step * Q_WIDTH * 4
      Q_WIDTH.times do |channel|
        staged[row + channel] = f32_le(q_bytes, q_offset + channel * 4)
      end

      kv_offset = (first_position + step) * KV_ROW_BYTES
      KV_WIDTH.times do |channel|
        key = half_to_float(u16_le(kv_bytes, kv_offset + channel * 2))
        value = half_to_float(u16_le(kv_bytes, kv_offset + (KV_WIDTH + channel) * 2))
        staged[row + Q_WIDTH + channel] = key
        staged[row + Q_WIDTH + KV_WIDTH + channel] = value
      end

      base_bytes = row.to_i64 * 4
      @qs << Dory::Rows.new(View.new(input_buffer, base_bytes, Q_WIDTH.to_i64 * 4), 1, Q_WIDTH, INPUT_STRIDE)
      @ks << Dory::Rows.new(View.new(input_buffer, base_bytes + Q_WIDTH * 4, KV_WIDTH.to_i64 * 4), 1, KV_WIDTH, INPUT_STRIDE)
      @vs << Dory::Rows.new(View.new(input_buffer, base_bytes + (Q_WIDTH + KV_WIDTH) * 4, KV_WIDTH.to_i64 * 4), 1, KV_WIDTH, INPUT_STRIDE)
      @outputs << Dory::Rows.new(View.new(output_buffer, step.to_i64 * Q_WIDTH * 4, Q_WIDTH.to_i64 * 4),
        1, Q_WIDTH, Q_WIDTH)
    end
  end
end

private def encode_chunk(weights : Dory::Weights, scratch : View, works : Array(SlotWork), first : Int32,
                         last : Int32, passes : Int32) : ML::Metal::CommandBuffer
  cmd = ML::Metal::CommandBuffer.new
  begin
    enc = ML::Metal::ComputeEncoder.new(cmd)
    begin
      op = Dory::Ops.new(enc, weights)
      passes.times do
        works.each do |work|
          first.upto(last - 1) do |step|
            pos = CONTEXT - work.steps + step
            op.attention(work.qs[step], work.ks[step], work.vs[step], work.cache_view,
              pos, work.outputs[step], scratch)
          end
        end
      end
    ensure
      enc.end_encoding
    end
  rescue ex
    cmd.discard
    raise ex
  end
  cmd
end

private def each_chunk(steps : Int32, chunk_steps : Int32, &block : Int32, Int32 ->) : Nil
  first = 0
  while first < steps
    last = Math.min(steps, first + chunk_steps)
    yield first, last
    first = last
  end
end

private def execute_batch(weights : Dory::Weights, scratch : View, works : Array(SlotWork), chunk_steps : Int32,
                          passes_per_command : Int32, batches : Int32) : Float64
  # Attention has no state beyond KV. Repeating a query chunk in place is
  # equivalent to full suffix passes because each row sees only its causal
  # prefix, and every append writes the same captured FP16 row at the same pos.
  gpu_seconds = 0.0
  each_chunk(works.first.steps, chunk_steps) do |first, last|
    remaining = batches
    while remaining > 0
      passes = Math.min(remaining, passes_per_command)
      cmd = encode_chunk(weights, scratch, works, first, last, passes)
      gpu_seconds += cmd.commit_and_wait_gpu_elapsed_seconds
      remaining -= passes
    end
  end
  gpu_seconds
end

private def run_guard : Nil
  return unless guard = ENV["DORY2_G32_GUARD"]?
  status = Process.run("python3", ["-B", guard], input: Process::Redirect::Close,
    output: STDERR, error: STDERR)
  raise "DORY2_G32_GUARD failed with status #{status.exit_code}" unless status.success?
end

private def parse_positive(value : String, option : String, range : Range(Int32, Int32)) : Int32
  parsed = value.to_i?
  raise ArgumentError.new("#{option} must be an integer in #{range}") unless parsed && parsed.in?(range)
  parsed
end

STDOUT.sync = true
folder = ""
reps = 3
chunk_steps = 32
target_gpu_ms = 1000.0
explicit_batches : Int32? = nil
validate_only = false

parser = OptionParser.new do |p|
  p.banner = "Usage: kv_attention_replay FOLDER [options]"
  p.on("--reps N", "Measured repeats (default 3)") { |v| reps = parse_positive(v, "--reps", 1..100) }
  p.on("--chunk-steps N", "Suffix rows encoded per bounded command (default 32)") do |v|
    chunk_steps = parse_positive(v, "--chunk-steps", 1..128)
  end
  p.on("--target-gpu-ms N", "Target summed GPU duration per repeat (default 1000)") do |v|
    target_gpu_ms = v.to_f64? || raise ArgumentError.new("--target-gpu-ms must be a number")
  end
  p.on("--batches N", "Use this many identical suffix replays per measured repeat") do |v|
    explicit_batches = parse_positive(v, "--batches", 1..MAX_BATCHES)
  end
  p.on("--validate-only", "Check input file shapes and finite values without Metal") { validate_only = true }
  p.on("-h", "--help", "Show this help") { puts p; exit }
  p.invalid_option { |v| raise ArgumentError.new("Unknown option #{v}") }
end

begin
  parser.parse
  folder = ARGV.shift? || raise ArgumentError.new(parser.to_s)
  raise ArgumentError.new("Unexpected positional arguments") unless ARGV.empty?
  raise ArgumentError.new("FOLDER must be a directory") unless Dir.exists?(folder)
  raise ArgumentError.new("Expected 1..100 repeats") unless reps.in?(1..100)
  raise ArgumentError.new("Expected target GPU duration in 100..60000 ms") unless target_gpu_ms.in?(100.0..60_000.0)

  inputs = [] of SlotInput
  SLOT_IDS.each { |slot| inputs << load_slot_input(folder, slot) }
  steps = inputs.first.steps
  raise ArgumentError.new("All slot query files must have the same step count") unless inputs.all? { |input| input.steps == steps }
  inputs.each(&.validate_values!)

  if validate_only
    puts({event: "validated", context: CONTEXT, slots: SLOT_IDS, steps: steps,
          kv_bytes_per_slot: CONTEXT * KV_ROW_BYTES, query_bytes_per_slot: steps * Q_WIDTH * 4,
          replay_bytes_per_slot: steps * Q_WIDTH * 4, kv_format: "fp16", query_format: "float32"}.to_json)
    exit
  end

  model = ENV["DORY2_Q4_GGUF"]? || raise ArgumentError.new("DORY2_Q4_GGUF must name the Dory2 model for production Ops")
  lease = ML::Metal::ProcessLease.acquire
  works = [] of SlotWork
  begin
    weights = Dory::Weights.new(model)
    begin
      works = inputs.map { |input| SlotWork.new(input) }
      inputs.clear

      scratch_rows = Dory::Ops.attention_scratch_rows(CONTEXT, 1)
      scratch_buffer = ML::MetalBuffer.new(
        Dory::Ops::ATTENTION_PARTIAL_FLOATS.to_i64 * scratch_rows * 4, ML::StorageMode::Private)
      begin
        scratch = View.new(scratch_buffer)
        # Compile the production kernels and create the three replay outputs.
        run_guard
        warmup_gpu_seconds = execute_batch(weights, scratch, works, chunk_steps, 1, 1)
        raise "Warmup returned invalid GPU duration" unless warmup_gpu_seconds.finite? && warmup_gpu_seconds > 0
        hashes = works.to_h { |work| {work.slot, work.output_hash} }
        works.each { |work| work.write_replay(folder) }
        puts({event: "replay", context: CONTEXT, slots: SLOT_IDS, steps: steps,
              output: "slot{2,3,4}.replay", output_format: "float32", output_stage: "pre_output_projection",
              kv_format: "fp16", codec_included: false, warmup_gpu_seconds: warmup_gpu_seconds,
              output_hashes: hashes}.to_json)

        run_guard
        calibration_start = raw_ns
        calibration_gpu_seconds = execute_batch(weights, scratch, works, chunk_steps, 1, 1)
        calibration_end = raw_ns
        raise "Calibration returned invalid GPU duration" unless calibration_gpu_seconds.finite? && calibration_gpu_seconds > 0
        batches = if override = explicit_batches
                    override
                  else
                    (target_gpu_ms / (calibration_gpu_seconds * 1000.0)).ceil.to_i.clamp(1, MAX_BATCHES)
                  end
        predicted_gpu_ms = calibration_gpu_seconds * 1000.0 * batches
        target_reached = predicted_gpu_ms >= target_gpu_ms
        puts({event: "calibration", start_ns: calibration_start, end_ns: calibration_end,
              gpu_seconds: calibration_gpu_seconds, batches_per_repeat: batches,
              predicted_gpu_ms: predicted_gpu_ms, target_gpu_ms: target_gpu_ms, target_reached: target_reached,
              chunk_steps: chunk_steps, passes_per_command: 4}.to_json)

        reps.times do |rep|
          run_guard
          start = raw_ns
          gpu_seconds = execute_batch(weights, scratch, works, chunk_steps, 4, batches)
          finish = raw_ns
          raise "Invalid timed GPU or host duration" unless gpu_seconds.finite? && gpu_seconds > 0 && finish > start
          observed_hashes = works.to_h { |work| {work.slot, work.output_hash} }
          raise "Attention output changed during timing" unless observed_hashes == hashes
          puts({event: "sample", repeat: rep + 1, start_ns: start, end_ns: finish,
                host_ms: (finish - start).to_f64 / 1_000_000.0, gpu_seconds: gpu_seconds,
                gpu_ms: gpu_seconds * 1000.0, batches: batches, slots: SLOT_IDS,
                query_rows_per_slot: steps, attention_calls: batches * steps * SLOT_IDS.size,
                chunk_steps: chunk_steps, passes_per_command: 4,
                operation: "fp16_cache_append_plus_attention", kv_format: "fp16",
                codec_included: false, output_hashes: observed_hashes}.to_json)
        end
      ensure
        scratch_buffer.release
      end
    ensure
      weights.close
    end
  ensure
    works.each(&.close)
    lease.close
  end
rescue ex
  STDERR.puts "kv_attention_replay: #{ex.message}"
  exit 1
end
