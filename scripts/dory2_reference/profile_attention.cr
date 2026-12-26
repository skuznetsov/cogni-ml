# Standalone full-attention microprofile. The model supplies the production Ops
# owner. No projection weights or model layers run. One private FP16 KV cache
# holds at most 262144 positions (1 GiB). Paired TG adds a packed copy
# of its cold prefix. Inputs and outputs are synthetic.
#
# Build with the same bridge and release flags as scripts/build_dory2.sh.
# The sample's GPU time includes KV append, attention and any split/merge.
# Its raw-clock interval brackets command commit through completed GPU wait.
require "option_parser"
require "../../src/ml/models/dory2/metal/p8_attention"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private alias View = ML::Dory2::View

private CACHE_ROW_BYTES = Dory::Ops::KV_BYTES_PER_TOKEN
private INPUT_STRIDE    = 11264
private OUTPUT_WIDTH    =  3072
private GUARD_BYTES     =   256
private MAX_CONTEXT     = ML::Dory2::Config::CONTEXT_4B
private MAX_CALLS       = 16384

private def raw_ms : Float64
  unless LibC.clock_gettime(LibC::CLOCK_MONOTONIC_RAW, out stamp) == 0
    raise RuntimeError.from_errno("clock_gettime")
  end
  stamp.tv_sec.to_f64 * 1000.0 + stamp.tv_nsec.to_f64 / 1_000_000.0
end

# An avalanche hash assigns a stable normal FP16 value in [-1,-0.5] or
# [0.5,1) to every (position, channel). Both cache initialization and the
# FP32 K/V inputs use this function, so repeated appends preserve the cache.
private def half_bits(index : UInt32) : UInt16
  x = index ^ 0xa511_e9b3_u32
  x ^= x >> 16
  x = x &* 0x7feb_352d_u32
  x ^= x >> 15
  x = x &* 0x846c_a68b_u32
  x ^= x >> 16
  (0x3800_u32 | (x & 0x83ff_u32)).to_u16
end

private def half_as_float(bits : UInt16) : Float32
  (((bits.to_u32 & 0x8000_u32) << 16) |
    0x3f00_0000_u32 | ((bits.to_u32 & 0x03ff_u32) << 13)).unsafe_as(Float32)
end

# Populate the private cache through a reusable 4 MiB shared staging buffer.
# Only the staging chunk is duplicated. The entire prefix is initialized.
private def fill_cache(cache : ML::MetalBuffer, positions : Int32) : Nil
  block_rows = 1024
  staging = ML::MetalBuffer.new(block_rows.to_i64 * CACHE_ROW_BYTES, ML::StorageMode::Shared)
  begin
    dest = staging.contents.as(UInt16*)
    pos = 0
    while pos < positions
      rows = Math.min(block_rows, positions - pos)
      count = rows * 2048
      first = pos.to_u32 * 2048_u32
      count.times { |i| dest[i] = half_bits(first + i.to_u32) }
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(staging, 0, cache, pos * CACHE_ROW_BYTES, rows * CACHE_ROW_BYTES)
      end
      pos += rows
    end
  ensure
    staging.release
  end
end

# The production API expects Q/K/V as column views of the packed projection.
# PP ends at the requested context length, and TG uses its final position.
private class AttentionCase
  getter rows : Int32
  getter pos : Int32
  getter prefix : Dory::P8Prefix?
  getter q : Dory::Rows
  getter k : Dory::Rows
  getter v : Dory::Rows
  getter out_rows : Dory::Rows

  @input : ML::MetalBuffer
  @output : ML::MetalBuffer
  @witness : ML::MetalBuffer

  def initialize(size : Int32, @rows : Int32, @prefix : Dory::P8Prefix?)
    @pos = size - @rows
    @input = ML::MetalBuffer.new(@rows.to_i64 * INPUT_STRIDE * 4, ML::StorageMode::Shared)
    output_bytes = @rows.to_i64 * OUTPUT_WIDTH * 4 + 2 * GUARD_BYTES
    @output = ML::MetalBuffer.new(output_bytes, ML::StorageMode::Private)
    @witness = ML::MetalBuffer.new(output_bytes, ML::StorageMode::Shared)
    packed = @input.contents.as(Float32*)
    @rows.times do |row|
      position = @pos + row
      base = row * INPUT_STRIDE
      OUTPUT_WIDTH.times do |col|
        # Independent queries, scaled to keep softmax nondegenerate.
        index = 0x8000_0000_u32 | (position.to_u32 * OUTPUT_WIDTH.to_u32 + col.to_u32)
        packed[base + col] = half_as_float(half_bits(index)) * 0.5_f32
      end
      2048.times do |col|
        index = position.to_u32 * 2048_u32 + col.to_u32
        packed[base + OUTPUT_WIDTH + col] = half_as_float(half_bits(index))
      end
    end
    storage = View.new(@input)
    @q = Dory::Rows.new(storage.slice(0, (@rows - 1) * INPUT_STRIDE + 3072), @rows, 3072, INPUT_STRIDE)
    @k = Dory::Rows.new(storage.slice(3072, (@rows - 1) * INPUT_STRIDE + 1024), @rows, 1024, INPUT_STRIDE)
    @v = Dory::Rows.new(storage.slice(4096, (@rows - 1) * INPUT_STRIDE + 1024), @rows, 1024, INPUT_STRIDE)
    @out_rows = Dory::Rows.new(
      View.new(@output, GUARD_BYTES.to_i64, @rows.to_i64 * OUTPUT_WIDTH * 4),
      @rows, OUTPUT_WIDTH, OUTPUT_WIDTH)
  end

  # A NaN sentinel detects unwritten output rows as well as writes into the
  # prefix/suffix guards. This is outside the measured command.
  def reset_output : Nil
    ML::Metal::Dispatch.execute_blit do |blit|
      blit.fill_buffer(@output, 0xff_u8, 0, @output.size.to_i32)
    end
  end

  def check : UInt64
    ML::Metal::Dispatch.execute_blit do |blit|
      blit.copy_buffer(@output, 0, @witness, 0, @output.size.to_i32)
    end
    words = @witness.contents.as(UInt32*)
    guard_words = GUARD_BYTES // 4
    guard_words.times do |i|
      unless words[i] == UInt32::MAX && words[guard_words + @rows * OUTPUT_WIDTH + i] == UInt32::MAX
        raise "Attention output guard changed"
      end
    end
    hash = 0xcbf2_9ce4_8422_2325_u64
    (@rows * OUTPUT_WIDTH).times do |i|
      bits = words[guard_words + i]
      raise "Attention produced nonfinite or unwritten output at #{i}" unless bits.unsafe_as(Float32).finite?
      hash = (hash ^ bits.to_u64) &* 0x100_0000_01b3_u64
    end
    hash
  end

  def close : Nil
    @witness.release
    @output.release
    @input.release
  end
end

# Encode before the clock and hook. Default compute encoding is serial, as in
# production. Every call appends the same K/V and recomputes the same queries.
private def encode(weights : Dory::Weights, work : AttentionCase, cache : View, scratch : View,
                   calls : Int32) : ML::Metal::CommandBuffer
  cmd = ML::Metal::CommandBuffer.new
  begin
    enc = ML::Metal::ComputeEncoder.new(cmd)
    begin
      op = Dory::Ops.new(enc, weights)
      if prefix = work.prefix
        hot = cache.slice(prefix.rows * 1024, (work.pos + 1 - prefix.rows) * 1024)
        calls.times { op.attention_p8(work.q, work.k, work.v, hot, prefix, work.pos, work.out_rows, scratch) }
      else
        calls.times { op.attention(work.q, work.k, work.v, cache, work.pos, work.out_rows, scratch) }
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

private record Timing, start_ms : Float64, end_ms : Float64, gpu_ms : Float64 do
  def wall_ms : Float64
    end_ms - start_ms
  end
end

private def execute(cmd : ML::Metal::CommandBuffer) : Timing
  start = raw_ms
  gpu = cmd.commit_and_wait_gpu_elapsed_seconds * 1000.0
  finish = raw_ms
  raise "Invalid GPU or host duration" unless gpu.finite? && gpu > 0 && finish > start
  Timing.new(start, finish, gpu)
end

# Grow in bounded steps until a substantial measurement predicts the target.
# A single invocation can exceed the target for a large PP block. Report that
# honestly and allow the caller to reduce --rows.
private def calibrate(weights : Dory::Weights, work : AttentionCase, cache : View, scratch : View,
                      target_ms : Float64) : Int32
  calls = 1
  12.times do
    work.reset_output
    t = execute(encode(weights, work, cache, scratch, calls))
    puts "calibration rows=#{work.rows} calls=#{calls} gpu_ms=#{t.gpu_ms.round(3)}"
    return calls if t.gpu_ms.in?(700.0..1300.0)
    return calls if (calls == MAX_CALLS && t.gpu_ms < 700.0) || (calls == 1 && t.gpu_ms > 1300.0)
    factor = (target_ms / t.gpu_ms).clamp(0.25, 8.0)
    next_calls = (calls * factor).round.to_i32.clamp(1, MAX_CALLS)
    return calls if next_calls == calls
    calls = next_calls
  end
  calls
end

private def run_case(weights : Dory::Weights, cache : View, scratch : View, phase : String, size : Int32,
                     rows : Int32, reps : Int32, hook : String?, target_ms : Float64,
                     prefix : Dory::P8Prefix? = nil) : Nil
  work = AttentionCase.new(size, rows, prefix)
  begin
    calls = calibrate(weights, work, cache, scratch, target_ms)
    # Number of causal query/key pairs per head per invocation.
    pairs = rows.to_i64 * size - rows.to_i64 * (rows - 1) // 2
    reps.times do |rep|
      work.reset_output
      cmd = encode(weights, work, cache, scratch, calls)
      begin
        if path = hook
          status = Process.run(path, input: Process::Redirect::Close,
            output: Process::Redirect::Close, error: Process::Redirect::Close)
          raise "Pre-sample hook failed with status #{status.exit_code}" unless status.success?
        end
      rescue ex
        cmd.discard
        raise ex
      end
      timing = execute(cmd)
      checksum = work.check
      puts "sample phase=#{phase} size=#{size} rows=#{rows} rep=#{rep + 1} calls=#{calls} " \
           "query_rows=#{rows.to_i64 * calls} pairs_per_head=#{pairs * calls} heads=24 " \
           "start_ms=#{timing.start_ms} end_ms=#{timing.end_ms} gpu_ms=#{timing.gpu_ms.round(3)} " \
           "wall_ms=#{timing.wall_ms.round(3)} checksum=#{checksum.to_s(16)}"
    end
  ensure
    work.close
  end
end

STDOUT.sync = true
model = ""
sizes = [4096, 16384, 65536, 131072, 262144]
rows, reps = 128, 3
phase = "both"
p8_hot : Int32? = nil
p8_refine = false
p8_wide = false
hook : String? = nil
target_ms = 1000.0
parser = OptionParser.new do |p|
  p.banner = "Usage: profile_attention --model FILE [options]"
  p.on("--model FILE", "Dory2 GGUF used to construct production Ops") { |v| model = v }
  p.on("--sizes LIST", "Context lengths, comma-separated (default 4096,16384,65536,131072,262144)") do |v|
    sizes = v.split(',').map { |s| s.to_i }
  end
  p.on("--rows N", "PP query rows, multiple of 32 in 32..2048 (default 128)") { |v| rows = v.to_i }
  p.on("--reps N", "Measured repetitions per case (default 3)") { |v| reps = v.to_i }
  p.on("--phase MODE", "pp, tg or both (default both)") { |v| phase = v }
  p.on("--p8-hot N", "Pair TG with native P8-tail and N prior FP16 rows") { |v| p8_hot = v.to_i }
  p.on("--p8-refine", "Use spare P8 exception records for large rounding errors") { p8_refine = true }
  p.on("--p8-wide", "Force the 160-byte P8 head layout on the same input") { p8_wide = true }
  p.on("--hook FILE", "Absolute executable path run before each measured sample") { |v| hook = v }
  p.on("--target-ms N", "Calibration target GPU ms (700..1300, default 1000)") { |v| target_ms = v.to_f64 }
  p.on("-h", "--help", "Show help") { puts p; exit }
  p.invalid_option { |v| raise ArgumentError.new("Unknown option #{v}") }
  p.unknown_args { |before, after| raise ArgumentError.new("Unexpected arguments") unless before.empty? && after.empty? }
end
begin
  parser.parse
  raise ArgumentError.new(parser.to_s) if model.empty?
  raise ArgumentError.new("Expected 32..2048 PP rows, aligned to 32") unless rows.in?(32..2048) && rows % 32 == 0
  raise ArgumentError.new("Invalid context sizes") unless !sizes.empty? && sizes == sizes.sort.uniq &&
                                                          sizes.all? { |n| n >= Math.max(128, rows) && n <= MAX_CONTEXT }
  raise ArgumentError.new("Expected 1..100 reps") unless reps.in?(1..100)
  raise ArgumentError.new("Expected pp, tg or both") unless phase.in?({"pp", "tg", "both"})
  raise ArgumentError.new("Expected target in 700..1300 ms") unless target_ms.in?(700.0..1300.0)
  if path = hook
    raise ArgumentError.new("Hook must be an absolute executable file") unless path.starts_with?("/") && File.file?(path) && File::Info.executable?(path)
  end

  raise ArgumentError.new("--p8-wide requires --p8-hot") if p8_wide && p8_hot.nil?
  raise ArgumentError.new("--p8-refine requires --p8-hot") if p8_refine && p8_hot.nil?
  if hot = p8_hot
    unless phase == "tg" && hot.in?(0...(sizes.first - 1)) && sizes.first > Dory::Ops::ATTENTION_SPLIT_MIN_POS
      raise ArgumentError.new("P8 requires TG with a nonempty cold prefix and a valid hot length")
    end
  end
  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = Dory::Weights.new(model)
    begin
      max_size = sizes.last
      cache_buffer = ML::MetalBuffer.new(max_size.to_i64 * CACHE_ROW_BYTES, ML::StorageMode::Private)
      begin
        cache = View.new(cache_buffer)
        planes = Dory::Ops.attention_scratch_rows(sizes.max, rows)
        scratch_buffer = ML::MetalBuffer.new(Dory::Ops::ATTENTION_PARTIAL_FLOATS.to_i64 * planes * 4, ML::StorageMode::Private)
        begin
          scratch = View.new(scratch_buffer)
          puts "setup cache_positions=#{max_size} cache_bytes=#{cache.size} cache=f16/private heads=24 " \
               "timing=command_gpu_elapsed raw_clock=CLOCK_MONOTONIC_RAW"
          fill_cache(cache_buffer, max_size)
          stride = p8_wide ? Dory::P8Codec::ROW_BYTES : Dory::P8Codec::COMPACT_ROW_BYTES
          if hot = p8_hot
            levels = ML::MetalBuffer.from_array(Dory::P8Codec.levels)
            cold = ML::MetalBuffer.new((max_size - 1 - hot).to_i64 * stride)
            start = Time.instant
            Dory::P8Prefix.new(View.new(cold), View.new(levels), compact: !p8_wide).pack_from!(cache, refine: p8_refine)
            puts "p8_hot=#{hot} packed_bytes=#{cold.size} pack_ms=#{(Time.instant - start).total_milliseconds.round(3)}"
          end
          sizes.each do |size|
            if phase != "tg"
              run_case(weights, cache, scratch, "pp", size, rows, reps, hook, target_ms)
            end
            if phase != "pp"
              run_case(weights, cache, scratch, "tg", size, 1, reps, hook, target_ms)
              if hot = p8_hot
                bytes = (size - 1 - hot).to_i64 * stride
                prefix = Dory::P8Prefix.new(View.new(cold.not_nil!, 0_i64, bytes), View.new(levels.not_nil!),
                  compact: !p8_wide, refined: p8_refine)
                label = p8_wide ? "tg-p8-wide" : "tg-p8"
                label += "-refined" if p8_refine
                run_case(weights, cache, scratch, label, size, 1, reps, hook, target_ms, prefix)
              end
            end
          end
        ensure
          levels.try &.release
          cold.try &.release
          scratch_buffer.release
        end
      ensure
        cache_buffer.release
      end
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "profile_attention: #{ex.message}"
  exit 1
end
