# Replay production Dory2 attention over captured final queries and FP16 KV
# rows, or compare packed cold-prefix replay modes with the same hot suffix.
#
# Usage: kv_attention_replay FOLDER [--reps N] [--chunk-steps N]
#        [--target-gpu-ms N] [--batches N]
#        [--packed-p8 | --tiled-p8 | --adaptive-p8 | --mixed-qbit | --delta-v]
#        [--second-visit] [--validate-only]
#
# FOLDER contains slot2/3/4 or --second-visit slot5/6/7 inputs. Each .kv file
# has 4096 token-major rows of [K:8x128,V:8x128] FP16 and each .q file has
# [steps,24,128] Float32.
# Each query row is paired with the corresponding final KV row at 4096-steps+i.
#
# Compressed modes require 3072 cold rows plus 1024 hot rows. A replay file is
# raw concatenated Float32 attention output before the output projection.
require "json"
require "option_parser"
require "../../src/ml/models/dory2/metal/p8_attention"
require "../../src/ml/metal/process_lease"
require "./kv_ap8_attention"
require "./kv_delta_attention"
require "./kv_mix_attention"

private alias Dory = ML::Dory2::Metal
private alias View = ML::Dory2::View
private alias KVAP8 = Dory2Reference::KVAP8Attention
private alias KVDelta = Dory2Reference::KVDeltaAttention
private alias KVMix = Dory2Reference::KVMixAttention

private CONTEXT         =  4096
private KV_WIDTH        =  1024
private KV_ROW_BYTES    =  4096
private Q_WIDTH         =  3072
private INPUT_STRIDE    = 11264
private COLD_ROWS       =  3072
private HOT_ROWS        = CONTEXT - COLD_ROWS
private SLOT_IDS        = {2, 3, 4}
private SECOND_SLOT_IDS = {5, 6, 7}
private MAX_BATCHES     = 4096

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

private class CodecSlotInput
  getter mode : String
  getter packed : String?
  getter ap8 : KVAP8::Payload?
  getter mix : KVMix::Payload?
  getter keys : String?
  getter donor : String?
  getter payload : KVDelta::Payload?

  def initialize(@mode : String, @packed : String? = nil, @ap8 : KVAP8::Payload? = nil,
                 @mix : KVMix::Payload? = nil,
                 @keys : String? = nil, @donor : String? = nil,
                 @payload : KVDelta::Payload? = nil)
  end
end

private def load_codec_slot_input(folder : String, input : SlotInput, mode : String) : CodecSlotInput
  raise "#{mode} replay supports 1..#{HOT_ROWS} query rows" unless input.steps.in?(1..HOT_ROWS)

  if mode.in?("packed-p8", "tiled-p8")
    path = File.join(folder, "slot#{input.slot}.p8")
    raise "Missing packed P8 input #{path}" unless File.file?(path)
    packed = File.read(path)
    KVDelta.validate_compact_p8!(packed, COLD_ROWS * 16, "slot#{input.slot}.p8")
    CodecSlotInput.new(mode, packed: packed)
  elsif mode == "adaptive-p8"
    path = File.join(folder, "slot#{input.slot}.ap8")
    raise "Missing adaptive P8 input #{path}" unless File.file?(path)
    ap8 = KVAP8::Payload.new(File.read(path), COLD_ROWS, "slot#{input.slot}.ap8")
    CodecSlotInput.new(mode, ap8: ap8)
  elsif mode == "mixed-qbit"
    path = File.join(folder, "slot#{input.slot}.mix")
    raise "Missing mixed-QBit input #{path}" unless File.file?(path)
    mix = KVMix::Payload.new(File.read(path), COLD_ROWS, "slot#{input.slot}.mix")
    mix.validate_exact_row!(input.kv, "slot#{input.slot}.kv")
    CodecSlotInput.new(mode, mix: mix)
  elsif mode == "delta-v"
    keys_path = File.join(folder, "slot#{input.slot}.keys")
    donor_path = File.join(folder, "slot#{input.slot}.donor")
    raise "Missing K-only P8 input #{keys_path}" unless File.file?(keys_path)
    raise "Missing V-donor P8 input #{donor_path}" unless File.file?(donor_path)
    keys = File.read(keys_path)
    donor = File.read(donor_path)
    KVDelta.validate_compact_p8!(keys, COLD_ROWS * 8, "slot#{input.slot}.keys")
    KVDelta.validate_compact_p8!(donor, COLD_ROWS * 8, "slot#{input.slot}.donor")
    payload = KVDelta.load_payload(File.join(folder, "slot#{input.slot}.dvv"), COLD_ROWS)
    CodecSlotInput.new(mode, keys: keys, donor: donor, payload: payload)
  else
    raise ArgumentError.new("Unknown replay codec mode #{mode}")
  end
end

private def load_lut_file(folder : String, name : String, count : Int32) : String
  path = File.join(folder, name)
  raise "Missing LUT input #{path}" unless File.file?(path)
  bytes = File.read(path)
  expected = count * 4
  raise "#{name} must be exactly #{expected} bytes" unless bytes.bytesize == expected
  data = bytes.to_slice
  count.times do |index|
    value = f32_le(data, index * 4)
    raise "#{name} contains nonfinite Float32 at element #{index}" unless value.finite?
  end
  bytes
end

private def buffer_from_string(data : String) : ML::MetalBuffer
  buffer = ML::MetalBuffer.new(data.bytesize.to_i64, ML::StorageMode::Shared)
  Bytes.new(buffer.contents.as(UInt8*), data.bytesize).copy_from(data.to_slice)
  buffer
end

private class SlotWork
  getter slot : Int32
  getter steps : Int32
  getter mode : String
  getter qs : Array(Dory::Rows)
  getter ks : Array(Dory::Rows)
  getter vs : Array(Dory::Rows)
  getter outputs : Array(Dory::Rows)

  @input : ML::MetalBuffer? = nil
  @hot : ML::MetalBuffer? = nil
  @output : ML::MetalBuffer? = nil
  @diagnostic : ML::MetalBuffer? = nil
  @packed : ML::MetalBuffer? = nil
  @ap8 : ML::MetalBuffer? = nil
  @mix : ML::MetalBuffer? = nil
  @keys : ML::MetalBuffer? = nil
  @donor : ML::MetalBuffer? = nil
  @dvv : ML::MetalBuffer? = nil
  @p8_prefix : Dory::P8Prefix? = nil
  @closed = false

  def initialize(input : SlotInput, codec : CodecSlotInput?, @p8_levels : View?, @p4_levels : View?,
                 @mix_levels : View? = nil)
    @slot = input.slot
    @steps = input.steps
    @mode = codec.try(&.mode) || "fp16"
    cache_rows = codec ? HOT_ROWS : CONTEXT
    @qs = [] of Dory::Rows
    @ks = [] of Dory::Rows
    @vs = [] of Dory::Rows
    @outputs = [] of Dory::Rows

    begin
      @input = ML::MetalBuffer.new(@steps.to_i64 * INPUT_STRIDE * 4, ML::StorageMode::Shared)
      @hot = ML::MetalBuffer.new(cache_rows.to_i64 * KV_ROW_BYTES, ML::StorageMode::Private)
      @output = ML::MetalBuffer.new(@steps.to_i64 * Q_WIDTH * 4, ML::StorageMode::Shared)
      if codec
        if @mode.in?("packed-p8", "tiled-p8")
          @packed = buffer_from_string(codec.packed.not_nil!)
          @p8_prefix = Dory::P8Prefix.new(View.new(@packed.not_nil!), self.p8_levels, compact: true, refined: true)
        elsif @mode == "adaptive-p8"
          @ap8 = buffer_from_string(codec.ap8.not_nil!.bytes)
          @diagnostic = ML::MetalBuffer.new(COLD_ROWS.to_i64 * KV_WIDTH * KVAP8::SIDES * 2, ML::StorageMode::Shared)
          @diagnostic.not_nil!.contents.as(UInt16*).to_slice(COLD_ROWS * KV_WIDTH * KVAP8::SIDES).fill(UInt16::MAX)
        elsif @mode == "mixed-qbit"
          @mix = buffer_from_string(codec.mix.not_nil!.bytes)
          @diagnostic = ML::MetalBuffer.new(COLD_ROWS.to_i64 * KV_WIDTH * KVMix::SIDES * 2, ML::StorageMode::Shared)
          @diagnostic.not_nil!.contents.as(UInt16*).to_slice(COLD_ROWS * KV_WIDTH * KVMix::SIDES).fill(UInt16::MAX)
        else
          @keys = buffer_from_string(codec.keys.not_nil!)
          @donor = buffer_from_string(codec.donor.not_nil!)
          @dvv = buffer_from_string(codec.payload.not_nil!.bytes)
          @diagnostic = ML::MetalBuffer.new(COLD_ROWS.to_i64 * KV_WIDTH * 2, ML::StorageMode::Shared)
          @diagnostic.not_nil!.contents.as(UInt16*).to_slice(COLD_ROWS * KV_WIDTH).fill(UInt16::MAX)
        end
      end
      copy_prefix(input.kv, CONTEXT - cache_rows)
      stage_inputs(input)
    rescue ex
      close
      raise ex
    end
  end

  def p8_levels : View
    @p8_levels.not_nil!
  end

  def p4_levels : View
    @p4_levels.not_nil!
  end

  def release_diagnostic : Nil
    @diagnostic.try &.release
    @diagnostic = nil
  end

  def hot_view : View
    View.new(hot)
  end

  def hot : ML::MetalBuffer
    @hot.not_nil!
  end

  def input_buffer : ML::MetalBuffer
    @input.not_nil!
  end

  def output_buffer : ML::MetalBuffer
    @output.not_nil!
  end

  def diagnostic_buffer : ML::MetalBuffer
    @diagnostic.not_nil!
  end

  def p8_prefix : Dory::P8Prefix
    @p8_prefix.not_nil!
  end

  def keys_view : View
    View.new(@keys.not_nil!)
  end

  def ap8_view : View
    View.new(@ap8.not_nil!)
  end

  def mix_view : View
    View.new(@mix.not_nil!)
  end

  def mix_levels : View
    @mix_levels.not_nil!
  end

  def donor_view : View
    View.new(@donor.not_nil!)
  end

  def dvv_view : View
    View.new(@dvv.not_nil!)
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
    release_diagnostic
    @output.try &.release
    @dvv.try &.release
    @donor.try &.release
    @keys.try &.release
    @mix.try &.release
    @ap8.try &.release
    @packed.try &.release
    @hot.try &.release
    @input.try &.release
  end

  private def copy_prefix(kv : String, first : Int32) : Nil
    size = (CONTEXT - first - @steps) * KV_ROW_BYTES
    return if size == 0
    staging = ML::MetalBuffer.new(size.to_i64, ML::StorageMode::Shared)
    begin
      Bytes.new(staging.contents.as(UInt8*), size).copy_from(kv.to_slice[first * KV_ROW_BYTES, size])
      ML::Metal::Dispatch.execute_blit do |blit|
        blit.copy_buffer(staging, 0, hot, 0, size)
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
            case work.mode
            when "fp16"
              op.attention(work.qs[step], work.ks[step], work.vs[step], work.hot_view,
                pos, work.outputs[step], scratch)
            when "packed-p8"
              op.attention_p8(work.qs[step], work.ks[step], work.vs[step], work.hot_view,
                work.p8_prefix, pos, work.outputs[step], scratch)
            when "tiled-p8"
              op.attention_ap8(work.qs[step], work.ks[step], work.vs[step], work.hot_view,
                work.p8_prefix.packed, work.p8_levels, COLD_ROWS, pos, work.outputs[step], scratch, control: true)
            when "adaptive-p8"
              op.attention_ap8(work.qs[step], work.ks[step], work.vs[step], work.hot_view,
                work.ap8_view, work.p8_levels, COLD_ROWS, pos, work.outputs[step], scratch)
            when "mixed-qbit"
              op.attention_mixed_qbit(work.qs[step], work.ks[step], work.vs[step], work.hot_view,
                work.mix_view, work.mix_levels, COLD_ROWS, pos, work.outputs[step], scratch)
            when "delta-v"
              op.attention_delta_v(work.qs[step], work.ks[step], work.vs[step], work.hot_view,
                work.keys_view, work.p8_levels, COLD_ROWS, work.donor_view, work.dvv_view,
                work.p4_levels, pos, work.outputs[step], scratch)
            else
              raise "Unknown replay mode"
            end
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

private def verify_delta_v!(weights : Dory::Weights, works : Array(SlotWork), inputs : Array(SlotInput)) : Nil
  cmd = ML::Metal::CommandBuffer.new
  begin
    enc = ML::Metal::ComputeEncoder.new(cmd)
    begin
      op = Dory::Ops.new(enc, weights)
      works.each do |work|
        op.delta_v_unpack(work.donor_view, work.dvv_view, work.p8_levels, work.p4_levels,
          COLD_ROWS, View.new(work.diagnostic_buffer))
      end
    ensure
      enc.end_encoding
    end
  rescue ex
    cmd.discard
    raise ex
  end
  cmd.commit_and_wait_gpu_elapsed_seconds

  works.each_with_index do |work, i|
    expected = inputs[i].kv.to_slice
    actual = work.diagnostic_buffer.contents.as(UInt16*)
    COLD_ROWS.times do |row|
      KVDelta::HEADS.times do |head|
        KVDelta::CHANNELS.times do |channel|
          expected_offset = row * KV_ROW_BYTES + (KV_WIDTH + head * KVDelta::CHANNELS + channel) * 2
          actual_index = (row * KVDelta::HEADS + head) * KVDelta::CHANNELS + channel
          expected_bits = u16_le(expected, expected_offset)
          actual_bits = actual[actual_index]
          unless actual_bits == expected_bits
            raise "slot#{work.slot} delta-V diagnostic mismatch at row #{row}, head #{head}, channel #{channel}"
          end
        end
      end
    end
    work.release_diagnostic
  end
end

private def verify_adaptive_p8!(weights : Dory::Weights, works : Array(SlotWork), inputs : Array(SlotInput)) : Int64
  cmd = ML::Metal::CommandBuffer.new
  begin
    enc = ML::Metal::ComputeEncoder.new(cmd)
    begin
      op = Dory::Ops.new(enc, weights)
      works.each do |work|
        op.ap8_unpack(work.ap8_view, work.p8_levels, COLD_ROWS, View.new(work.diagnostic_buffer))
      end
    ensure
      enc.end_encoding
    end
  rescue ex
    cmd.discard
    raise ex
  end
  cmd.commit_and_wait_gpu_elapsed_seconds

  works.each_with_index do |work, index|
    expected = inputs[index].kv.to_slice
    actual = work.diagnostic_buffer.contents.as(UInt16*)
    COLD_ROWS.times do |row|
      KVAP8::SIDES.times do |side|
        KVAP8::HEADS.times do |head|
          KVAP8::CHANNELS.times do |channel|
            cache_channel = side * KV_WIDTH + head * KVAP8::CHANNELS + channel
            expected_offset = row * KV_ROW_BYTES + cache_channel * 2
            actual_index = (row * KVAP8::SIDES + side) * KV_WIDTH + head * KVAP8::CHANNELS + channel
            expected_bits = u16_le(expected, expected_offset)
            actual_bits = actual[actual_index]
            unless actual_bits == expected_bits
              raise "slot#{work.slot} AP8 diagnostic mismatch at row #{row}, side #{side}, head #{head}, channel #{channel}"
            end
          end
        end
      end
    end
    work.release_diagnostic
  end
  COLD_ROWS.to_i64 * KV_WIDTH * KVAP8::SIDES * works.size
end

private def verify_mixed_qbit!(weights : Dory::Weights, works : Array(SlotWork), inputs : Array(SlotInput)) : Int64
  cmd = ML::Metal::CommandBuffer.new
  begin
    enc = ML::Metal::ComputeEncoder.new(cmd)
    begin
      op = Dory::Ops.new(enc, weights)
      works.each do |work|
        op.mixed_qbit_unpack(work.mix_view, work.mix_levels, COLD_ROWS, View.new(work.diagnostic_buffer))
      end
    ensure
      enc.end_encoding
    end
  rescue ex
    cmd.discard
    raise ex
  end
  cmd.commit_and_wait_gpu_elapsed_seconds

  works.each_with_index do |work, index|
    expected = inputs[index].kv.to_slice
    actual = work.diagnostic_buffer.contents.as(UInt16*)
    COLD_ROWS.times do |row|
      KVMix::SIDES.times do |side|
        KVMix::HEADS.times do |head|
          KVMix::CHANNELS.times do |channel|
            cache_channel = side * KV_WIDTH + head * KVMix::CHANNELS + channel
            expected_offset = row * KV_ROW_BYTES + cache_channel * 2
            actual_index = (row * KVMix::SIDES + side) * KV_WIDTH + head * KVMix::CHANNELS + channel
            expected_bits = u16_le(expected, expected_offset)
            actual_bits = actual[actual_index]
            unless actual_bits == expected_bits
              raise "slot#{work.slot} mixed-QBit diagnostic mismatch at row #{row}, side #{side}, head #{head}, channel #{channel}"
            end
          end
        end
      end
    end
    work.release_diagnostic
  end
  COLD_ROWS.to_i64 * KV_WIDTH * KVMix::SIDES * works.size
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
mode = "fp16"
codec_mode_selected = false
reps = 3
chunk_steps = 32
target_gpu_ms = 1000.0
explicit_batches : Int32? = nil
validate_only = false
second_visit = false

parser = OptionParser.new do |p|
  p.banner = "Usage: kv_attention_replay FOLDER [options]"
  p.on("--packed-p8", "Use compact interleaved P8 for the 3072 cold rows") do
    raise ArgumentError.new("Select only one compressed mode") if codec_mode_selected
    mode = "packed-p8"
    codec_mode_selected = true
  end
  p.on("--delta-v", "Use compact P8 keys and DVV2 delta-V for the cold rows") do
    raise ArgumentError.new("Select only one compressed mode") if codec_mode_selected
    mode = "delta-v"
    codec_mode_selected = true
  end
  p.on("--tiled-p8", "Use compact P8 with the adaptive decoder's 128-tile schedule") do
    raise ArgumentError.new("Select only one compressed mode") if codec_mode_selected
    mode = "tiled-p8"
    codec_mode_selected = true
  end
  p.on("--adaptive-p8", "Use adaptive P8 for the 3072 cold rows") do
    raise ArgumentError.new("Select only one compressed mode") if codec_mode_selected
    mode = "adaptive-p8"
    codec_mode_selected = true
  end
  p.on("--mixed-qbit", "Use corrected mixed Gaussian P4/P6/P8 for the 3072 cold rows") do
    raise ArgumentError.new("Select only one compressed mode") if codec_mode_selected
    mode = "mixed-qbit"
    codec_mode_selected = true
  end
  p.on("--second-visit", "Replay slots 5, 6, and 7 instead of slots 2, 3, and 4") do
    second_visit = true
  end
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

  slot_ids = second_visit ? SECOND_SLOT_IDS : SLOT_IDS
  inputs = [] of SlotInput
  slot_ids.each { |slot| inputs << load_slot_input(folder, slot) }
  steps = inputs.first.steps
  raise ArgumentError.new("All slot query files must have the same step count") unless inputs.all? { |input| input.steps == steps }
  inputs.each(&.validate_values!)

  codec_inputs = [] of CodecSlotInput
  p8_lut_bytes = ""
  p4_lut_bytes = ""
  mix_lut_bytes = ""
  if mode != "fp16"
    codec_inputs = inputs.map { |input| load_codec_slot_input(folder, input, mode) }
    if mode == "mixed-qbit"
      mix_lut_bytes = load_lut_file(folder, "mix.lut", KVMix::LEVELS_TOTAL)
    else
      p8_lut_bytes = load_lut_file(folder, "p8.lut", 256)
    end
    p4_lut_bytes = load_lut_file(folder, "p4.lut", 16) if mode == "delta-v"
  end

  if validate_only
    puts({event: "validated", context: CONTEXT, slots: slot_ids, steps: steps,
          kv_bytes_per_slot: CONTEXT * KV_ROW_BYTES, query_bytes_per_slot: steps * Q_WIDTH * 4,
          replay_bytes_per_slot: steps * Q_WIDTH * 4, kv_format: mode,
          query_format: "float32", mode: mode, codec_included: mode != "fp16",
          verified_ap8_values: 0, verified_mixed_values: 0}.to_json)
    exit
  end

  model = ENV["DORY2_Q4_GGUF"]? || raise ArgumentError.new("DORY2_Q4_GGUF must name the Dory2 model for production Ops")
  lease = ML::Metal::ProcessLease.acquire
  works = [] of SlotWork
  p8_lut_buffer : ML::MetalBuffer? = nil
  p4_lut_buffer : ML::MetalBuffer? = nil
  mix_lut_buffer : ML::MetalBuffer? = nil
  begin
    weights = Dory::Weights.new(model)
    begin
      if mode != "fp16"
        p8_lut_buffer = buffer_from_string(p8_lut_bytes) unless mode == "mixed-qbit"
        p4_lut_buffer = buffer_from_string(p4_lut_bytes) if mode == "delta-v"
        mix_lut_buffer = buffer_from_string(mix_lut_bytes) if mode == "mixed-qbit"
      end
      inputs.each_with_index do |input, index|
        works << SlotWork.new(input, codec_inputs[index]?, p8_lut_buffer.try { |b| View.new(b) },
          p4_lut_buffer.try { |b| View.new(b) }, mix_lut_buffer.try { |b| View.new(b) })
      end
      codec_inputs.clear

      scratch_rows = Dory::Ops.attention_scratch_rows(CONTEXT, 1)
      scratch_rows = Math.max(scratch_rows, 2) if mode != "fp16"
      scratch_rows = Dory::Ops::AP8_PLANES + 1 if mode.in?("adaptive-p8", "tiled-p8", "mixed-qbit")
      scratch_buffer = ML::MetalBuffer.new(
        Dory::Ops::ATTENTION_PARTIAL_FLOATS.to_i64 * scratch_rows * 4, ML::StorageMode::Private)
      begin
        scratch = View.new(scratch_buffer)
        # Compile the production kernels and create the three replay outputs.
        run_guard
        verify_delta_v!(weights, works, inputs) if mode == "delta-v"
        verified_ap8_values = mode == "adaptive-p8" ? verify_adaptive_p8!(weights, works, inputs) : 0_i64
        verified_mixed_values = mode == "mixed-qbit" ? verify_mixed_qbit!(weights, works, inputs) : 0_i64
        inputs.clear
        warmup_gpu_seconds = execute_batch(weights, scratch, works, chunk_steps, 1, 1)
        raise "Warmup returned invalid GPU duration" unless warmup_gpu_seconds.finite? && warmup_gpu_seconds > 0
        hashes = works.to_h { |work| {work.slot, work.output_hash} }
        works.each { |work| work.write_replay(folder) }
        slot_pattern = "slot{#{slot_ids.to_a.join(",")}}.replay"
        puts({event: "replay", context: CONTEXT, slots: slot_ids, steps: steps,
              output: slot_pattern, output_format: "float32", output_stage: "pre_output_projection",
              kv_format: mode, mode: mode, codec_included: mode != "fp16",
              verified_delta_values: mode == "delta-v" ? COLD_ROWS * KV_WIDTH * slot_ids.size : 0,
              verified_ap8_values: verified_ap8_values,
              verified_mixed_values: verified_mixed_values,
              warmup_gpu_seconds: warmup_gpu_seconds,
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
              chunk_steps: chunk_steps, passes_per_command: 4, slots: slot_ids, mode: mode,
              codec_included: mode != "fp16"}.to_json)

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
                gpu_ms: gpu_seconds * 1000.0, batches: batches, slots: slot_ids,
                query_rows_per_slot: steps, attention_calls: batches * steps * slot_ids.size,
                chunk_steps: chunk_steps, passes_per_command: 4,
                operation: mode == "fp16" ? "fp16_cache_append_plus_attention" : "#{mode}_cold_prefix_plus_fp16_hot_append_plus_attention",
                kv_format: mode, mode: mode,
                codec_included: mode != "fp16", output_hashes: observed_hashes}.to_json)
        end
      ensure
        scratch_buffer.release
      end
    ensure
      weights.close
    end
  ensure
    works.each(&.close)
    p4_lut_buffer.try &.release
    p8_lut_buffer.try &.release
    mix_lut_buffer.try &.release
    lease.close
  end
rescue ex
  STDERR.puts "kv_attention_replay: #{ex.message}"
  exit 1
end
