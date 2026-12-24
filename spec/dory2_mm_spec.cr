require "spec"
require "../src/ml/metal/dispatch"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private DORY2_MM_SOURCE = {{ read_file("#{__DIR__}/../src/ml/metal/kernels/dory2/prefill.metal") }}
  private MM_GUARD         = -12345.25_f32
  private MM_PREFIX        = 8

  # Deterministic values with FP32 mantissa bits beyond BF16 and FP16.
  private def mm_sample(i : Int32, salt : Int32) : Float32
    n = i.to_i64 + salt.to_i64 * 131
    (((n * 73 + (n // 11) * 29 + (n // 127) * 17) % 1009) - 504).to_f32 / 509.0_f32
  end

  private def mm_check(c : Int32, t : Int32, width : Int32, channels : Int32, tokens : Int32, padding : Int32,
                       precision_case : Bool = false) : Nil
    stride = channels + padding
    weights = Array(UInt16).new(MM_PREFIX + channels * width + MM_PREFIX, 0x7f00_u16)
    decoded = Array(Float64).new(channels * width)
    (channels * width).times do |i|
      value = precision_case ? 1.0_f32 : mm_sample(i, 17) * 0.0625_f32
      bits = (value.unsafe_as(UInt32) >> 16).to_u16
      weights[MM_PREFIX + i] = bits
      decoded << (bits.to_u32 << 16).unsafe_as(Float32).to_f64
    end

    inputs = Array(Float32).new(MM_PREFIX + tokens * width + MM_PREFIX, -77.0_f32)
    (tokens * width).times do |i|
      inputs[MM_PREFIX + i] = precision_case ? 1.0003_f32 : mm_sample(i, 43)
    end
    output_values = Array(Float32).new(MM_PREFIX + tokens * stride + MM_PREFIX, MM_GUARD)
    buffers = [] of ML::MetalBuffer
    begin
      weight_buffer = ML::MetalBuffer.new(weights.size.to_i64 * sizeof(UInt16))
      buffers << weight_buffer
      weight_buffer.write_bytes(weights.to_unsafe.as(UInt8*), weights.size * sizeof(UInt16))
      input_buffer = ML::MetalBuffer.from_array(inputs)
      buffers << input_buffer
      output_buffer = ML::MetalBuffer.from_array(output_values)
      buffers << output_buffer

      pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_mm_#{c}x#{t}", DORY2_MM_SOURCE)
      raise "Dory2 MM requires 32-wide SIMD groups" unless pipeline.thread_execution_width == 32
      raise "Dory2 MM threadgroup too large" unless pipeline.max_total_threads_per_threadgroup >= t * 4
      command = ML::Metal::CommandBuffer.new
      encoder = ML::Metal::ComputeEncoder.new(command)
      begin
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(weight_buffer, 0, offset: MM_PREFIX.to_i64 * sizeof(UInt16))
        encoder.set_buffer(input_buffer, 1, offset: MM_PREFIX.to_i64 * sizeof(Float32))
        encoder.set_buffer(output_buffer, 2, ML::Metal::BufferAccess::Write, offset: MM_PREFIX.to_i64 * sizeof(Float32))
        encoder.set_value(width.to_u32, 3)
        encoder.set_value(channels.to_u32, 4)
        encoder.set_value(tokens.to_u32, 5)
        encoder.set_value(stride.to_u32, 6)
        encoder.dispatch_threadgroups({(channels + c - 1) // c, (tokens + t - 1) // t, 1}, {t * 4, 1, 1})
      ensure
        encoder.end_encoding
      end
      command.commit_and_wait

      output_buffer.read(output_values.size).each_with_index do |actual, i|
        pos = i - MM_PREFIX
        if pos >= 0 && pos < tokens * stride && pos % stride < channels
          token = pos // stride
          channel = pos % stride
          reference = 0.0_f64
          width.times do |k|
            reference += decoded[channel * width + k] * inputs[MM_PREFIX + token * width + k].to_f64
          end
          tolerance = 0.0001_f64 + 0.00002_f64 * reference.abs
          unless actual.finite? && (actual.to_f64 - reference).abs <= tolerance
            raise "MM #{width}x#{channels}, tokens=#{tokens}, stride=#{stride}, token=#{token}, channel=#{channel}: #{actual} != #{reference}"
          end
        elsif actual.unsafe_as(UInt32) != MM_GUARD.unsafe_as(UInt32)
          raise "MM #{width}x#{channels}, tokens=#{tokens}, stride=#{stride}: guard #{i} changed to #{actual}"
        end
      end
    ensure
      buffers.reverse_each &.release
    end
  end

  describe "Dory2 Metal BF16 projection" do
    it "matches a double-precision reference with full-precision activations and preserves guards" do
      pending!("Set DORY2_GPU_TESTS=1 to run the Metal projection test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        [{16, 8}, {16, 16}, {32, 32}, {64, 32}].each do |c, t|
          # Packed and strided outputs, incomplete tiles along both axes.
          [{128, 32, 1, 0}, {256, 64, t, 7}, {384, 96, 28, 0},
           {256, 96, t + 1, 11}, {128, 160, 63, 7}, {256, 33, 65, 0},
           {3072, 96, 28, 7}, {3072, 256, 32, 0}].each do |width, channels, tokens, padding|
            mm_check(c, t, width, channels, tokens, padding)
          end
          # Rounding the inputs to FP16 would fail this case.
          mm_check(c, t, 128, 32, 1, 7, precision_case: true)
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
