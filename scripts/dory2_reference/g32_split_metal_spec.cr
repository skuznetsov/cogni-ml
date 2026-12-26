require "spec"
require "./g32_split"
require "./g32_compact"
require "../../src/ml/metal/dispatch"
require "../../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private G32_TEST_SOURCE = {{ read_file("#{__DIR__}/g32_trial.metal") }} + "\n" + {{ read_file("#{__DIR__}/g32_split.metal") }}
  private G32_COMPACT_TEST_SOURCE = {{ read_file("#{__DIR__}/g32_trial.metal") }} + "\n" + {{ read_file("#{__DIR__}/g32_compact.metal") }}
  private G32_FIVE_TEST_SOURCE = G32_COMPACT_TEST_SOURCE + "\n" + {{ read_file("#{__DIR__}/g32_five.metal") }}
  private G32_POSITIVE = StaticArray[
    0x3da18fb8_u32, 0x3e747262_u32, 0x3ecf6cea_u32, 0x3f158a3a_u32,
    0x3f491a06_u32, 0x3f8408fb_u32, 0x3fb45dcf_u32, 0x4007469a_u32,
  ]

  # Construct 98 rows (two per threadgroup). A permutation scatters each
  # row's linear groups through the native blocks. Both inputs share weights.
  private def g32_fixture
    random = Random.new(523_u64)
    x = Array(Float32).new(3072) { random.rand(-255..255) / 256_f32 }
    raw = Bytes.new(98 * 1728, 0_u8)
    dots = Array(Float64).new(98, 0.0)
    98.times do |r|
      96.times do |id|
        block = id // 8
        g = id % 8
        pos = r * 1728 + block * 144
        gaussian = (37 * id + 13) % 96 >= r % 97
        # d = 2^-9 or 2^-10, dmin = 2^-10. sc = 1 or 8, mn = 3.
        raw[pos + 1] |= block.even? ? 0x18_u8 : 0x14_u8
        raw[pos + 1] |= 0x80_u8 if gaussian
        raw[pos + 3] = 0x14_u8
        sc = gaussian ? 1_u8 : 8_u8
        if g < 4
          raw[pos + 4 + g] = sc
          raw[pos + 8 + g] = 3_u8
        else
          raw[pos + 8 + g] = sc | 0x30_u8
        end
        d = block.even? ? 1.0 / 512 : 1.0 / 1024
        32.times do |j|
          code = random.rand(16)
          raw[pos + 16 + (g // 2) * 32 + j] |= (code << ((g % 2) * 4)).to_u8
          w = if gaussian
                center = G32_POSITIVE[code < 8 ? code : 15 - code].unsafe_as(Float32)
                d * 67 * (code < 8 ? center : -center)
              else
                d * 8 * code - 3.0 / 1024
              end
          dots[r] += x[32 * id + j] * w
        end
      end
    end
    {raw, x + x.map { |v| -v }, dots}
  end

  describe "G32 regrouped Metal FFN up" do
    it "matches FP64 products at all 97 stream boundaries and preserves output guards" do
      pending!("Set DORY2_GPU_TESTS=1 to run the G32 Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pending!("Metal device unavailable") unless ML::Metal::Device.init!
        raw, inputs, dots = g32_fixture
        input = ML::MetalBuffer.from_array(inputs)
        buffers << input
        reference = nil.as(Array(Float32)?)
        layouts = [
          {"split", Dory2Reference::G32::Split::ROW_BYTES, G32_TEST_SOURCE},
          {"compact", Dory2Reference::G32::Compact::ROW_BYTES, G32_COMPACT_TEST_SOURCE},
          {"five", Dory2Reference::G32::Compact::ROW_BYTES, G32_FIVE_TEST_SOURCE},
        ]
        layouts.each do |layout, stride, source|
          weights = ML::MetalBuffer.new(98_i64 * stride)
          buffers << weights
          view = Bytes.new(weights.contents.as(UInt8*), 98 * stride)
          if layout.in?("compact", "five")
            Dory2Reference::G32::Compact.pack!(raw, view)
          else
            Dory2Reference::G32::Split.pack!(raw, view)
          end
          output = ML::MetalBuffer.from_array(Array.new(2 * 12288, -1_f32))
          buffers << output
          pipeline = ML::Metal::PipelineCache.get_or_compile("dory2_g32_#{layout}_up", source)
          pipeline.thread_execution_width.should eq(32)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(weights, 0)
            encoder.set_buffer(input, 1)
            encoder.set_buffer(output, 2, ML::Metal::BufferAccess::Write)
            encoder.dispatch_threadgroups({2, 49, 1}, {64, 1, 1})
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
          actual = output.read(2 * 12288)
          if previous = reference
            actual_bytes = Slice.new(actual.to_unsafe, actual.size).to_unsafe_bytes
            previous_bytes = Slice.new(previous.to_unsafe, previous.size).to_unsafe_bytes
            (actual_bytes == previous_bytes).should be_true
          end
          reference = actual
          actual.each_with_index do |value, i|
            r = i % 12288
            if r >= dots.size
              value.should eq(-1_f32)
            else
              expected = Math.max(i < 12288 ? dots[r] : -dots[r], 0.0) ** 2
              value.should be_close(expected, 2e-5 * (1.0 + expected))
            end
          end
        end
      ensure
        buffers.reverse_each &.release
        lease.close
      end
    end
  end
{% end %}
