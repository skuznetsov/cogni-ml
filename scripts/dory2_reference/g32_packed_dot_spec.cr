require "spec"
require "./g32_sources"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../../src/ml/metal/dispatch"
  require "../../src/ml/metal/process_lease"
{% end %}

private PACKED_G32_ENABLED = {{ flag?(:dory2_packed_g32) }}

describe "G32 Six packed dot" do
  it "keeps the packed arithmetic opt-in and limited to the Six source" do
    tag = "#define DORY2_PACKED_G32 1"
    Dory2Reference::G32::Sources::SIX.includes?(tag).should eq(PACKED_G32_ENABLED)
    Dory2Reference::G32::Sources::STRIPE.should_not contain(tag)
    Dory2Reference::G32::Sources::TRANSITION.should_not contain(tag)
    Dory2Reference::G32::Sources::SIX.should contain("if (linear) {\n        const float qdot = dory2_g32_packed_q4_dot")
  end

  it "retains the native Six kernel and packed row stride" do
    source = Dory2Reference::G32::Sources::SIX
    source.should contain("kernel void dory2_g32_six_up")
    source.should contain("row_index) * 1840u")
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  if PACKED_G32_ENABLED
    describe "G32 Six packed dot Metal oracle" do
      it "matches Six MANTISSA decoding and FP32 dot grouping bit for bit" do
        pending!("Set DORY2_GPU_TESTS=1 to run the G32 packed dot Metal test") unless ENV["DORY2_GPU_TESTS"]? == "1"
        lease = ML::Metal::ProcessLease.acquire
        buffers = [] of ML::MetalBuffer
        begin
          pending!("Metal device unavailable") unless ML::Metal::Device.init!

          name = "dory2_g32_packed_dot_probe"
          source = Dory2Reference::G32::Sources::SIX + <<-METAL

            kernel void #{name}(device const uint2* codes [[buffer(0)]],
                                device const float4* x [[buffer(1)]],
                                device float2* out [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
                const uint2 q = codes[i];
                const float4 y0 = x[4u * i];
                const float4 y1 = x[4u * i + 1u];
                const float4 y2 = x[4u * i + 2u];
                const float4 y3 = x[4u * i + 3u];
                const float packed = dory2_g32_packed_q4_dot(q, y0, y1, y2, y3);

                float4 lo0, lo1, hi0, hi1;
                dory2_g32_linear_word(q.x, lo0, hi0);
                dory2_g32_linear_word(q.y, lo1, hi1);
                const float reference = (dot(lo0, y0) + dot(lo1, y1)) +
                                        (dot(hi0, y2) + dot(hi1, y3));
                out[i] = float2(packed, reference);
            }
            METAL

          random = Random.new(0x47503332_u64)
          samples = 4096
          codes = Array(UInt32).new(samples * 2) { random.rand(UInt32) }
          input = Array(Float32).new(samples * 16) { random.rand(-2.0_f32..2.0_f32) }
          code_buffer = ML::MetalBuffer.new((samples * 2 * sizeof(UInt32)).to_i64)
          code_bytes = Bytes.new(code_buffer.contents.as(UInt8*), samples * 2 * sizeof(UInt32))
          codes.each_with_index do |value, index|
            4.times do |byte|
              code_bytes[index * 4 + byte] = ((value >> (8 * byte)) & 255_u32).to_u8
            end
          end
          input_buffer = ML::MetalBuffer.from_array(input)
          output_buffer = ML::MetalBuffer.from_array(Array.new(samples * 2, Float32::NAN))
          buffers.concat([code_buffer, input_buffer, output_buffer])

          pipeline = ML::Metal::PipelineCache.get_or_compile(name, source)
          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoder.set_pipeline(pipeline)
            encoder.set_buffer(code_buffer, 0)
            encoder.set_buffer(input_buffer, 1)
            encoder.set_buffer(output_buffer, 2, ML::Metal::BufferAccess::Write)
            encoder.dispatch_1d(samples, 32)
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait

          actual = output_buffer.read(samples * 2)
          actual.all?(&.finite?).should be_true
          samples.times do |i|
            actual[2 * i].unsafe_as(UInt32).should eq(actual[2 * i + 1].unsafe_as(UInt32))
          end
        ensure
          buffers.reverse_each &.release
          lease.close
        end
      end
    end
  end
{% end %}
