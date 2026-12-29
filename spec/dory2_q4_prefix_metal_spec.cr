require "spec"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../src/ml/models/dory2/metal/q4_prefix"
  require "../src/ml/models/dory2/view"
  require "../src/ml/metal/process_lease"

  # Write the decoder's registers back into native GGUF order. This catches
  # errors in zero-weight groups that could disappear in a projection test.
  private PREFIX_TEST_SHADER = "#include <metal_stdlib>\nusing namespace metal;\n#define FOR_UNROLL _Pragma(\"unroll\")\n" +
    {{ read_file("#{__DIR__}/../src/ml/metal/kernels/dory2/q4_prefix.metal") }} + <<-MSL

    kernel void prefix_roundtrip(device const uchar* src [[buffer(0)]],
                                 device uint* dst [[buffer(1)]],
                                 uint wave [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
        uint4 q;
        const uint4 h = dory2_q4_prefix_load(src, wave / 3, wave % 3, lane, q);
        device uint* block = dst + (wave * 4 + lane / 8) * 36;
        if (lane % 8 == 0) *reinterpret_cast<device uint4*>(block) = h;
        device uint2* pair = reinterpret_cast<device uint2*>(block + 4) + lane % 8;
        pair[0] = q.xy;
        pair[8] = q.zw;
    }
    MSL

  describe "Dory2 Q4_K prefix decoder on Metal" do
    it "reconstructs native blocks across the raw cutoff and an empty last suffix" do
      pending!("Set DORY2_GPU_TESTS=1") unless ENV["DORY2_GPU_TESTS"]? == "1"
      lease = ML::Metal::ProcessLease.acquire
      buffers = [] of ML::MetalBuffer
      begin
        pipeline = ML::Metal::ComputePipeline.new("prefix_roundtrip", PREFIX_TEST_SHADER)
        # 1024 nibbles per wave. 4 needs one tail bit, 7 needs none.
        source = Bytes.new(2 * 1728) { |i| (i * 53 + 11).to_u8! }
        {992, 993, 1024, 0, 961, 0}.each_with_index do |bits, wave|
          4.times do |b|
            codes = source[(wave * 4 + b) * 144 + 16, 128]
            codes.size.times do |i|
              n = bits - 2 * (128 * b + i)
              codes[i] = n >= 2 ? 0x44_u8 : (n == 1 ? 0x74_u8 : 0x77_u8)
            end
          end
        end
        # Make one compressed wave exercise every possible pair of nibbles.
        2.times { |b| 128.times { |i| source[(12 + b) * 144 + 16 + i] = (128 * b + i).to_u8 } }
        size = ML::Dory2::Metal::Q4Prefix.packed_bytes(source)
        buffers << ML::MetalBuffer.new(size.to_i64)
        buffers << ML::MetalBuffer.new(source.size.to_i64)
        ML::Dory2::Metal::Q4Prefix.pack!(source, Bytes.new(buffers[0].contents.as(UInt8*), size))
        cmd = ML::Metal::CommandBuffer.new
        enc = ML::Metal::ComputeEncoder.new(cmd)
        begin
          enc.set_pipeline(pipeline)
          enc.set_buffer(buffers[0], 0)
          enc.set_buffer(buffers[1], 1, ML::Metal::BufferAccess::Write)
          enc.dispatch_threadgroups({6, 1, 1}, {32, 1, 1})
        ensure
          enc.end_encoding
        end
        cmd.commit_and_wait
        Bytes.new(buffers[1].contents.as(UInt8*), source.size).should eq(source)
      ensure
        buffers.each(&.release)
        lease.close
      end
    end
  end
{% end %}
