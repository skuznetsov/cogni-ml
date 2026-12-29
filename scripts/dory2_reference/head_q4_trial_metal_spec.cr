require "spec"
require "./g32_trial"

{% unless flag?(:dory2_head_q4_trial) %}
  {% raise "Build with -Ddory2_head_q4_trial" %}
{% end %}

private alias HeadMetal = ML::Dory2::Metal
private alias HeadView = ML::Dory2::View

struct ML::Dory2::Metal::Ops
  # Different grid and decoder from the fixed-width Dory kernel under test.
  def reference_q4_head(weight : View, input : View, output : View, rows : Int32) : Nil
    set_simd_pipeline("simd_mv_q4k_f32", Q4_MV, 64)
    weight.bind(@encoder, 0)
    input.bind(@encoder, 1)
    output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
    @encoder.set_value(3072_u32, 3)
    @encoder.set_value(rows.to_u32, 4)
    @encoder.set_value(1_u32, 5)
    @encoder.dispatch_threadgroups({rows // 4, 1, 1}, {64, 1, 1})
  end
end

private def check_split_head(owner : HeadMetal::Weights)
  head = owner.head_q4.not_nil!
  n = HeadMetal::HeadQ4::ROWS
  rows = n - head.prefix
  head.suffix.size.should eq(rows * 1728)
  head.bytes.should eq(head.prefix * 2520 + rows * 1728)
  buffers = [] of ML::MetalBuffer
  begin
    buffers << ML::MetalBuffer.from_array(Array(Float32).new(3076) { |i| ((i * 19) % 97 - 48).to_f32 / 53 })
    input = HeadView.new(buffers.first).slice(4, 3072)
    sentinel = -65537_f32
    actual, original, expected = {n, n, rows}.map do |width|
      buffers << ML::MetalBuffer.from_array(Array(Float32).new(width + 8, sentinel))
      HeadView.new(buffers.last).slice(4, width)
    end
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      op = HeadMetal::Ops.new(encoder, owner)
      op.project("output.weight", input, actual)
      # The Rows overload must still use the native Q6_K weights.
      op.project("output.weight", HeadMetal::Rows.new(input, 1, 3072, 3072), HeadMetal::Rows.new(original, 1, n, n))
      op.reference_q4_head(head.suffix, input, expected, rows)
      expect_raises(ArgumentError, /buffers/) { op.project("output.weight", actual.slice(0, 3072), actual) }
      expect_raises(ArgumentError, /buffers/) { op.project("output.weight", input, actual.slice(0, n - 1)) }
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
    all = actual.buffer.read(n + 8)
    all.first(4).should eq(Array.new(4, sentinel))
    all.last(4).should eq(Array.new(4, sentinel))
    q6 = original.buffer.read(n + 8)
    q4 = expected.buffer.read(rows + 8)
    different = 0
    n.times do |i|
      v = all[4 + i]
      raise "Unwritten head row #{i}" unless v.finite? && v != sentinel
      if i < head.prefix
        raise "Native prefix drift at #{i}" unless v.unsafe_as(UInt32) == q6[4 + i].unsafe_as(UInt32)
      else
        ref = q4[4 + i - head.prefix]
        raise "Q4 suffix drift at #{i}: #{v} vs #{ref}" unless (v - ref).abs <= 0.0001_f32 * (1 + ref.abs)
        different += 1 if v != q6[4 + i]
      end
    end
    different.should be > 0
  ensure
    buffers.each(&.release)
  end
end

describe "Dory2 split vocabulary head" do
  it "preserves native prefix bits, decodes the Q4 suffix in place and keeps guard words" do
    pending!("Set DORY2_GPU_TESTS=1, DORY2_SIX_DIR, DORY2_HEAD_Q4 and DORY2_HEAD_Q6_ROWS") unless ENV["DORY2_GPU_TESTS"]? == "1"
    lease = ML::Metal::ProcessLease.acquire
    begin
      owner = HeadMetal::Weights.new(ENV["DORY2_Q4_GGUF"])
      begin
        native = owner["output.weight"]
        owner.install_trial(ENV["DORY2_SIX_DIR"], "six")
        owner["output.weight"].should eq(native)
        check_split_head(owner)
      ensure
        owner.close
      end
    ensure
      lease.close
    end
  end
end
