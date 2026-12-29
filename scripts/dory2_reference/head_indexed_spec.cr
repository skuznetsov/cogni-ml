require "spec"
require "./g32_trial"

{% unless flag?(:dory2_head_q4_trial) && flag?(:dory2_adaptive_head) && flag?(:dory2_packed_q6) %}
  {% raise "Build with -Ddory2_head_q4_trial -Ddory2_adaptive_head -Ddory2_packed_q6" %}
{% end %}

private alias HeadMetal = ML::Dory2::Metal
private alias HeadView = ML::Dory2::View

struct ML::Dory2::Metal::Ops
  # Decode the packed, sorted suffix into local row order as an independent
  # reference. The adaptive kernel scatters these rows through q4_ids.
  def reference_sorted_q4_head(weight : View, input : View, output : View, rows : Int32) : Nil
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

private def check_indexed_head(owner : HeadMetal::Weights) : Nil
  head = owner.head_adaptive.not_nil!
  n = HeadMetal::HeadAdaptive::ROWS
  prefix = head.prefix
  suffix = head.suffix
  prefix.should eq(ENV["DORY2_HEAD_Q6_ROWS"].to_i)
  suffix.should eq(n - prefix)
  head.q6_ids.offset.should eq(0_i64)
  head.q6_ids.size.should eq(prefix.to_i64 * 4)
  head.q4_ids.offset.should eq(prefix.to_i64 * 4)
  head.q4_ids.size.should eq(suffix.to_i64 * 4)

  q6_ptr = head.q6_ids.buffer.contents.as(UInt32*)
  q4_ptr = (head.q4_ids.buffer.contents.as(UInt8*) + head.q4_ids.offset).as(UInt32*)
  q6_ids = Slice.new(q6_ptr, prefix).to_a
  q4_ids = Slice.new(q4_ptr, suffix).to_a
  q6_ids.each_cons_pair { |a, b| raise "Unsorted Q6 IDs" unless a < b }
  q4_ids.each_cons_pair { |a, b| raise "Unsorted Q4 IDs" unless a < b }
  all_ids = q6_ids + q4_ids
  all_ids.sort!.should eq(Array(UInt32).new(n) { |i| i.to_u32 })

  sentinel = -65_537_f32
  buffers = [] of ML::MetalBuffer
  begin
    buffers << ML::MetalBuffer.from_array(Array(Float32).new(3076) do |i|
      ((i * 19) % 97 - 48).to_f32 / 53
    end)
    input = HeadView.new(buffers.first).slice(4, 3072)

    actual, original_q6, sorted_q4 = {n, n, suffix}.map do |rows|
      buffers << ML::MetalBuffer.from_array(Array.new(rows + 8, sentinel))
      HeadView.new(buffers.last).slice(4, rows)
    end

    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      op = HeadMetal::Ops.new(encoder, owner)
      op.project("output.weight", input, actual)
      # The Rows overload stays on the original Q6_K vocabulary head.
      op.project("output.weight", HeadMetal::Rows.new(input, 1, 3072, 3072),
        HeadMetal::Rows.new(original_q6, 1, n, n))
      op.reference_sorted_q4_head(head.q4_weight, input, sorted_q4, suffix)

      overlap_buffer = ML::MetalBuffer.from_array(Array.new(n + 8, sentinel))
      buffers << overlap_buffer
      overlap = HeadView.new(overlap_buffer)
      expect_raises(ArgumentError, /buffers/) do
        op.project("output.weight", overlap.slice(4, 3072), overlap.slice(4, n))
      end
      id_output = HeadView.new(head.q6_ids.buffer).slice(0, n)
      expect_raises(ArgumentError, /buffers/) { op.project("output.weight", input, id_output) }
      expect_raises(ArgumentError, /buffers/) { op.project("output.weight", input.slice(0, 3071), actual) }
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait

    got = actual.buffer.read(n + 8)
    got.first(4).should eq(Array.new(4, sentinel))
    got.last(4).should eq(Array.new(4, sentinel))
    q6 = original_q6.buffer.read(n + 8)
    q6.first(4).should eq(Array.new(4, sentinel))
    q6.last(4).should eq(Array.new(4, sentinel))
    q4 = sorted_q4.buffer.read(suffix + 8)
    q4.first(4).should eq(Array.new(4, sentinel))
    q4.last(4).should eq(Array.new(4, sentinel))

    n.times do |row|
      value = got[4 + row]
      raise "Unwritten indexed head row #{row}" unless value.finite? && value.unsafe_as(UInt32) != sentinel.unsafe_as(UInt32)
    end

    prefix.times do |local_row|
      logical_id = q6_ids[local_row].to_i
      actual_bits = got[4 + logical_id].unsafe_as(UInt32)
      reference_bits = q6[4 + logical_id].unsafe_as(UInt32)
      raise "Indexed Q6 row drift at token #{logical_id}" unless actual_bits == reference_bits
    end

    q4_differences = 0
    suffix.times do |local_row|
      logical_id = q4_ids[local_row].to_i
      value = got[4 + logical_id]
      reference = q4[4 + local_row]
      unless (value - reference).abs <= 0.0001_f32 * (1 + reference.abs)
        raise "Indexed Q4 row drift at token #{logical_id}: #{value} vs #{reference}"
      end
      q4_differences += 1 if value != q6[4 + logical_id]
    end
    q4_differences.should be > 0
  ensure
    buffers.each(&.release)
  end
end

describe "Dory2 indexed adaptive vocabulary head" do
  it "scatters both sorted segments through sliced IDs and preserves offset guards" do
    pending!("Set DORY2_GPU_TESTS=1, DORY2_SIX_DIR, DORY2_HEAD_ORDER, DORY2_HEAD_Q4 and DORY2_HEAD_Q6_ROWS") unless ENV["DORY2_GPU_TESTS"]? == "1"
    lease = ML::Metal::ProcessLease.acquire
    begin
      owner = HeadMetal::Weights.new(ENV["DORY2_Q4_GGUF"])
      begin
        native = owner["output.weight"]
        owner.install_trial(ENV["DORY2_SIX_DIR"], "six")
        owner["output.weight"].should eq(native)
        check_indexed_head(owner)
      ensure
        owner.close
      end
    ensure
      lease.close
    end
  end
end
