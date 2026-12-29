require "spec"
require "./gdp_v_trial"
require "../../src/ml/metal/process_lease"

private alias VMetal = ML::Dory2::Metal

private def v_rows(buffer : ML::MetalBuffer, n : Int32, width : Int32) : VMetal::Rows
  VMetal::Rows.new(ML::Dory2::View.new(buffer, 0_i64, n.to_i64 * width * 4), n, width, width)
end

# Compare the grouped GDP projection with the standalone Q4_K kernel using
# the selected tensor. Include a partial prefill tile and a single decode row.
private def check_v_projection(weights, prefix, n)
  buffers = [] of ML::MetalBuffer
  begin
    buffers << ML::MetalBuffer.from_array(Array(Float32).new(n * 3072) { |i| ((i * 17) % 101 - 50).to_f32 / 57 })
    input = v_rows(buffers.first, n, 3072)
    mixed, z, alpha, beta, reference = {11264, 3072, 96, 288, 9216}.map do |width|
      buffers << ML::MetalBuffer.from_array(Array(Float32).new(n * width, Float32::NAN))
      v_rows(buffers.last, n, width)
    end
    command = ML::Metal::CommandBuffer.new
    encoder = ML::Metal::ComputeEncoder.new(command)
    begin
      VMetal::Ops.new(encoder, weights).gdp_projections(prefix, input, mixed, z, alpha, beta)
      VMetal::Ops.new(encoder, weights, strict_prefill: n == 1).project(prefix + "attn_v.weight", input, reference)
    ensure
      encoder.end_encoding
    end
    command.commit_and_wait
    actual = buffers[1].read(n * 11264)
    expected = buffers.last.read(n * 9216)
    expected.each_with_index do |value, i|
      got = actual[(i // 9216) * 11264 + i % 9216]
      unless value.finite? && value.unsafe_as(UInt32) == got.unsafe_as(UInt32)
        raise "Grouped V mismatch at #{prefix} n=#{n} index=#{i}"
      end
    end
  ensure
    buffers.each(&.release)
  end
end

describe "Dory2 Q4_K GDP V overlay" do
  it "uses the authenticated payload for both decode and prefill and leaves other bindings alone" do
    pending!("Set DORY2_GPU_TESTS=1 and DORY2_GDP_V_DIR") unless ENV["DORY2_GPU_TESTS"]? == "1" && ENV["DORY2_GDP_V_DIR"]?
    dir = ENV["DORY2_GDP_V_DIR"]
    manifest = Dory2Reference::GDPVTrial::Manifest.new(dir)
    lease = ML::Metal::ProcessLease.acquire
    begin
      owner = VMetal::Weights.new(ENV["DORY2_Q4_GGUF"])
      begin
        untouched = owner.inspector.tensors.keys - manifest.tensors.map(&.name)
        previous = untouched.to_h { |name| {name, {owner.inspector.tensor(name), owner[name]}} }
        owner.install_gdp_v_trial(dir)
        expect_raises(Exception, /unused quantized owner/) { owner.install_gdp_v_trial(dir) }
        previous.each do |name, pair|
          {owner.inspector.tensor(name), owner[name]}.should eq(pair)
        end
        manifest.tensors.each do |entry|
          owner.inspector.tensor(entry.name).type.q4_k?.should be_true
          view = owner[entry.name]
          {% if flag?(:dory2_wave_gdp) || flag?(:dory2_zip_gdp) || flag?(:dory2_short_gdp) || flag?(:dory2_direct_gdp) %}
            decode = owner.gdp_decode_weight(entry.name)
            decode.buffer.should_not eq(view.buffer)
            {% if flag?(:dory2_direct_gdp) %}
              {% if flag?(:dory2_prefix_q4) %}
                native = view
                source = Bytes.new(native.buffer.contents.as(UInt8*) + native.offset, native.size.to_i, read_only: true)
                decode.size.should eq(VMetal::Q4Prefix.packed_bytes(source))
              {% else %}
                decode.size.should eq(9216_i64 * VMetal::Weights::DirectRow::ROW_BYTES)
              {% end %}
              decode.buffer.size.should eq(decode.size)
            {% elsif flag?(:dory2_short_gdp) %}
              decode.size.should eq(9216_i64 * VMetal::Q4Short::ROW_BYTES)
              decode.buffer.size.should eq(decode.size)
            {% else %}
              decode.size.should eq(view.size)
            {% end %}
            owner.gdp_decode_weight(entry.name).should eq(decode)
          {% else %}
            owner.gdp_decode_weight(entry.name).should eq(view)
          {% end %}
          bytes = Bytes.new(view.buffer.contents.as(UInt8*) + view.offset, view.size.to_i)
          Digest::SHA256.hexdigest(bytes).should eq(entry.payload_sha256)
          {1, 13}.each { |n| check_v_projection(owner, "blk.#{entry.physical_id}.", n) }
        end
      ensure
        owner.close
      end
    ensure
      lease.close
    end
  end
end
