require "./spec_helper"
require "../src/ml/models/qwen4/metal/mapped_weights"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private def write_qwen4_mapped_fixture(file : File) : Nil
    format = IO::ByteFormat::LittleEndian
    string = ->(value : String) do
      file.write_bytes(value.bytesize.to_u64, format)
      file << value
    end
    integers = {
      "embedding_length"                  => 256_u32,
      "expert_feed_forward_length"        => 256_u32,
      "expert_shared_feed_forward_length" => 32_u32,
      "expert_count"                      => 1_u32,
      "expert_used_count"                 => 1_u32,
    }
    file << "GGUF"
    file.write_bytes(3_u32, format)
    file.write_bytes(3_u64, format)
    file.write_bytes((integers.size + 1).to_u64, format)
    string.call("general.architecture")
    file.write_bytes(8_u32, format)
    string.call("qwen4exp")
    integers.each do |key, value|
      string.call("qwen4exp.#{key}")
      file.write_bytes(4_u32, format)
      file.write_bytes(value, format)
    end
    offsets = {0_i64, 64_i64, 65_536_i64}
    ["blk.0.probe.weight", "blk.0.other.weight", "blk.1.probe.weight"].each_with_index do |name, index|
      string.call(name)
      file.write_bytes(2_u32, format)
      file.write_bytes(4_u64, format)
      file.write_bytes(3_u64, format)
      file.write_bytes(0_u32, format)
      file.write_bytes(offsets[index].to_u64, format)
    end
    file.write(Bytes.new(((-file.pos) % 32).to_i32))
    data_start = file.pos
    offsets.each_with_index do |offset, index|
      file.seek(data_start + offset)
      [1_f32, 2_f32, 3_f32, 4_f32, 4_f32, 3_f32, 2_f32, 1_f32, -1_f32, 1_f32, -1_f32, 1_f32].each do |value|
        file.write_bytes(value * (index + 1), format)
      end
      file.write(Bytes.new(16))
    end
    file.flush
  end

  describe ML::GGUF::Qwen4::Metal::MappedWeights do
    it "keeps staged dense views until close and releases uncached views at layer switches" do
      lease = ML::Metal::ProcessLease.acquire
      if ML::Metal::Device.init!
        file = File.tempfile("qwen4-mapped", ".gguf")
        begin
          write_qwen4_mapped_fixture(file)
          gguf = ML::GGUF::GGUFFile.new(file.path, mmap_tensors: false)
          begin
            {false, true}.each do |cache|
              weights = ML::GGUF::Qwen4::Metal::MappedWeights.new(gguf, 4, 3, staged: cache, cache_dense_weights: cache)
              begin
                baseline = ML::MetalBuffer.stats[:live_buffers]
                input = [1_f32, 2_f32, 3_f32, 4_f32]
                weights.row("blk.0.probe.weight", 1).should eq([4_f32, 3_f32, 2_f32, 1_f32])
                weights.row("blk.1.probe.weight", 2, mapped: true).should eq([-3_f32, 3_f32, -3_f32, 3_f32])
                expect_raises(ArgumentError) { weights.row("blk.1.probe.weight", 3, mapped: true) }
                weights.project("blk.0.probe.weight", input).should eq([30_f32, 20_f32, 2_f32])
                first = weights.vector_view("blk.0.probe.weight").buffer
                ML::MetalBuffer.stats[:live_buffers].should eq(baseline + 1)
                weights.project("blk.0.other.weight", input).should eq([60_f32, 40_f32, 4_f32])
                ML::MetalBuffer.stats[:live_buffers].should eq(baseline + 1)
                weights.project("blk.1.probe.weight", input).should eq([90_f32, 60_f32, 6_f32])
                first.valid?.should eq(cache)
                ML::MetalBuffer.stats[:live_buffers].should eq(baseline + (cache ? 2 : 1))
                expect_raises(ArgumentError, /one weight owner/) do
                  weights.encode do |_encoder|
                    weights.vector_view("blk.0.probe.weight")
                    weights.vector_view("blk.1.probe.weight")
                  end
                end
                weights.project("blk.1.probe.weight", input).should eq([90_f32, 60_f32, 6_f32])
                expect_raises(ArgumentError) { weights.row("blk.0.probe.weight", 3) }
                expect_raises(ArgumentError) { weights.project("blk.0.probe.weight", [1_f32]) }
                weights.close
                weights.close
                first.valid?.should be_false
                ML::MetalBuffer.stats[:live_buffers].should eq(baseline - 3)
                expect_raises(IO::Error, /closed/) { weights.project("blk.0.probe.weight", input) }
                expect_raises(IO::Error, /closed/) { weights.row("blk.1.probe.weight", 2, mapped: true) }
              ensure
                weights.close
              end
            end
          ensure
            gguf.close
          end
        ensure
          file.close
          file.delete
        end
      else
        pending! "Metal device unavailable"
      end
    ensure
      lease.try &.close
    end
  end
{% end %}
