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
    file.write_bytes(1_u64, format)
    file.write_bytes((integers.size + 1).to_u64, format)
    string.call("general.architecture")
    file.write_bytes(8_u32, format)
    string.call("qwen4exp")
    integers.each do |key, value|
      string.call("qwen4exp.#{key}")
      file.write_bytes(4_u32, format)
      file.write_bytes(value, format)
    end
    string.call("probe.weight")
    file.write_bytes(2_u32, format)
    file.write_bytes(4_u64, format)
    file.write_bytes(3_u64, format)
    file.write_bytes(0_u32, format)
    file.write_bytes(0_u64, format)
    file.write(Bytes.new(((-file.pos) % 32).to_i32))
    [1_f32, 2_f32, 3_f32, 4_f32, 4_f32, 3_f32, 2_f32, 1_f32, -1_f32, 1_f32, -1_f32, 1_f32].each do |value|
      file.write_bytes(value, format)
    end
    file.flush
  end

  describe ML::GGUF::Qwen4::Metal::MappedWeights do
    it "projects and gathers a tensor at a non-page-aligned GGUF offset" do
      lease = ML::Metal::ProcessLease.acquire
      if ML::Metal::Device.init!
        file = File.tempfile("qwen4-mapped", ".gguf")
        begin
          write_qwen4_mapped_fixture(file)
          gguf = ML::GGUF::GGUFFile.new(file.path, mmap_tensors: false)
          begin
            weights = ML::GGUF::Qwen4::Metal::MappedWeights.new(gguf, 4, 3)
            begin
              weights.row("probe.weight", 1).should eq([4_f32, 3_f32, 2_f32, 1_f32])
              weights.project("probe.weight", [1_f32, 2_f32, 3_f32, 4_f32]).should eq([30_f32, 20_f32, 2_f32])
              expect_raises(ArgumentError) { weights.row("probe.weight", 3) }
              expect_raises(ArgumentError) { weights.project("probe.weight", [1_f32]) }
            ensure
              weights.close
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
