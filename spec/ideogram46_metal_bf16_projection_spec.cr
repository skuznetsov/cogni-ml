require "./spec_helper"
require "digest/sha256"
require "json"
require "../src/ml/models/ideogram46/metal/bf16_projection"
require "../src/ml/metal/process_lease"

private alias Ideogram46BF16Projection = ML::Ideogram46::Metal::BF16Projection

describe "Ideogram 4.6 BF16 block-0 Q/K/V projection contract" do
  it "uses the split weight names from the pinned transformer index in Q, K, V order" do
    Ideogram46BF16Projection::QKV_WEIGHT_NAMES.should eq({
      "layers.0.attention.to_q.weight",
      "layers.0.attention.to_k.weight",
      "layers.0.attention.to_v.weight",
    })
  end
end

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private def ideogram46_bf16_artifact_tensor(
    artifact_dir : String, manifest : JSON::Any, name : String,
  ) : Bytes
    descriptor = manifest["tensors"][name]
    path = File.join(artifact_dir, descriptor["filename"].as_s)
    bytes = File.read(path).to_slice.dup
    Digest::SHA256.hexdigest(bytes).should eq(descriptor["sha256"].as_s)
    bytes
  end

  private def ideogram46_bf16_value(bits : Bytes, index : Int32) : Float32
    offset = index * 2
    word = bits[offset].to_u32 | (bits[offset + 1].to_u32 << 8)
    (word << 16).unsafe_as(Float32)
  end

  private def ideogram46_bf16_ordered(bits : Bytes, index : Int32) : Int32
    offset = index * 2
    word = bits[offset].to_u32 | (bits[offset + 1].to_u32 << 8)
    if word & 0x8000_u32 != 0
      0x8000 - (word & 0x7fff_u32).to_i32
    else
      0x8000 + word.to_i32
    end
  end

  if artifact_dir = ENV["IDEOGRAM46_BF16_QKV_ARTIFACT_DIR"]?
    describe "optional true-weight block-0 parity" do
      it "matches the PyTorch BF16 Q/K/V capture within two BF16 ULPs" do
        artifact_path = ENV["IDEOGRAM46_BF16_QKV_ARTIFACT_DIR"]? ||
                        raise "IDEOGRAM46_BF16_QKV_ARTIFACT_DIR is required"
        manifest = JSON.parse(File.read(File.join(artifact_path, "manifest.json")))
        manifest["schema_version"].as_i.should eq(1)
        manifest["upstream_revision"].as_s.should eq(
          "8d4685de27e2ba222dee8c757842c923f4cbb67d"
        )
        manifest["weights_revision"].as_s.should eq(
          "3293483fef40536b15b2edbb9696ecb870432493"
        )

        weight_names = Ideogram46BF16Projection::QKV_WEIGHT_NAMES
        weights = weight_names.map { |name| ideogram46_bf16_artifact_tensor(artifact_path, manifest, name) }
        weight_names.each_with_index do |name, index|
          manifest["tensors"][name]["dtype"].as_s.should eq("BF16")
          manifest["tensors"][name]["shape"].as_a.map(&.as_i).should eq([4608, 4608])
          weights[index].size.should eq(4608 * 4608 * 2)
        end

        input_bytes = ideogram46_bf16_artifact_tensor(artifact_path, manifest, "input")
        expected = ideogram46_bf16_artifact_tensor(artifact_path, manifest, "qkv")
        input_shape = manifest["tensors"]["input"]["shape"].as_a.map(&.as_i)
        output_shape = manifest["tensors"]["qkv"]["shape"].as_a.map(&.as_i)
        manifest["tensors"]["input"]["dtype"].as_s.should eq("BF16")
        manifest["tensors"]["qkv"]["dtype"].as_s.should eq("BF16")
        input_shape.size.should eq(3)
        output_shape.should eq([1, input_shape[1], 13824])
        tokens = input_shape[1].to_i32
        input_bytes.size.should eq(tokens * 4608 * 2)
        expected.size.should eq(tokens * 13824 * 2)

        lease = ML::Metal::ProcessLease.acquire
        unless ML::Metal::Device.init!
          pending! "Metal device is unavailable"
          lease.close
          next
        end

        buffers = [] of ML::MetalBuffer
        begin
          weight_buffers = weights.map do |bytes|
            buffer = ML::MetalBuffer.new(bytes.size.to_i64)
            buffer.write_bytes(bytes.to_unsafe, bytes.size)
            buffers << buffer
            buffer
          end
          input_buffer = ML::MetalBuffer.new(input_bytes.size.to_i64)
          input_buffer.write_bytes(input_bytes.to_unsafe, input_bytes.size)
          buffers << input_buffer
          output_bytes = expected.size
          output_buffer = ML::MetalBuffer.new(output_bytes.to_i64)
          buffers << output_buffer

          command = ML::Metal::CommandBuffer.new
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            encoded = Ideogram46BF16Projection.encode(
              encoder,
              Ideogram46BF16Projection::View.new(weight_buffers[0]),
              Ideogram46BF16Projection::View.new(weight_buffers[1]),
              Ideogram46BF16Projection::View.new(weight_buffers[2]),
              Ideogram46BF16Projection::View.new(input_buffer),
              Ideogram46BF16Projection::View.new(output_buffer),
              4608, 4608, tokens
            )
            encoded.should be_true
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait

          actual = Bytes.new(output_bytes)
          output_buffer.read_bytes(actual.to_unsafe, actual.size)
          maxima = Array(Int32).new(3, 0)
          max_absolute = Array(Float64).new(3, 0.0)
          per_projection = tokens * 4608
          3.times do |projection|
            per_projection.times do |index|
              packed_index = (index // 4608) * 13824 + projection * 4608 + index % 4608
              got = ideogram46_bf16_value(actual, packed_index)
              want = ideogram46_bf16_value(expected, packed_index)
              raise "non-finite BF16 QKV value at projection=#{projection}, index=#{index}" unless got.finite? && want.finite?
              ulp = (ideogram46_bf16_ordered(actual, packed_index) -
                     ideogram46_bf16_ordered(expected, packed_index)).abs
              maxima[projection] = Math.max(maxima[projection], ulp)
              max_absolute[projection] = Math.max(max_absolute[projection], (got - want).abs.to_f64)
            end
          end
          unless maxima.all? { |value| value <= 2 }
            raise "BF16 QKV capture mismatch: max_ulp_qkv=#{maxima}, max_abs_qkv=#{max_absolute}"
          end
        ensure
          buffers.each(&.release)
          lease.close
        end
      end
    end
  end
{% end %}
