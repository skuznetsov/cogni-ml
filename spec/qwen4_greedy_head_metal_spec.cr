require "spec"
require "../src/ml/models/qwen4/metal/greedy_head"
require "../src/ml/metal/process_lease"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  private alias Qwen4GreedyHead = ML::GGUF::Qwen4::Metal::GreedyHead

  describe Qwen4GreedyHead do
    it "reduces independent tokens with tied rows and a partial vocabulary tile" do
      lease = ML::Metal::ProcessLease.acquire
      begin
        pending!("Metal device is unavailable") unless ML::Metal::Device.init!
        hidden, vocab = 768, 14
        type = ML::GGUF::TensorType::Q6_K
        blocks = hidden // type.block_elements
        weights = ML::MetalBuffer.new(vocab.to_i64 * blocks * type.block_bytes)
        mixed = ML::MetalBuffer.from_array(Array(Float32).new(2 * hidden) { |i| i < hidden ? 1_f32 : -1_f32 })
        head = Qwen4GreedyHead.new(hidden, vocab, 2)
        begin
          # Rows 3, 7 and 12 tie at +1. The last row is the only row at -1.
          bytes = weights.contents.as(UInt8*)
          vocab.times do |row|
            low_byte = row == 13 ? 0xff_u8 : row.in?({3, 7, 12}) ? 0x11_u8 : 0_u8
            high_byte = row == 13 ? 0x55_u8 : 0xaa_u8
            blocks.times do |block|
              offset = (row * blocks + block) * type.block_bytes
              Slice.new(bytes + offset, 128).fill(low_byte)
              Slice.new(bytes + offset + 128, 64).fill(high_byte)
              Slice.new(bytes + offset + 192, 16).fill(1_u8)
              bytes[offset + 208] = 0_u8
              bytes[offset + 209] = 0x3c_u8 # FP16 scale = 1
            end
          end

          {1, 2}.each do |tokens|
            ML::Metal::Dispatch.execute_sequence do |command|
              encoder = ML::Metal::ComputeEncoder.new(command)
              begin
                head.encode(encoder, Qwen4GreedyHead::View.new(weights), Qwen4GreedyHead::View.new(mixed), tokens)
              ensure
                encoder.end_encoding
              end
            end
            head.read(0).should eq(3)
            head.read(1).should eq(13) if tokens == 2
          end
        ensure
          head.close
          mixed.release
          weights.release
        end
      ensure
        lease.close
      end
    end
  end
{% end %}
