require "./spec_helper"
require "../src/ml/formats/gguf/dequant"
require "../src/ml/models/qwen35/qbit/gaussian_codec"
require "../src/ml/core/float16_bits"
require "../src/ml/models/inkling2/metal/cold_p4_codec"
{% if flag?(:darwin) && !flag?(:cpu_only) %}
  require "../src/ml/models/inkling2/metal/cold_p4_pack"
{% end %}

describe ML::GGUF::Inkling2ColdP4Codec do
  codec = ML::GGUF::Inkling2ColdP4Codec
  oracle = ML::GGUF::QwenQBitGaussianCodec
  values_per_head = ML::GGUF::Inkling2ColdP4Codec::VALUES
  row_bytes = ML::GGUF::Inkling2ColdP4Codec::ROW_BYTES

  it "writes 72-byte heads with canonical p4 codes and exact moments" do
    head_rows = 3
    source = Array(UInt16).new(head_rows * values_per_head) do |index|
      row = index // values_per_head
      channel = index % values_per_head
      value = case row
              when 0
                (((channel * 37) % 257) - 128).to_f32 / 19.0_f32
              when 1
                -0.375_f32
              else
                (((channel * 53) % 193) - 96).to_f32 / 23.0_f32
              end
      ML::Float16Bits.truncate_f32(value)
    end
    destination = Array(UInt32).new(head_rows * (row_bytes // sizeof(UInt32)), 0_u32)
    roundtrip = Array(UInt16).new(head_rows * values_per_head, 0_u16)
    f32_roundtrip = Array(Float32).new(head_rows * values_per_head, 0.0_f32)

    codec.encode(source.to_unsafe, destination.to_unsafe, head_rows)
    codec.decode(destination.to_unsafe, roundtrip.to_unsafe, head_rows)
    codec.decode_f32(destination.to_unsafe, f32_roundtrip.to_unsafe, head_rows)

    head_rows.times do |row|
      source_offset = row * values_per_head
      values = Array(Float32).new(values_per_head) do |channel|
        ML::GGUF::Dequant.fp16_to_f32(source[source_offset + channel])
      end
      expected = oracle.encode(values, values_per_head, 4)
      decoded = oracle.decode(expected)
      record = destination.to_unsafe + row.to_i64 * (row_bytes // sizeof(UInt32))

      record[0].should eq(IO::ByteFormat::LittleEndian.decode(UInt32, expected.payload[0, 4]))
      record[1].should eq(IO::ByteFormat::LittleEndian.decode(UInt32, expected.payload[4, 4]))

      values_per_head.times do |channel|
        code = ((record[2 + channel // 8] >> ((channel % 8) * 4)) & 0xf_u32).to_u8
        expected_code = 0_u8
        plane_bytes = values_per_head // 8
        total_bits = plane_bytes * 8
        bit_index = (total_bits - 1) - (channel ^ 7)
        byte_offset = bit_index // 8
        bit_mask = 1_u8 << (bit_index % 8)
        4.times do |plane|
          plane_offset = 8 + plane * plane_bytes
          if (expected.payload[plane_offset + byte_offset] & bit_mask) != 0
            expected_code |= 1_u8 << (3 - plane)
          end
        end
        code.should eq(expected_code)
        codec.decode_channel(record, channel).unsafe_as(UInt32).should eq(decoded[channel].unsafe_as(UInt32))
        expected_half = ML::Float16Bits.truncate_f32(decoded[channel])
        codec.decode_f16_bits(record, channel).should eq(expected_half)
        roundtrip[row * values_per_head + channel].should eq(expected_half)
        f32_roundtrip[row * values_per_head + channel].unsafe_as(UInt32).should eq(decoded[channel].unsafe_as(UInt32))
      end
    end
  end

  it "converts every binary16 bit pattern exactly like GGUF dequantization" do
    65_536.times do |bits|
      half = bits.to_u16
      expected = ML::GGUF::Dequant.fp16_to_f32(half)
      actual = codec.fp16_to_f32(half)
      unless actual.unsafe_as(UInt32) == expected.unsafe_as(UInt32)
        fail "binary16 conversion differs for 0x#{bits.to_s(16)}"
      end
    end
  end

  it "reconstructs packed P4 directly to Float32 without half rounding" do
    source = Array(UInt16).new(values_per_head) do |channel|
      value = (((channel * 37) % 257) - 128).to_f32 / 19.0_f32
      ML::Float16Bits.truncate_f32(value)
    end
    packed = Array(UInt32).new(row_bytes // sizeof(UInt32), 0_u32)
    legacy = Array(UInt16).new(values_per_head, 0_u16)
    reconstructed = Array(Float32).new(values_per_head, 0.0_f32)

    codec.encode(source.to_unsafe, packed.to_unsafe, 1)
    codec.decode(packed.to_unsafe, legacy.to_unsafe, 1)
    codec.decode_f32(packed.to_unsafe, reconstructed.to_unsafe, 1)

    differs_from_half = false
    values_per_head.times do |channel|
      scalar = codec.decode_channel(packed.to_unsafe, channel)
      reconstructed[channel].unsafe_as(UInt32).should eq(scalar.unsafe_as(UInt32))
      legacy_f32 = codec.fp16_to_f32(legacy[channel])
      differs_from_half ||= legacy_f32.unsafe_as(UInt32) != scalar.unsafe_as(UInt32)
    end
    differs_from_half.should be_true
  end

  it "leaves an empty output untouched and rejects a negative head count" do
    source = Pointer(UInt16).null
    packed = Array(UInt32).new(ML::GGUF::Inkling2ColdP4Codec::ROW_WORDS, 0xdeadbeef_u32)
    restored = Pointer(UInt16).null
    restored_f32 = Array(Float32).new(values_per_head, 0x12345678_u32.unsafe_as(Float32))

    codec.encode(source, packed.to_unsafe, 0)
    codec.decode(packed.to_unsafe, restored, 0)
    codec.decode_f32(packed.to_unsafe, restored_f32.to_unsafe, 0)
    packed.each { |word| word.should eq(0xdeadbeef_u32) }
    restored_f32.each { |value| value.unsafe_as(UInt32).should eq(0x12345678_u32) }
    expect_raises(ArgumentError, /head row count/) do
      codec.encode(source, packed.to_unsafe, -1)
    end
    expect_raises(ArgumentError, /head row count/) do
      codec.decode(packed.to_unsafe, restored, -1)
    end
    expect_raises(ArgumentError, /head row count/) do
      codec.decode_f32(packed.to_unsafe, restored_f32.to_unsafe, -1)
    end
  end

  it "rejects non-finite FP16 source values" do
    source = Array(UInt16).new(values_per_head, 0_u16)
    source[37] = 0xfc00_u16
    destination = Array(UInt32).new(ML::GGUF::Inkling2ColdP4Codec::ROW_WORDS, 0_u32)

    expect_raises(ArgumentError, /must be finite/) do
      codec.encode(source.to_unsafe, destination.to_unsafe, 1)
    end
  end
end

{% if flag?(:darwin) && !flag?(:cpu_only) %}
  describe ML::GGUF::Inkling2ColdP4Pack do
    it "matches canonical bytes for mixed-scale halves, cancellation, and rounding boundaries" do
      next unless ML::Metal::Device.available?

      codec = ML::GGUF::Inkling2ColdP4Codec
      heads = 16_393
      values = ML::GGUF::Inkling2ColdP4Codec::VALUES
      words = ML::GGUF::Inkling2ColdP4Codec::ROW_WORDS
      rng = Random.new(0x49533250_u64)
      input = Array(UInt16).new(heads * values) do |index|
        channel = index % values
        case index // values
        when 0 then 0x8000_u16 # All negative zeros, which the CPU sums from positive zero.
        when 1 then (channel.even? ? 0x7bff_u16 : 0xfbff_u16)
        when 2 then (channel.even? ? 0x63ff_u16 : 0x6400_u16)
        when 3 then (channel.even? ? 0x0001_u16 : 0x8001_u16)
        when 4
          # Cancellation down to one minimum FP16 subnormal.
          if channel < 126
            channel.even? ? 0x7bff_u16 : 0xfbff_u16
          else
            (channel - 126).to_u16
          end
        when 5 then 0x7bff_u16
        when 6, 7
          # Put sigma just below and just above the binary32 midpoint at 512.
          magnitude = case channel
                      when 0, 1 then 0x6c00_u16
                      when 2..5 then 0x3c00_u16
                      when 6, 7 then index // values == 7 ? 0x1000_u16 : 0_u16
                      else           0_u16
                      end
          channel.even? ? magnitude : magnitude | 0x8000_u16
        else
          bits = rng.rand(65_536).to_u16
          (bits & 0x7c00_u16) == 0x7c00_u16 ? bits - 0x0400_u16 : bits
        end
      end
      expected = Array(UInt32).new(heads * words, 0_u32)
      codec.encode(input.to_unsafe, expected.to_unsafe, heads)
      expected[6 * words + 1].should eq(512.0_f32.unsafe_as(UInt32))
      expected[7 * words + 1].should eq(expected[6 * words + 1] + 1)
      source = ML::MetalBuffer.new(input.size.to_i64 * sizeof(UInt16))
      destination = ML::MetalBuffer.new((heads.to_i64 + 4) * ML::GGUF::Inkling2ColdP4Codec::ROW_BYTES)
      packer = nil.as(ML::GGUF::Inkling2ColdP4Pack?)
      begin
        packer = ML::GGUF::Inkling2ColdP4Pack.new
        source.write_bytes(input.to_unsafe.as(UInt8*), source.size)
        output = Slice.new(destination.contents.as(UInt32*), (heads + 4) * words)
        output.fill(0x12345678_u32)
        packer.pack(source, destination, heads)
        first_mismatch = expected.each_index.find { |word| output[word] != expected[word] }
        first_mismatch.should be_nil
        output[expected.size, 4 * words].all? { |word| word == 0x12345678_u32 }.should be_true

        # A failure on the last live lane must not poison the next pack.
        halves = source.contents.as(UInt16*)
        halves[5 * values - 1] = 0x7e00_u16
        expect_raises(ArgumentError, /must be finite/) { packer.pack(source, destination, 5) }
        halves[5 * values - 1] = input[5 * values - 1]
        output.fill(0x12345678_u32)
        packer.pack(source, destination, 5)
        output[0, 5 * words].should eq(Slice.new(expected.to_unsafe, 5 * words))
        output[5 * words, 3 * words].all? { |word| word == 0x12345678_u32 }.should be_true
      ensure
        packer.try(&.close)
        source.release
        destination.release
      end
    end
  end
{% end %}
