require "spec"
require "../scripts/dory2_reference/kv_delta_attention"

# One partial page. Logical order starts with a patched delta, while the P8
# and FP16 records are stored first to preserve their natural alignment.
private def delta_fixture
  bytes = Bytes.new(896)
  bytes[0, 4].copy_from("DVV2".to_slice)
  bytes[4] = 8
  bytes[8] = 64
  bytes[16] = 48
  [0x2064, 0xf000, 0xe024, 120, 138, 156, 174, 192].each_with_index do |d, i|
    IO::ByteFormat::LittleEndian.encode(d.to_u16, bytes[20 + i * 2, 2])
  end
  bytes[48 + 136, 4].fill(255_u8)
  bytes[448 + 72] = 4
  bytes[448 + 75] = 8
  bytes
end

describe Dory2Reference::KVDeltaAttention::Payload do
  it "locates mixed records by logical vector, including patch padding" do
    payload = Dory2Reference::KVDeltaAttention::Payload.new(String.new(delta_fixture), 1)
    payload.records.map(&.offset).should eq([448, 48, 192, 528, 600, 672, 744, 816])
    payload.records.map(&.tag).should eq([2, 15, 14, 0, 0, 0, 0, 0])
    payload.records.map(&.bytes).should eq([80, 144, 256, 72, 72, 72, 72, 72])
  end

  it "rejects invalid offsets, tags, channels, FP16 bits and nonzero padding before dispatch" do
    {16 => 49, 20 => 101, 21 => 0x90, 36 => 1, 193 => 0x7c,
     520 => 128, 523 => 4, 525 => 0x7c, 526 => 1, 895 => 1}.each do |offset, value|
      bytes = delta_fixture
      bytes[offset] = value.to_u8
      expect_raises(ArgumentError) do
        Dory2Reference::KVDeltaAttention::Payload.new(String.new(bytes), 1)
      end
    end
    bytes = delta_fixture
    bytes[48 + 136] = 0
    bytes[48 + 140] = 0x7c
    expect_raises(ArgumentError) do
      Dory2Reference::KVDeltaAttention::Payload.new(String.new(bytes), 1)
    end
  end

  it "requires a matching vector count and complete final page" do
    {0, 15, 32, 824, 895}.each do |size|
      expect_raises(ArgumentError) do
        Dory2Reference::KVDeltaAttention::Payload.new(String.new(delta_fixture[0, size]), 1)
      end
    end
    expect_raises(ArgumentError) do
      Dory2Reference::KVDeltaAttention::Payload.new(String.new(delta_fixture), 2)
    end
  end
end
