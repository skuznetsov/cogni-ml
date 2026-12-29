require "spec"
require "./g32_six_probe_data"

private alias ProbeData = Dory2Reference::G32::SixProbeData

describe ProbeData do
  it "replaces all 96 stream IDs without modifying counts, descriptors, headers or codes" do
    random = Random.new(101_u64)
    data = Bytes.new(2 * 1840) { random.rand(256).to_u8 }
    original = data.dup
    ProbeData.prepare!(data, "identity")
    2.times do |row|
      start = row * 1840
      data[start, 48].should eq(original[start, 48])
      data[start + 304, 1536].should eq(original[start + 304, 1536])
      96.times do |group|
        s = start + 48 + (group % 16) * 16
        w = s + 2 * (group // 16)
        data[w].should eq(original[w])
        (data[w + 1] & 15).should eq(original[w + 1] & 15)
        hi = IO::ByteFormat::LittleEndian.decode(UInt32, data[s + 12, 4])
        (hi >> 18).should eq(IO::ByteFormat::LittleEndian.decode(UInt32, original[s + 12, 4]) >> 18)
        (((hi >> (3 * (group // 16))) & 7) * 16 + (data[w + 1] >> 4)).should eq(group)
      end
    end
    copy = data.dup
    ProbeData.prepare!(data, "identity")
    data.should eq(copy)
  end

  it "repeats exactly the first 512 complete rows with no change to the originals" do
    data = Bytes.new(1024 * 1840) { |i| (i % 251).to_u8 }
    original = data.dup
    ProbeData.prepare!(data, "original")
    data.should eq(original)
    ProbeData.prepare!(data, "tiled")
    data[0, 512 * 1840].should eq(original[0, 512 * 1840])
    data[512 * 1840, 512 * 1840].should eq(original[0, 512 * 1840])
  end

  it "rejects unknown probes, truncated rows and partial tiles before writing" do
    [{"unknown", 1840}, {"identity", 1839}, {"tiled", 513 * 1840}, {"original", 0}].each do |mode, size|
      data = Bytes.new(size, 0x55_u8)
      copy = data.dup
      expect_raises(ArgumentError) { ProbeData.prepare!(data, mode) }
      data.should eq(copy)
    end
  end
end
