require "spec"
require "../src/ml/models/dory2/lut8_bundle"

private alias Bundle = ML::Dory2::LUT8Bundle

private def bundle_fixture(ids = [6], first_scale = 0x3c00_u16)
  model = Digest::SHA256.digest("base")
  io = IO::Memory.new
  io << "DORYLUT1"
  io.write(model)
  io.write_bytes(ids.size.to_u32, IO::ByteFormat::LittleEndian)
  bytes = Bytes.new(Bundle::MATRIX_BYTES)
  256.times { |i| IO::ByteFormat::LittleEndian.encode(first_scale, bytes[i * 4, 2]) }
  ids.each do |id|
    key = Bytes.new(4)
    IO::ByteFormat::LittleEndian.encode(id.to_u32, key)
    io.write(key)
    io.write(Digest::SHA256.new.update(model).update(key).update(bytes).final)
    io.write(bytes)
  end
  {io.to_slice, model}
end

describe Bundle do
  it "binds LUT bytes to the base GGUF and physical layer" do
    bytes, model = bundle_fixture
    seen = [] of Int32
    Bundle.read(IO::Memory.new(bytes), model, [6, 17]) do |id, data|
      seen << id
      data.size.should eq(20_055_040)
    end
    seen.should eq([6])
    expect_raises(ArgumentError) do
      Bundle.read(IO::Memory.new(bytes), Digest::SHA256.digest("other"), [6]) { fail "wrong base" }
    end
    bytes[44] = 17
    expect_raises(ArgumentError) do
      Bundle.read(IO::Memory.new(bytes), model, [6, 17]) { fail "wrong address" }
    end
  end

  it "rejects malformed or nonfinite tables, damaged bytes and unexpected layers" do
    bytes, model = bundle_fixture
    expect_raises(ArgumentError) { Bundle.read(IO::Memory.new(bytes), model, [1]) { fail "unexpected" } }
    expect_raises(IO::EOFError) { Bundle.read(IO::Memory.new(bytes[0...-1]), model, [6]) { fail "partial" } }
    bytes[-1] ^= 1_u8
    expect_raises(ArgumentError) { Bundle.read(IO::Memory.new(bytes), model, [6]) { fail "damaged" } }
    invalid, _ = bundle_fixture(first_scale: 0x7c00_u16)
    expect_raises(ArgumentError) { Bundle.read(IO::Memory.new(invalid), model, [6]) { fail "nonfinite" } }
    bytes[-1] ^= 1_u8
    extended = IO::Memory.new
    extended.write(bytes)
    extended.write_byte(0_u8)
    extended.rewind
    expect_raises(ArgumentError) { Bundle.read(extended, model, [6]) { } }
    bytes[40] = 0
    expect_raises(ArgumentError) { Bundle.read(IO::Memory.new(bytes), model, [6]) { fail "empty" } }
    duplicate, _ = bundle_fixture([6, 6])
    expect_raises(ArgumentError) { Bundle.read(IO::Memory.new(duplicate), model, [6, 17]) { } }
  end
end

private def joint_fixture(block_size = 210, changes = [{0, 7}, {191, 8}, {211, 12}])
  old, model = bundle_fixture
  up = old[80, Bundle::MATRIX_BYTES]
  key = IO::Memory.new
  [6, block_size, changes.size].each { |v| key.write_bytes(v.to_u32, IO::ByteFormat::LittleEndian) }
  delta = IO::Memory.new
  changes.each do |(offset, code)|
    delta.write_bytes(offset.to_u32, IO::ByteFormat::LittleEndian)
    delta.write_byte(code.to_u8)
  end
  io = IO::Memory.new
  io << "DORYLUT2"
  io.write(old[8, 36])
  io.write(key.to_slice)
  io.write(Digest::SHA256.new.update(model).update(key.to_slice).update(up).update(delta.to_slice).final)
  io.write(up)
  io.write(delta.to_slice)
  {io.to_slice, model}
end

describe Bundle do
  it "binds both projections and permits only ordered native code-byte changes" do
    {210 => [{0, 7}, {191, 8}, {211, 12}], 144 => [{16, 7}, {143, 8}, {160, 12}]}.each do |stride, changes|
      bytes, model = joint_fixture(stride, changes)
      Bundle.read_pairs(IO::Memory.new(bytes), model, [6]) do |id, up, patch|
        id.should eq(6)
        up.size.should eq(Bundle::MATRIX_BYTES)
        data = Bytes.new(3072 * 48 * stride)
        patch.not_nil!.apply(data)
        changes.each { |(offset, value)| data[offset].should eq(value) }
        data.count { |v| v != 0 }.should eq(3)
        expect_raises(ArgumentError) { patch.not_nil!.apply(Bytes.new(data.size - 1)) }
      end
      expect_raises(ArgumentError) { Bundle.read(IO::Memory.new(bytes), model, [6]) { } }
      bytes[-1] ^= 1_u8
      expect_raises(ArgumentError) { Bundle.read_pairs(IO::Memory.new(bytes), model, [6]) { } }
    end
    bytes, model = joint_fixture(0, [] of {Int32, Int32})
    Bundle.read_pairs(IO::Memory.new(bytes), model, [6]) { |_, _, patch| patch.should be_nil }
    v1, _ = bundle_fixture
    Bundle.read_pairs(IO::Memory.new(v1), model, [6]) { |_, _, patch| patch.should be_nil }
  end

  it "rejects patches to scales, duplicate addresses, invalid extents and block types" do
    [{210, [192]}, {144, [15]}, {144, [144]}, {210, [1, 1]}, {210, [5, 1]},
     {210, [210 * 3072 * 48]}, {123, [16]}, {0, [16]}, {144, [] of Int32}].each do |(stride, offsets)|
      data, model = joint_fixture(stride, offsets.map { |p| {p, 1} })
      expect_raises(ArgumentError) { Bundle.read_pairs(IO::Memory.new(data), model, [6]) { fail "bad patch" } }
    end
  end
end
