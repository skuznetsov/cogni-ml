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
