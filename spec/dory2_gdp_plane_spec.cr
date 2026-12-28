require "spec"
require "../src/ml/models/dory2/metal/gdp_plane"

private alias GDPPlane = ML::Dory2::Metal::GDPPlane

describe GDPPlane do
  it "preserves every Q6 block byte and maps each SIMD lane to its original words" do
    rows = 3
    original = Bytes.new(rows * GDPPlane::Q6_ROW_BYTES) { |i| ((i * 53 + i // 17) & 255).to_u8 }
    packed = Bytes.new(original.size, 0xa5_u8)
    GDPPlane.pack_q6_k_matrix!(original, rows, packed)
    GDPPlane::Q6_ROW_BYTES.should eq(2520)
    GDPPlane::Q6_ROWS.should eq(9216)
    (GDPPlane::Q6_CODES_ROW_BYTES % 128).should eq(0)
    (GDPPlane::Q6_CODE_WAVE_BYTES % 128).should eq(0)
    (GDPPlane::Q6_METADATA_ROW_BYTES % 4).should eq(0)
    (GDPPlane::Q6_METADATA_WAVE_BYTES % 4).should eq(0)
    rows.times do |row|
      6.times do |wave|
        32.times do |lane|
          block = wave * 2 + (lane & 1)
          ip = lane // 16
          il = (lane // 2) & 7
          native = row * 2520 + block * 210
          code = row * 2304 + wave * 384
          lo = 64 * ip + 4 * il
          hi = 128 + 32 * ip + 4 * il
          4.times do |byte|
            packed[code + 4 * lane + byte].should eq(original[native + lo + byte])
            packed[code + 128 + 4 * lane + byte].should eq(original[native + lo + 32 + byte])
            packed[code + 256 + 4 * lane + byte].should eq(original[native + hi + byte])
          end
          index = 8 * ip + il // 4
          meta = rows * 2304 + row * 216 + wave * 36
          4.times do |j|
            packed[meta + 4 * ((lane & 1) * 4 + lane // 8) + j].should eq(original[native + 192 + index + 2 * j])
          end
          2.times do |j|
            packed[meta + 32 + 2 * (lane & 1) + j].should eq(original[native + 208 + j])
          end
        end
      end
    end
    restored = Bytes.new(original.size)
    GDPPlane.unpack_q6_k_matrix!(packed, rows, restored)
    restored.should eq(original)
  end

  it "places the last production row at the shader's fixed slab offsets" do
    rows = GDPPlane::Q6_ROWS
    native = Bytes.new(rows * GDPPlane::Q6_ROW_BYTES) { |i| ((i * 29 + i // 257) & 255).to_u8 }
    packed = Bytes.new(native.size)
    GDPPlane.pack_q6_k_matrix!(native, rows, packed)
    (rows * GDPPlane::Q6_CODES_ROW_BYTES).should eq(21_233_664)
    {0, rows // 2, rows - 1}.each do |row|
      6.times do |wave|
        code = row * 2304 + wave * 384
        meta = rows * 2304 + row * 216 + wave * 36
        (code % 128).should eq(0)
        (meta % 4).should eq(0)
        32.times do |lane|
          block = row * 2520 + (wave * 2 + (lane & 1)) * 210
          lo = 64 * (lane // 16) + 4 * ((lane // 2) & 7)
          hi = 128 + 32 * (lane // 16) + 4 * ((lane // 2) & 7)
          4.times do |j|
            packed[code + 4 * lane + j].should eq(native[block + lo + j])
            packed[code + 128 + 4 * lane + j].should eq(native[block + lo + 32 + j])
            packed[code + 256 + 4 * lane + j].should eq(native[block + hi + j])
          end
          scale = 8 * (lane // 16) + (((lane // 2) & 7) // 4)
          4.times do |j|
            packed[meta + 4 * ((lane & 1) * 4 + lane // 8) + j].should eq(native[block + 192 + scale + 2 * j])
          end
          2.times do |j|
            packed[meta + 32 + 2 * (lane & 1) + j].should eq(native[block + 208 + j])
          end
        end
      end
    end
    restored = Bytes.new(native.size)
    GDPPlane.unpack_q6_k_matrix!(packed, rows, restored)
    restored.should eq(native)
  end

  it "rejects invalid and overlapping buffers before modifying the destination" do
    bytes = Bytes.new(5040, 0xa5_u8)
    expect_raises(ArgumentError) { GDPPlane.pack_q6_k_matrix!(bytes[0, 2520], 1, bytes[1, 2520]) }
    expect_raises(ArgumentError) { GDPPlane.unpack_q6_k_matrix!(bytes[0, 2520], 1, bytes[0, 2520]) }
    expect_raises(ArgumentError) { GDPPlane.pack_q6_k_matrix!(bytes[0, 2519], 1, bytes[2520, 2520]) }
    expect_raises(ArgumentError) { GDPPlane.pack_q6_k_matrix!(Bytes.empty, 0, Bytes.empty) }
    readonly = Bytes.new(bytes.to_unsafe, 2520, read_only: true)
    expect_raises(ArgumentError) { GDPPlane.unpack_q6_k_matrix!(bytes[2520, 2520], 1, readonly) }
    bytes.all? { |byte| byte == 0xa5_u8 }.should be_true
  end
end
