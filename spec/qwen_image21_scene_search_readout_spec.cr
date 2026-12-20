require "spec"
require "file/tempfile"
require "../benchmarks/image_studio/scene_search_readout"

private def scene_search_weights
  bytes = Bytes.new(4096 * 4 * 4, 0_u8)
  4.times do |o|
    IO::ByteFormat::LittleEndian.encode(1_f32, bytes[(o * 128 * 4 + o) * 4, 4])
  end
  bytes
end

private def scene_search_query
  bytes = Bytes.new(256 * 4096 * 4, 0_u8)
  256.times do |t|
    4.times do |o|
      offset = (t * 4096 + o * 128 + 1) * 4
      IO::ByteFormat::LittleEndian.encode(1_f32, bytes[offset, 4])
    end
  end
  # Each output has a different isolated maximum.
  [0, 8 * 16 + 8, 15 * 16 + 15, 3 * 16 + 12].each_with_index do |t, o|
    offset = (t * 4096 + o * 128) * 4
    IO::ByteFormat::LittleEndian.encode(1_f32, bytes[offset, 4])
  end
  bytes
end

describe SceneSearchReadout do
  it "locates named peaks in row-major order with clipped neighborhoods" do
    File.tempfile("scene-search-weights") do |file|
      file.write(scene_search_weights)
      file.flush
      model = SceneSearchReadout.new(file.path)
      xy = model.predict(scene_search_query)
      [[5.5, 5.5], [101.5, 101.5], [185.5, 185.5], [149.5, 41.5]].each_with_index do |expected, o|
        2.times { |axis| (xy[o][axis] - expected[axis]).abs.should be < 1e-8 }
      end
    end
  end

  it "softmaxes neighboring tokens after per-head normalization" do
    File.tempfile("scene-search-weights") do |file|
      file.write(scene_search_weights)
      file.flush
      query = scene_search_query
      # Add an equally strong neighbor at (1, 0), then scale its head.
      IO::ByteFormat::LittleEndian.encode(7_f32, query[(4096 * 4), 4])
      IO::ByteFormat::LittleEndian.encode(7_f32, query[(4096 * 4 + 4), 4])
      xy = SceneSearchReadout.new(file.path).predict(query)[0]
      (xy[0] - 11.5).abs.should be < 1e-7
      (xy[1] - 5.5).abs.should be < 1e-7
    end
  end

  it "rejects invalid sizes, non-finite values and flat maps" do
    File.tempfile("scene-search-weights") do |file|
      file.write(scene_search_weights)
      file.flush
      model = SceneSearchReadout.new(file.path)
      expect_raises(ArgumentError) { model.predict(Bytes.empty) }
      query = Bytes.new(256 * 4096 * 4, 0_u8)
      expect_raises(ArgumentError) { model.predict(query) }
      IO::ByteFormat::LittleEndian.encode(Float32::NAN, query[0, 4])
      expect_raises(ArgumentError) { model.predict(query) }
    end
    File.tempfile("scene-search-invalid") do |file|
      expect_raises(ArgumentError) { SceneSearchReadout.new(file.path) }
      bytes = scene_search_weights
      IO::ByteFormat::LittleEndian.encode(Float32::INFINITY, bytes[0, 4])
      file.write(bytes)
      file.flush
      expect_raises(ArgumentError) { SceneSearchReadout.new(file.path) }
    end
  end
end
