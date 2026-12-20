require "spec"
require "../benchmarks/image_studio/scene_search_student"

private def student_weights : Bytes
  shapes = SceneSearchStudent::SHAPES
  count = shapes.sum { |o, i, k| o * i * k * k + o }
  bytes = Bytes.new(4 + count * 4, 0_u8)
  bytes[0, 4].copy_from("Q3S1".to_slice)
  bytes
end

private def put_student_weight(bytes : Bytes, layer : Int32, index : Int32, value : Float32)
  offset = 4
  layer.times do |l|
    o, i, k = SceneSearchStudent::SHAPES[l]
    offset += (o * i * k * k + o) * 4
  end
  IO::ByteFormat::LittleEndian.encode(value, bytes[offset + index * 4, 4])
end

describe SceneSearchStudent do
  it "extracts standardized local peaks and rejects flat maps" do
    scores = Array(Float32).new(256 * 4, 0_f32)
    expect_raises(ArgumentError) { SceneSearchStudent.points(scores) }
    4.times do |o|
      scores[(5 * 16 + 3) * 4 + o] = 1_f32
      scores[(5 * 16 + 4) * 4 + o] = 1_f32
    end
    SceneSearchStudent.points(scores).each do |point|
      point[0].should be_close(47.5, 1e-6)
      point[1].should be_close(65.5, 1e-6)
    end
    scores[0] = Float32::NAN
    expect_raises(ArgumentError) { SceneSearchStudent.points(scores) }
  end

  it "normalizes tokens and cross correlates with zero padding in OIHW order" do
    weights = student_weights
    put_student_weight(weights, 0, 0, 1_f32)
    # Output channel zero reads input channel zero at the left neighbor.
    put_student_weight(weights, 1, 3, 1_f32)
    put_student_weight(weights, 3, 0, 1_f32)
    File.tempfile("student-weights") do |file|
      file.write(weights)
      file.flush
      input = Bytes.new(256 * 64 * 4, 0_u8)
      IO::ByteFormat::LittleEndian.encode(3_f32, input[15 * 64 * 4, 4])
      IO::ByteFormat::LittleEndian.encode(4_f32, input[(15 * 64 + 1) * 4, 4])
      IO::ByteFormat::LittleEndian.encode(1_f32, input[0, 4])
      model = SceneSearchStudent.new(file.path)
      scores = model.predict(input)
      # A previous image must neither contaminate the next one nor change
      # its already returned scores on reuse of convolution scratch.
      model.predict(Bytes.new(input.size, 0_u8)).all?(&.zero?).should be_true
      model.predict(input).should eq(scores)
      scores.size.should eq(256 * 4)
      scores[15 * 4].should be_close(4.8_f32, 1e-5_f32)
      scores[0].should be_close(8_f32, 1e-5_f32)
      scores[1 * 4].should be_close(8_f32, 1e-5_f32)
      scores[16 * 4].should eq(0_f32)
      scores[14 * 4].should eq(0_f32)
    end
  end

  it "rejects malformed parameters and inputs" do
    File.tempfile("student-invalid") do |file|
      file.write(student_weights)
      file.flush
      model = SceneSearchStudent.new(file.path)
      expect_raises(ArgumentError) { model.predict(Bytes.empty) }
      input = Bytes.new(256 * 64 * 4, 0_u8)
      IO::ByteFormat::LittleEndian.encode(Float32::NAN, input[0, 4])
      expect_raises(ArgumentError) { model.predict(input) }
    end
    File.tempfile("student-invalid") do |file|
      bytes = student_weights
      IO::ByteFormat::LittleEndian.encode(Float32::INFINITY, bytes[4, 4])
      file.write(bytes)
      file.flush
      expect_raises(ArgumentError) { SceneSearchStudent.new(file.path) }
    end
    File.tempfile("student-invalid") do |file|
      bytes = student_weights
      bytes[0] = 0_u8
      file.write(bytes)
      file.flush
      expect_raises(ArgumentError) { SceneSearchStudent.new(file.path) }
    end
  end
end
