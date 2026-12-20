require "spec"
require "../benchmarks/image_studio/scene_click_field"

private def field_weights : Bytes
  count = SceneClickField::SHAPES.sum { |o, i, k| o * i * k * k + o }
  bytes = Bytes.new(4 + count * 4, 0_u8)
  bytes[0, 4].copy_from("QCF1".to_slice)
  bytes
end

private def put_field_weight(bytes : Bytes, layer : Int32, index : Int32, value : Float32)
  offset = 4
  layer.times do |l|
    o, i, k = SceneClickField::SHAPES[l]
    offset += (o * i * k * k + o) * 4
  end
  IO::ByteFormat::LittleEndian.encode(value, bytes[offset + index * 4, 4])
end

describe SceneClickField do
  it "samples token centers, interpolates and clamps coordinates" do
    field = Array(Float32).new(256 * 6, 0_f32)
    field[0] = 1_f32
    field[6] = 3_f32
    SceneClickField.points(field, 11.5, 5.5)[0][0].should be_close(107.5, 1e-8)
    SceneClickField.points(field, 0.0, 0.0)[0][0].should eq(48.0)
    SceneClickField.points(field, 191.0, 191.0)[2].should eq([191.0, 191.0])
    expect_raises(ArgumentError) { SceneClickField.points(field, -1.0, 0.0) }
    expect_raises(ArgumentError) { SceneClickField.points(field, Float64::NAN, 0.0) }
  end

  it "uses raw student scores and dilated cross correlation with zero padding" do
    student_count = SceneSearchStudent::SHAPES.sum { |o, i, k| o * i * k * k + o }
    student = Bytes.new(4 + student_count * 4, 0_u8)
    student[0, 4].copy_from("Q3S1".to_slice)
    # Set the first output bias of the student to 2.
    offset = 4
    3.times do |l|
      o, i, k = SceneSearchStudent::SHAPES[l]
      offset += (o * i * k * k + o) * 4
    end
    IO::ByteFormat::LittleEndian.encode(2_f32, student[offset + 4 * 32 * 4, 4])
    weights = field_weights
    put_field_weight(weights, 0, 64, 1_f32)
    put_field_weight(weights, 0, 68, 1_f32)
    3.times { |b| put_field_weight(weights, b + 1, 3, 1_f32) }
    put_field_weight(weights, 4, 0, 1_f32)
    put_field_weight(weights, 4, 32 + 1, 1_f32)
    File.tempfile("field-student") do |sf|
      sf.write(student)
      sf.flush
      File.tempfile("field-model") do |ff|
        ff.write(weights)
        ff.flush
        model = SceneClickField.new(sf.path, ff.path)
        input = Bytes.new(256 * 64 * 4, 0_u8)
        field = model.predict(input)
        field[0].should eq(2_f32)
        field[1 * 6].should eq(4_f32)
        field[3 * 6].should eq(8_f32)
        field[7 * 6].should eq(16_f32)
        field[7 * 6 + 1].should eq(0_f32)
        model.predict(input)[7 * 6].should eq(16_f32)
        IO::ByteFormat::LittleEndian.encode(3_f32, input[0, 4])
        IO::ByteFormat::LittleEndian.encode(4_f32, input[4, 4])
        model.predict(input)[1].should be_close(4.8_f32, 1e-5_f32)
        expect_raises(ArgumentError) { model.predict(Bytes.empty) }
      end
    end
  end

  it "rejects malformed or nonfinite field weights" do
    student_count = SceneSearchStudent::SHAPES.sum { |o, i, k| o * i * k * k + o }
    student = Bytes.new(4 + student_count * 4, 0_u8)
    student[0, 4].copy_from("Q3S1".to_slice)
    File.tempfile("field-student") do |sf|
      sf.write(student)
      sf.flush
      File.tempfile("field-invalid") do |ff|
        weights = field_weights
        IO::ByteFormat::LittleEndian.encode(Float32::NAN, weights[4, 4])
        ff.write(weights)
        ff.flush
        expect_raises(ArgumentError) { SceneClickField.new(sf.path, ff.path) }
      end
    end
  end
end
