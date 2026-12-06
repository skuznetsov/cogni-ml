require "spec"
require "../src/ml/models/qwen4/checkpoint"

private module Qwen4CheckpointFixture
  PLE       = "per_layer_token_embd.weight"
  ROW_BYTES =              72
  ROWS      = 160_003_584_i64
  FORMAT    = IO::ByteFormat::LittleEndian

  def self.string(io, value)
    io.write_bytes(value.bytesize.to_u64, FORMAT)
    io << value
  end

  def self.shard(file, index, name, dims, type, bytes, *, truncate_by = 0)
    file << "GGUF"
    file.write_bytes(3_u32, FORMAT)
    file.write_bytes(1_u64, FORMAT)
    file.write_bytes(index == 0 ? 14_u64 : 3_u64, FORMAT)
    {"split.no" => index.to_u16, "split.count" => 2_u16, "split.tensors.count" => 2_i32}.each do |key, value|
      string(file, key)
      file.write_bytes(value.is_a?(UInt16) ? 2_u32 : 5_u32, FORMAT)
      file.write_bytes(value, FORMAT)
    end
    if index == 0
      string(file, "general.architecture")
      file.write_bytes(8_u32, FORMAT)
      string(file, "qwen4exp")
      {
        "block_count"                      => 40_u32,
        "embedding_length_per_layer_input" => 128_u32,
        "ple.ngram_size"                   => 3_u32,
        "ple.heads_per_ngram"              => 8_u32,
        "ple.eos_token_id"                 => 248_044_u32,
        "ple.conv_kernel"                  => 4_u32,
      }.each do |key, value|
        string(file, "qwen4exp.#{key}")
        file.write_bytes(4_u32, FORMAT)
        file.write_bytes(value, FORMAT)
      end
      {
        "ple.layers"            => [1_u64],
        "ple.layer_multipliers" => [23_703_573_157_769_u64, 20_109_073_645_365_u64, 8_052_911_324_071_u64],
        "ple.head_offsets"      => Array(UInt64).new(16) { |i| i.to_u64 * 10_000_000 },
        "ple.head_vocab_sizes"  => Array(UInt64).new(16, 10_000_000_u64),
      }.each do |key, values|
        string(file, "qwen4exp.#{key}")
        file.write_bytes(9_u32, FORMAT)
        file.write_bytes(10_u32, FORMAT)
        file.write_bytes(values.size.to_u64, FORMAT)
        values.each { |value| file.write_bytes(value, FORMAT) }
      end
    end
    string(file, name)
    file.write_bytes(dims.size.to_u32, FORMAT)
    dims.each { |dim| file.write_bytes(dim.to_u64, FORMAT) }
    file.write_bytes(type, FORMAT)
    file.write_bytes(0_u64, FORMAT)
    file.write(Bytes.new((-file.pos % 32).to_i32))
    data_start = file.pos
    file.truncate(data_start + bytes - truncate_by)
    data_start
  end

  def self.open(*, truncate_by = 0, mislabel = false, &)
    backbone = File.tempfile("qwen4-backbone", ".gguf")
    ple = File.tempfile("qwen4-ple", ".gguf")
    shard(backbone, 0, "model.weight", [256_i64, 1_i64], 23_u32, 136_i64)
    offset = shard(ple, 1, mislabel ? "wrong.weight" : PLE, [128_i64, ROWS], 20_u32,
      ROWS * ROW_BYTES, truncate_by: truncate_by)
    if truncate_by == 0
      {
        0_i64 => 0x31_u8, 2_i64 => 0x7B_u8, ROWS - 1 => 0xDC_u8,
        6_484_239_i64 => 11_u8, 7_087_871_i64 => 12_u8, 4_308_900_i64 => 13_u8,
        3_267_297_i64 => 14_u8, 6_929_490_i64 => 15_u8,
        80_622_331_i64 => 21_u8, 89_662_859_i64 => 22_u8, 80_219_417_i64 => 23_u8,
        81_998_613_i64 => 24_u8, 85_511_334_i64 => 25_u8,
      }.each do |row, marker|
        ple.seek(offset + row * ROW_BYTES)
        ple.write(Bytes.new(ROW_BYTES, marker))
      end
    end
    backbone.flush
    ple.flush
    yield backbone, ple
  ensure
    backbone.try &.delete
    ple.try &.delete
  end
end

describe ML::GGUF::GGUFFile do
  it "reads a bounded tensor range at a physical offset beyond 4 GiB" do
    Qwen4CheckpointFixture.open do |_, ple|
      reader = ML::GGUF::GGUFFile.new(ple.path, mmap_tensors: false)
      reader.get_int("split.no").should eq(1_i64)
      tensor = reader.tensor(Qwen4CheckpointFixture::PLE).not_nil!
      range = Bytes.new(Qwen4CheckpointFixture::ROW_BYTES)
      reader.read_tensor_range(tensor, tensor.data_bytes - range.size, range)
      range.should eq(Bytes.new(range.size, 0xDC_u8))
      expect_raises(ArgumentError, /range/) { reader.read_tensor_range(tensor, tensor.data_bytes - 1, range) }
      expect_raises(ArgumentError, /range/) { reader.read_tensor_range(tensor, -1_i64, range) }
      overflow = ML::GGUF::TensorInfo.new(tensor.name, tensor.dims, tensor.type, UInt64::MAX)
      expect_raises(ArgumentError, /file range/) { reader.read_tensor_range(overflow, 0_i64, range) }
    ensure
      reader.try &.close
    end
  end
end

describe ML::GGUF::Qwen4::Checkpoint do
  it "gathers unordered and duplicate rows from the dedicated PLE shard" do
    Qwen4CheckpointFixture.open do |backbone, ple|
      ML::GGUF::Qwen4::Checkpoint.open(backbone.path, ple.path) do |model|
        stride = Qwen4CheckpointFixture::ROW_BYTES
        model.ple_row_bytes.should eq(stride)
        model.backbone.mmap_region.should be_nil
        model.backbone.tensor("model.weight").not_nil!.type.should eq(ML::GGUF::TensorType::IQ4_XS)
        last = Qwen4CheckpointFixture::ROWS - 1
        rows = [last, 2_i64, 0_i64, last, 1_i64]
        destination = Bytes.new(rows.size * stride)
        model.read_ple_rows(rows, destination)
        [0xDC_u8, 0x7B_u8, 0x31_u8, 0xDC_u8, 0x00_u8].each_with_index do |marker, index|
          destination[index * stride, stride].should eq(Bytes.new(stride, marker))
        end
        expect_raises(ArgumentError, /row/) { model.read_ple_rows([last + 1], Bytes.new(stride)) }
        expect_raises(ArgumentError, /buffer/) { model.read_ple_rows([0_i64], Bytes.new(stride - 1)) }
        expect_raises(ArgumentError, /batch/) do
          model.read_ple_rows(Array(Int64).new(2049, 0_i64), Bytes.new(2049 * stride))
        end
      end
    end
  end

  it "gathers the same compressed rows across chunk and EOS boundaries" do
    Qwen4CheckpointFixture.open do |backbone, ple|
      ML::GGUF::Qwen4::Checkpoint.open(backbone.path, ple.path) do |model|
        stride = 16 * Qwen4CheckpointFixture::ROW_BYTES
        tokens = [123, 456, 248_044, 789, 1011]
        packed = Bytes.new(tokens.size * stride)
        model.gather_ple(tokens, packed).should eq({1011, 789})
        tokens.each_index do |i|
          packed[i * stride].should eq(11 + i)
          packed[i * stride + 8 * Qwen4CheckpointFixture::ROW_BYTES].should eq(21 + i)
        end
        blocks = Bytes.new(packed.size)
        prev, prev_prev = model.gather_ple(tokens[0, 2], blocks[0, 2 * stride])
        prev, prev_prev = model.gather_ple(tokens[2, 1], blocks[2 * stride, stride], prev, prev_prev)
        model.gather_ple(tokens[3, 2], blocks[3 * stride, 2 * stride], prev, prev_prev)
        blocks.should eq(packed)

        mapped = model.mapped_ple.not_nil!
        borrowed = Bytes.new(packed.size)
        offset = 0
        tokens.each_with_index do |token, slot|
          previous = tokens[slot - 1] if slot >= 1
          previous_previous = tokens[slot - 2] if slot >= 2
          mapped.each_row(token, previous, previous_previous) do |row|
            borrowed[offset, row.size].copy_from(row)
            offset += row.size
          end
        end
        offset.should eq(packed.size)
        borrowed.should eq(packed)
      end
    end
  end

  it "rejects reversed, absent, mismarked, and incomplete split files" do
    Qwen4CheckpointFixture.open do |backbone, ple|
      expect_raises(ArgumentError, /split/) { ML::GGUF::Qwen4::Checkpoint.load(ple.path, backbone.path) }
      expect_raises(File::NotFoundError) { ML::GGUF::Qwen4::Checkpoint.load(backbone.path, "#{ple.path}.absent") }
    end
    Qwen4CheckpointFixture.open(mislabel: true) do |backbone, ple|
      expect_raises(ArgumentError, /PLE tensor/) { ML::GGUF::Qwen4::Checkpoint.load(backbone.path, ple.path) }
    end
    Qwen4CheckpointFixture.open(truncate_by: 1) do |backbone, ple|
      expect_raises(IO::EOFError, /Truncated/) { ML::GGUF::Qwen4::Checkpoint.load(backbone.path, ple.path) }
    end
  end
end

describe ML::GGUF::Qwen4::Checkpoint do
  it "gathers wide PLE batches with the same bytes and history as bounded reads" do
    Qwen4CheckpointFixture.open do |backbone, ple|
      {512, 513, 1024, 1536, 2048}.each do |width|
        tokens = Array(Int32).new(width) { |index| [123, 456, 248_044, 789, 1_011][index % 5] }
        ML::GGUF::Qwen4::Checkpoint.open(backbone.path, ple.path, ple_mmap: false) do |model|
          model.mapped_ple.should be_nil
          row_bytes = model.ple_row_bytes * model.ple_index.heads
          expected = Bytes.new(tokens.size * row_bytes)
          previous = nil
          previous_previous = nil
          offset = 0
          while offset < tokens.size
            count = Math.min(128, tokens.size - offset)
            destination = expected[offset * row_bytes, count * row_bytes]
            previous, previous_previous = model.gather_ple(tokens[offset, count], destination,
              previous, previous_previous)
            offset += count
          end

          actual = Bytes.new(tokens.size * row_bytes)
          too_short = Bytes.new(actual.size - row_bytes)
          expect_raises(ArgumentError, /wrong size/) { model.gather_ple(tokens, too_short) }
          model.gather_ple(tokens, actual).should eq({previous, previous_previous})
          actual.should eq(expected)

          ML::GGUF::Qwen4::Checkpoint.open(backbone.path, ple.path) do |mapped|
            mapped_output = Bytes.new(actual.size, 0xAB_u8)
            mapped.gather_ple(tokens, mapped_output).should eq({previous, previous_previous})
            mapped_output.should eq(expected)
          end
        end
      end
    end
  end
end
