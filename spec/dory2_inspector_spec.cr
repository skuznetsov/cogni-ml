require "spec"
require "../src/ml/models/dory2/inspector"

private def dory_metadata : Hash(String, ML::GGUF::Value)
  {
    "general.architecture"                   => "dory2",
    "dory2.block_count"                      => 6_u32,
    "dory2.input_layer_count"                => 1_u32,
    "dory2.recurrent_layer_count"            => 3_u32,
    "dory2.output_layer_count"               => 2_u32,
    "dory2.num_loops"                        => 4_u32,
    "dory2.layer_pattern"                    => "M*-M*-",
    "dory2.recurrent_kv_cache_mode"          => "per_loop",
    "dory2.loop_conditioning.hidden_size"    => 4_u32,
    "dory2.loop_conditioning.max_loops"      => 4_u32,
    "dory2.loop_adapter_rank"                => 2_u32,
    "dory2.loop_input_mixing"                => true,
    "dory2.embedding_length"                 => 8_u32,
    "tokenizer.ggml.tokens"                  => Array(ML::GGUF::Value).new(16) { |i| "token#{i}".as(ML::GGUF::Value) },
    "dory2.context_length"                   => 4096_u32,
    "dory2.feed_forward_length"              => 12_u32,
    "dory2.attention.head_count"             => 2_u32,
    "dory2.attention.head_count_kv"          => 1_u32,
    "dory2.attention.key_length"             => 4_u32,
    "dory2.attention.value_length"           => 4_u32,
    "dory2.attention.layer_norm_rms_epsilon" => 1e-5_f32,
    "dory2.ssm.conv_kernel"                  => 4_u32,
    "dory2.ssm.inner_size"                   => 8_u32,
    "dory2.ssm.state_size"                   => 3_u32,
    "dory2.ssm.time_step_rank"               => 4_u32,
    "dory2.ssm.group_count"                  => 2_u32,
    "dory2.ssm.householder_count"            => 3_u32,
  } of String => ML::GGUF::Value
end

describe ML::Dory2 do
  it "maps physical weights to independent logical states for all loop budgets" do
    config = ML::Dory2::Config.new(dory_metadata)
    (1..4).each do |loops|
      layout = config.layout(loops)
      layout.layers.size.should eq(3 + 3 * loops)
      layout.layers.map(&.logical).should eq((0...layout.layers.size).to_a)
      layout.layers.map(&.physical).should eq([0] + Array.new(loops) { [1, 2, 3] }.flatten + [4, 5])
      layout.layers.compact_map(&.kv_slot).should eq((0...loops + 1).to_a)
      layout.layers.compact_map(&.state_slot).should eq((0...loops + 1).to_a)
      layout.kv_slots.should eq(loops + 1)
      layout.state_slots.should eq(loops + 1)
    end
    expect_raises(ArgumentError) { config.layout(0) }
    expect_raises(ArgumentError) { config.layout(5) }
  end

  it "shares only recurrent attention slots in last-loop mode" do
    config = ML::Dory2::Config.new(dory_metadata)
    layout = config.layout(3, ML::Dory2::CacheMode::LastLoop)
    layout.layers.compact_map(&.kv_slot).should eq([0, 0, 0, 1])
    layout.layers.compact_map(&.state_slot).should eq([0, 1, 2, 3])
    layout.kv_slots.should eq(2)
    layout.state_slots.should eq(4)
    layout.layers.select { |l| l.physical == 3 }.map(&.loop_index).should eq([0, 1, 2])
    layout.layers.last.condition_index.should eq(2)
  end

  it "rejects malformed or inconsistent architecture metadata" do
    [
      {"general.architecture", "qwen4"},
      {"dory2.block_count", 7_u32},
      {"dory2.layer_pattern", "M?--M*"},
      {"dory2.num_loops", 0_u32},
      {"dory2.loop_conditioning.max_loops", 2_u32},
      {"dory2.loop_conditioning.hidden_size", 3_u32},
      {"dory2.ssm.group_count", 3_u32},
      {"dory2.ssm.conv_kernel", 1_u32},
      {"dory2.attention.head_count_kv", 0_u32},
      {"dory2.attention.layer_norm_rms_epsilon", Float32::NAN},
      {"dory2.recurrent_kv_cache_mode", "unknown"},
    ].each do |key, value|
      metadata = dory_metadata
      metadata[key] = value
      expect_raises(ArgumentError) { ML::Dory2::Config.new(metadata) }
    end
    metadata = dory_metadata
    metadata.delete("dory2.ssm.state_size")
    expect_raises(ArgumentError) { ML::Dory2::Config.new(metadata) }
  end
end

private def write_dory_string(io : IO, value : String) : Nil
  io.write_bytes(value.bytesize.to_u64, IO::ByteFormat::LittleEndian)
  io.write(value.to_slice)
end

private def write_dory_value(io : IO, value : ML::GGUF::Value) : Nil
  case value
  when String
    io.write_bytes(8_u32, IO::ByteFormat::LittleEndian)
    write_dory_string(io, value)
  when UInt32
    io.write_bytes(4_u32, IO::ByteFormat::LittleEndian)
    io.write_bytes(value, IO::ByteFormat::LittleEndian)
  when Float32
    io.write_bytes(6_u32, IO::ByteFormat::LittleEndian)
    io.write_bytes(value, IO::ByteFormat::LittleEndian)
  when Bool
    io.write_bytes(7_u32, IO::ByteFormat::LittleEndian)
    io.write_byte(value ? 1_u8 : 0_u8)
  when Array(ML::GGUF::Value)
    io.write_bytes(9_u32, IO::ByteFormat::LittleEndian)
    io.write_bytes(8_u32, IO::ByteFormat::LittleEndian)
    io.write_bytes(value.size.to_u64, IO::ByteFormat::LittleEndian)
    value.each { |v| write_dory_string(io, v.as(String)) }
  else
    raise "Unsupported test metadata #{value.class}"
  end
end

private def write_dory_fixture(path : String, fault : Symbol = :none) : Nil
  metadata = dory_metadata
  config = ML::Dory2::Config.new(metadata)
  specs = ML::Dory2::Inspector.expected_tensors(config).to_a.sort_by(&.[0])
  metadata["general.alignment"] = 3_u32 if fault == :alignment
  metadata["dory2.num_loops"] = 0_u32 if fault == :metadata
  metadata["general.description"] = "" if fault == :window_boundary
  specs.pop if fault == :missing
  if fault == :extra
    specs << {"extra.weight", ML::Dory2::TensorSpec.new([1_i64], ML::GGUF::TensorType::F32)}
  end

  io = IO::Memory.new
  io.write("GGUF".to_slice)
  io.write_bytes(3_u32, IO::ByteFormat::LittleEndian)
  io.write_bytes(fault == :huge_count ? UInt64::MAX : specs.size.to_u64, IO::ByteFormat::LittleEndian)
  io.write_bytes((metadata.size + (fault == :duplicate_key ? 1 : 0)).to_u64, IO::ByteFormat::LittleEndian)
  metadata.each do |key, value|
    write_dory_string(io, key)
    if fault == :window_boundary && key == "general.description"
      # Put the first tensor's eight-byte name length across the read window.
      padding = 64 * 1024 - 3 - io.size - 4 - 8
      write_dory_value(io, ("x" * padding).as(ML::GGUF::Value))
    elsif fault == :bad_value_type && key == "general.architecture"
      io.write_bytes(99_u32, IO::ByteFormat::LittleEndian)
    elsif fault == :huge_array && key == "tokenizer.ggml.tokens"
      io.write_bytes(9_u32, IO::ByteFormat::LittleEndian)
      io.write_bytes(8_u32, IO::ByteFormat::LittleEndian)
      io.write_bytes(UInt64::MAX, IO::ByteFormat::LittleEndian)
    elsif fault == :nested_array && key == "tokenizer.ggml.tokens"
      io.write_bytes(9_u32, IO::ByteFormat::LittleEndian)
      io.write_bytes(9_u32, IO::ByteFormat::LittleEndian)
      io.write_bytes(1_u64, IO::ByteFormat::LittleEndian)
    else
      write_dory_value(io, value)
    end
  end
  if fault == :duplicate_key
    write_dory_string(io, "general.architecture")
    write_dory_value(io, "dory2")
  end

  offset = 0_u64
  specs.each_with_index do |entry, i|
    name, spec = entry
    name = specs[1][0] if fault == :duplicate_name && i == 0
    dims = fault == :shape && i == 0 ? [7_i64] : spec.dims
    type = fault == :dtype && i == 0 ? ML::GGUF::TensorType::F16 : spec.type
    dims = [] of Int64 if fault == :rank && i == 0
    write_dory_string(io, name)
    io.write_bytes(dims.size.to_u32, IO::ByteFormat::LittleEndian)
    dims.each do |d|
      io.write_bytes(fault == :huge_dim && i == 0 ? Int64::MAX : d, IO::ByteFormat::LittleEndian)
    end
    io.write_bytes(type.value, IO::ByteFormat::LittleEndian)
    tensor_offset = if i == 0 && fault == :outside_file
                      1_u64 << 40
                    elsif i == 1 && fault == :overlap
                      0_u64
                    elsif i == 1 && fault == :unaligned
                      offset + 1
                    else
                      offset
                    end
    io.write_bytes(tensor_offset, IO::ByteFormat::LittleEndian)
    size = spec.dims.reduce(1_i64) { |a, b| a * b } * spec.type.block_bytes
    offset = ((offset + size.to_u64 + 31) // 32) * 32
  end
  while io.size % 32 != 0
    io.write_byte(0_u8)
  end
  # Trim the last tensor, not just alignment padding.
  payload = offset.to_i32
  if fault == :truncated
    _, last = specs.last
    last_size = last.dims.reduce(1_i64) { |a, b| a * b } * last.type.block_bytes
    payload -= ((32 - last_size % 32) % 32).to_i32 + 1
  end
  io.write(Bytes.new(payload))
  File.write(path, io.to_slice)
end

describe ML::Dory2::Inspector do
  it "reads descriptor fields across the bounded header window" do
    File.tempfile("dory2-window", ".gguf") do |file|
      write_dory_fixture(file.path, :window_boundary)
      inspector = ML::Dory2::Inspector.new(file.path)
      begin
        inspector.tensors.size.should eq(ML::Dory2::Inspector.expected_tensors(inspector.config).size)
      ensure
        inspector.close
      end
    end
  end

  it "validates a complete synthetic inventory without materializing weights" do
    File.tempfile("dory2-inspector", ".gguf") do |file|
      write_dory_fixture(file.path)
      inspector = ML::Dory2::Inspector.new(file.path)
      begin
        inspector.gguf.mmap_region.should be_nil
        inspector.tensor("blk.0.attn_q.weight").dims.should eq([8_i64, 6_i64])
        inspector.tensor("blk.0.ssm_conv1d.weight").dims.should eq([4_i64, 48_i64])
        inspector.tensor("blk.0.ssm_conv1d.weight").type.should eq(ML::GGUF::TensorType::F32)
        inspector.tensor("blk.1.attn_k.weight").dims.should eq([8_i64, 4_i64])
        inspector.tensor("blk.2.ffn_down.weight").dims.should eq([12_i64, 8_i64])
      ensure
        inspector.close
      end
    end
  end

  it "rejects corrupt metadata, tensor descriptors, ranges and inventories" do
    {
      :huge_count     => "Invalid GGUF header counts",
      :duplicate_key  => "Duplicate GGUF metadata",
      :bad_value_type => "Invalid GGUF value type",
      :huge_array     => "Oversized GGUF array",
      :nested_array   => "Invalid GGUF array element type",
      :alignment      => "Invalid GGUF alignment",
      :metadata       => "Out-of-range dory2.num_loops",
      :duplicate_name => "Duplicate GGUF tensor",
      :rank           => "Invalid tensor rank",
      :huge_dim       => "Invalid tensor dimensions",
      :shape          => "Wrong shape",
      :dtype          => "Unsupported Dory tensor type",
      :missing        => "Missing Dory tensor",
      :extra          => "Unexpected Dory tensor",
      :unaligned      => "Unaligned tensor",
      :overlap        => "Overlapping tensors",
      :outside_file   => "Truncated GGUF tensor",
      :truncated      => "Truncated GGUF tensor",
    }.each do |fault, message|
      File.tempfile("dory2-invalid", ".gguf") do |file|
        write_dory_fixture(file.path, fault)
        expect_raises(Exception, message) { ML::Dory2::Inspector.new(file.path) }
      end
    end
  end
end

if path = ENV["DORY2_GGUF"]?
  describe "Published Dory 2.0 4B GGUF" do
    it "validates all tensors and physical and logical layouts" do
      inspector = ML::Dory2::Inspector.new(path)
      begin
        inspector.config.validate_4b!
        inspector.tensors.size.should eq(774)
        inspector.tensors.values.count { |t| t.type.bf16? }.should eq(468)
        inspector.tensors.values.count { |t| t.type.f32? }.should eq(306)
        [52, 76, 100, 124].each_with_index do |count, i|
          layout = inspector.config.layout(i + 1, ML::Dory2::CacheMode::PerLoop)
          layout.layers.size.should eq(count)
          layout.kv_slots.should eq(3 + 3 * (i + 1))
          input_gdp = inspector.config.pattern[0, 14].count('M')
          recurrent_gdp = inspector.config.pattern[14, 24].count('M')
          output_gdp = inspector.config.pattern[38, 14].count('M')
          layout.state_slots.should eq(input_gdp + recurrent_gdp * (i + 1) + output_gdp)
          shared = inspector.config.layout(i + 1, ML::Dory2::CacheMode::LastLoop)
          shared.kv_slots.should eq(6)
          shared.state_slots.should eq(layout.state_slots)
        end
      ensure
        inspector.close
      end
    end
  end
end
