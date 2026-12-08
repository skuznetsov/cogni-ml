require "spec"
require "../src/ml/formats/gguf/reader"
require "../src/ml/models/qwen4/ple_index"

private module Qwen4PleIndexFixture
  FORMAT = IO::ByteFormat::LittleEndian

  alias EncodedValue = Tuple(UInt32, Bytes)

  def self.u8(value : UInt8) : EncodedValue
    encode(0_u32) { |io| io.write_bytes(value, FORMAT) }
  end

  def self.u16(value : UInt16) : EncodedValue
    encode(2_u32) { |io| io.write_bytes(value, FORMAT) }
  end

  def self.u32(value : UInt32) : EncodedValue
    encode(4_u32) { |io| io.write_bytes(value, FORMAT) }
  end

  def self.string(value : String) : EncodedValue
    encode(8_u32) { |io| write_string(io, value) }
  end

  def self.u32_array(values : Array(UInt32)) : EncodedValue
    encode(9_u32) do |io|
      io.write_bytes(4_u32, FORMAT)
      io.write_bytes(values.size.to_u64, FORMAT)
      values.each { |value| io.write_bytes(value, FORMAT) }
    end
  end

  def self.u64_array(values : Array(UInt64)) : EncodedValue
    encode(9_u32) do |io|
      io.write_bytes(10_u32, FORMAT)
      io.write_bytes(values.size.to_u64, FORMAT)
      values.each { |value| io.write_bytes(value, FORMAT) }
    end
  end

  def self.default_values : Hash(String, EncodedValue)
    {
      "general.architecture"                      => string("qwen4exp"),
      "qwen4exp.block_count"                      => u32(40_u32),
      "qwen4exp.embedding_length_per_layer_input" => u16(128_u16),
      "qwen4exp.ple.layers"                       => u32_array([1_u32]),
      "qwen4exp.ple.ngram_size"                   => u32(3_u32),
      "qwen4exp.ple.heads_per_ngram"              => u32(8_u32),
      "qwen4exp.ple.conv_kernel"                  => u8(4_u8),
      "qwen4exp.ple.eos_token_id"                 => u32(248_044_u32),
      "qwen4exp.ple.layer_multipliers"            => u64_array([
        23_703_573_157_769_u64,
        20_109_073_645_365_u64,
        8_052_911_324_071_u64,
      ] of UInt64),
      "qwen4exp.ple.head_offsets" => u64_array([
        0_u64, 10000019_u64, 20000098_u64, 30000201_u64,
        40000322_u64, 50000461_u64, 60000602_u64, 70000771_u64,
        80000960_u64, 90001183_u64, 100001412_u64, 110001659_u64,
        120001912_u64, 130002173_u64, 140002444_u64, 150002747_u64,
      ] of UInt64),
      "qwen4exp.ple.head_vocab_sizes" => u64_array([
        10000019_u64, 10000079_u64, 10000103_u64, 10000121_u64,
        10000139_u64, 10000141_u64, 10000169_u64, 10000189_u64,
        10000223_u64, 10000229_u64, 10000247_u64, 10000253_u64,
        10000261_u64, 10000271_u64, 10000303_u64, 10000339_u64,
      ] of UInt64),
    }
  end

  def self.with_gguf(
    overrides : Hash(String, EncodedValue) = {} of String => EncodedValue,
    omit : Array(String) = [] of String,
    &block : ML::GGUF::GGUFFile -> T
  ) : T forall T
    values = default_values.merge(overrides)
    omit.each { |key| values.delete(key) }

    file = File.tempfile("qwen4-ple-index", ".gguf")
    write_gguf(file, values)
    file.flush
    gguf = ML::GGUF::GGUFFile.new(file.path, mmap_tensors: false)
    yield gguf
  ensure
    gguf.try &.close
    file.try &.delete
  end

  private def self.encode(type : UInt32, &block : IO::Memory ->) : EncodedValue
    io = IO::Memory.new
    yield io
    {type, io.to_slice.dup}
  end

  private def self.write_gguf(file : File, values : Hash(String, EncodedValue)) : Nil
    file << "GGUF"
    file.write_bytes(3_u32, FORMAT)
    file.write_bytes(0_u64, FORMAT)
    file.write_bytes(values.size.to_u64, FORMAT)
    values.each do |key, (type, payload)|
      write_string(file, key)
      file.write_bytes(type, FORMAT)
      file.write(payload)
    end
  end

  private def self.write_string(io : IO, value : String) : Nil
    io.write_bytes(value.bytesize.to_u64, FORMAT)
    io << value
  end
end

describe ML::GGUF::Qwen4::PleIndex do
  it "parses the qwen4exp PLE metadata and computes required table rows" do
    Qwen4PleIndexFixture.with_gguf do |gguf|
      index = ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)

      index.head_dim.should eq(128)
      index.heads.should eq(16)
      index.minimum_rows.should eq(160_003_086_i64)
      index.eos_token_id.should eq(248_044)
    end
  end

  it "matches the pinned upstream hash vector for both ngram groups" do
    Qwen4PleIndexFixture.with_gguf do |gguf|
      index = ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)

      index.row_ids(12_345, 678, 901).should eq([
        6_588_783_i64, 18_379_312_i64, 25_268_820_i64, 32_750_931_i64,
        42_217_308_i64, 50_058_373_i64, 62_404_065_i64, 75_590_652_i64,
        82_261_215_i64, 94_096_006_i64, 100_891_228_i64, 113_587_061_i64,
        124_182_851_i64, 132_965_598_i64, 141_087_786_i64, 152_543_644_i64,
      ])

      # The current EOS token is hashed with its supplied context; only an EOS
      # in a predecessor position cuts older context.
      index.row_ids(index.eos_token_id, 678, 901).should eq([
        7_337_756_i64, 12_660_561_i64, 23_409_126_i64, 33_452_396_i64,
        41_622_692_i64, 51_550_808_i64, 69_966_291_i64, 71_032_320_i64,
        81_220_283_i64, 91_302_172_i64, 106_976_585_i64, 114_011_100_i64,
        123_316_466_i64, 130_543_412_i64, 140_780_842_i64, 153_892_921_i64,
      ])
      index.row_ids(index.eos_token_id, 678, 901).should_not eq(index.row_ids(index.eos_token_id))
    end
  end

  it "resets context at a missing, negative, or EOS predecessor" do
    Qwen4PleIndexFixture.with_gguf do |gguf|
      index = ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)
      expected = [
        5_998_820_i64, 14_601_799_i64, 24_612_208_i64, 37_333_136_i64,
        42_379_258_i64, 50_490_979_i64, 65_956_499_i64, 74_891_934_i64,
        89_619_142_i64, 92_046_996_i64, 108_749_534_i64, 110_789_850_i64,
        124_470_921_i64, 136_329_843_i64, 141_801_273_i64, 152_159_428_i64,
      ]

      index.row_ids(42, index.eos_token_id, 123).should eq(expected)
      index.row_ids(42).should eq(expected)
      index.row_ids(42, -1, 123).should eq(expected)
    end
  end

  it "uses wrapping UInt64 multiplication and XOR before per-head modulus" do
    overrides = {
      "qwen4exp.ple.layer_multipliers" => Qwen4PleIndexFixture.u64_array([
        UInt64::MAX, UInt64::MAX - 1_u64, (1_u64 << 63) + 5_u64,
      ]),
    }
    Qwen4PleIndexFixture.with_gguf(overrides) do |gguf|
      index = ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)

      index.row_ids(17, 29, 31).should eq([
        41_i64, 10_000_060_i64, 20_000_139_i64, 30_000_242_i64,
        40_000_363_i64, 50_000_502_i64, 60_000_643_i64, 70_000_812_i64,
        84_943_594_i64, 91_851_006_i64, 102_415_205_i64, 115_884_213_i64,
        127_505_466_i64, 136_132_655_i64, 149_691_088_i64, 151_961_487_i64,
      ])
    end
  end

  it "rejects another architecture, absent PLE arrays, and unsupported contexts" do
    expect_raises(ArgumentError, /qwen4exp/) do
      Qwen4PleIndexFixture.with_gguf({"general.architecture" => Qwen4PleIndexFixture.string("qwen35")}) do |gguf|
        ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)
      end
    end

    expect_raises(ArgumentError, /layer_multipliers/) do
      Qwen4PleIndexFixture.with_gguf(omit: ["qwen4exp.ple.layer_multipliers"]) do |gguf|
        ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)
      end
    end

    expect_raises(ArgumentError, /ngram_size/) do
      Qwen4PleIndexFixture.with_gguf({"qwen4exp.ple.ngram_size" => Qwen4PleIndexFixture.u32(4_u32)}) do |gguf|
        ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)
      end
    end
  end

  it "rejects malformed layer, dimension, convolution, and head-range metadata" do
    bad_values = [
      {"qwen4exp.ple.layers" => Qwen4PleIndexFixture.u32_array([1_u32, 2_u32])},
      {"qwen4exp.ple.layers" => Qwen4PleIndexFixture.u32_array([40_u32])},
      {"qwen4exp.embedding_length_per_layer_input" => Qwen4PleIndexFixture.u16(0_u16)},
      {"qwen4exp.ple.conv_kernel" => Qwen4PleIndexFixture.u8(0_u8)},
      {"qwen4exp.ple.head_offsets" => Qwen4PleIndexFixture.u64_array([0_u64])},
      {"qwen4exp.ple.head_vocab_sizes" => Qwen4PleIndexFixture.u64_array([0_u64])},
    ] of Hash(String, Qwen4PleIndexFixture::EncodedValue)

    bad_values.each do |overrides|
      expect_raises(ArgumentError) do
        Qwen4PleIndexFixture.with_gguf(overrides) do |gguf|
          ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)
        end
      end
    end
  end

  it "rejects a head row range that cannot fit the upstream Int32 gather index" do
    overrides = {
      "qwen4exp.ple.head_offsets" => Qwen4PleIndexFixture.u64_array(
        Array(UInt64).new(16, Int32::MAX.to_u64)),
    }
    expect_raises(ArgumentError, /gather index/) do
      Qwen4PleIndexFixture.with_gguf(overrides) do |gguf|
        ML::GGUF::Qwen4::PleIndex.from_gguf(gguf)
      end
    end
  end
end
