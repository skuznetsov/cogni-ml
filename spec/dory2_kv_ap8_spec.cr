require "spec"
require "../scripts/dory2_reference/kv_ap8_attention"

private alias AP8 = Dory2Reference::KVAP8Attention

private def ap8_put_u16(data : Bytes, offset : Int32, value : UInt16) : Nil
  data[offset] = (value & 0xff_u16).to_u8
  data[offset + 1] = ((value >> 8) & 0xff_u16).to_u8
end

private def ap8_put_u32(data : Bytes, offset : Int32, value : UInt32) : Nil
  4.times { |index| data[offset + index] = ((value >> (index * 8)) & 0xff_u32).to_u8 }
end

private def ap8_fixture(rows : Int32 = 64) : String
  blocks = rows // AP8::BLOCK_ROWS
  flags = [] of Bool
  AP8::HEADS.times do |head|
    blocks.times do |block|
      AP8::SIDES.times do |side|
        flags << (head + block + side).even?
      end
    end
  end

  code_bytes = rows * AP8::HEADS * AP8::SIDES * AP8::CHANNELS
  directory_bytes = flags.size * 4
  cursor = code_bytes + directory_bytes
  offsets = flags.map do |four|
    offset = cursor
    cursor += AP8::BLOCK_ROWS * (four ? 12 : 8)
    offset
  end
  data = Bytes.new(cursor, 0_u8)

  entry = 0
  AP8::HEADS.times do |head|
    blocks.times do |block|
      AP8::SIDES.times do |side|
        four = flags[entry]
        ap8_put_u32(data, code_bytes + entry * 4, offsets[entry].to_u32 | (four ? 1_u32 : 0_u32))
        exception_channels = four ? [3, 7, 63, 127] : [1, 127]
        rows_in_block = block * AP8::BLOCK_ROWS
        AP8::BLOCK_ROWS.times do |position|
          row = rows_in_block + position
          vector = ((head * rows + row) * AP8::SIDES + side) * AP8::CHANNELS
          exception_channels.each_with_index do |channel, exception|
            data[vector + channel] = (0x20 + exception).to_u8
          end

          record = offsets[entry] + position * (four ? 12 : 8)
          ap8_put_u16(data, record, 0x3c00_u16)
          ap8_put_u16(data, record + 2, 0x3c00_u16)
          first_word = exception_channels[0].to_u32 |
                       (exception_channels[1].to_u32 << 8) |
                       (0x3c_u32 << 16) | (0xbc_u32 << 24)
          ap8_put_u32(data, record + 4, first_word)
          if four
            second_word = exception_channels[2].to_u32 |
                          (exception_channels[3].to_u32 << 8) |
                          (0x38_u32 << 16) | (0xb8_u32 << 24)
            ap8_put_u32(data, record + 8, second_word)
          end
        end
        entry += 1
      end
    end
  end

  String.new(data)
end

private def ap8_corrupt(fixture : String, offset : Int32, value : UInt16) : String
  data = fixture.to_slice.dup
  ap8_put_u16(data, offset, value)
  String.new(data)
end

describe AP8::Payload do
  it "validates canonical multi-block directory offsets and 2/4-exception records" do
    payload = AP8::Payload.new(ap8_fixture(128), 128, "slot2.ap8")

    payload.rows.should eq(128)
    payload.directory.size.should eq(32)
    payload.directory.map(&.exact_exceptions).count(4).should eq(16)
    payload.directory.each_cons_pair do |previous, current|
      (previous.offset + AP8::BLOCK_ROWS * (previous.exact_exceptions == 4 ? 12 : 8)).should eq(current.offset)
    end
    payload.directory.each do |entry|
      (entry.offset % 16).should eq(0)
      entry.side.in?(0..1).should be_true
      entry.head.in?(0..7).should be_true
      entry.block.in?(0..1).should be_true
    end
  end

  it "rejects unsupported row counts and truncated directory data" do
    expect_raises(ArgumentError, /positive multiple/) { AP8::Payload.new(ap8_fixture(64), 0) }
    expect_raises(ArgumentError, /positive multiple/) { AP8::Payload.new(ap8_fixture(64), 63) }

    fixture = ap8_fixture
    expect_raises(ArgumentError, /truncated before/) { AP8::Payload.new(fixture[0, 131_072], 64) }
  end

  it "rejects misaligned, reordered, and gapped directory offsets" do
    fixture = ap8_fixture
    code_bytes = 64 * AP8::HEADS * AP8::SIDES * AP8::CHANNELS
    directory_offset = code_bytes
    first = fixture.to_slice[directory_offset].to_u32 |
            (fixture.to_slice[directory_offset + 1].to_u32 << 8) |
            (fixture.to_slice[directory_offset + 2].to_u32 << 16) |
            (fixture.to_slice[directory_offset + 3].to_u32 << 24)
    data = fixture.to_slice.dup

    ap8_put_u32(data, directory_offset, (first & 1_u32) | (((first & 0xffff_fffe_u32) + 2_u32)))
    expect_raises(ArgumentError, /aligned/) { AP8::Payload.new(String.new(data), 64) }

    data = fixture.to_slice.dup
    ap8_put_u32(data, directory_offset + 4, first)
    expect_raises(ArgumentError, /out of order|gap/) { AP8::Payload.new(String.new(data), 64) }

    data = fixture.to_slice.dup
    ap8_put_u32(data, directory_offset, first + 16_u32)
    expect_raises(ArgumentError, /out of order|gap/) { AP8::Payload.new(String.new(data), 64) }
  end

  it "rejects invalid half moments and exception channel lists" do
    fixture = ap8_fixture
    code_bytes = 64 * AP8::HEADS * AP8::SIDES * AP8::CHANNELS
    metadata_start = code_bytes + AP8::HEADS * AP8::SIDES * 4

    expect_raises(ArgumentError, /invalid half moments/) do
      AP8::Payload.new(ap8_corrupt(fixture, metadata_start, 0x7c00_u16), 64)
    end
    expect_raises(ArgumentError, /invalid half moments/) do
      AP8::Payload.new(ap8_corrupt(fixture, metadata_start + 2, 0xbc00_u16), 64)
    end

    expect_raises(ArgumentError, /nonfinite exact value/) do
      AP8::Payload.new(ap8_corrupt(fixture, metadata_start + 6, 0xfc3c_u16), 64)
    end
    AP8::Payload.new(ap8_corrupt(fixture, metadata_start + 2, 0x8000_u16), 64)

    data = fixture.to_slice.dup
    ap8_put_u32(data, metadata_start + 4, 1_u32 | (1_u32 << 8) | (0x3c_u32 << 16) | (0xbc_u32 << 24))
    expect_raises(ArgumentError, /exception channels/) { AP8::Payload.new(String.new(data), 64) }

    data = fixture.to_slice.dup
    first = fixture.to_slice[code_bytes].to_u32 |
            (fixture.to_slice[code_bytes + 1].to_u32 << 8) |
            (fixture.to_slice[code_bytes + 2].to_u32 << 16) |
            (fixture.to_slice[code_bytes + 3].to_u32 << 24)
    metadata_start = (first & 0xffff_fffe_u32).to_i
    ap8_put_u32(data, metadata_start + 8, 7_u32 | (63_u32 << 8) | (0x38_u32 << 16) | (0xb8_u32 << 24))
    expect_raises(ArgumentError, /exception channels/) { AP8::Payload.new(String.new(data), 64) }
  end

  it "rejects trailing bytes after the final canonical record" do
    expect_raises(ArgumentError, /trailing bytes/) { AP8::Payload.new(ap8_fixture + "x", 64) }
  end
end
