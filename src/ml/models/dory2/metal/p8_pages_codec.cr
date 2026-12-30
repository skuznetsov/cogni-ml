require "./p8_codec"

module ML::Dory2::Metal::PagedP8Codec
  extend self

  ROWS_PER_PAGE      = 32
  HEADS_PER_ROW      = 16
  VALUES_PER_HEAD    = P8Codec::VALUES
  VALUES_PER_ROW     = HEADS_PER_ROW * VALUES_PER_HEAD
  PAGE_VALUES        = ROWS_PER_PAGE * VALUES_PER_ROW
  HEADER_BYTES       = VALUES_PER_ROW * sizeof(UInt16)
  DIRECTORY_OFFSET   = HEADER_BYTES
  COMPACT_PAGE_BYTES = ROWS_PER_PAGE * P8Codec::COMPACT_ROW_BYTES
  WIDE_PAGE_BYTES    = ROWS_PER_PAGE * P8Codec::ROW_BYTES
  MIN_ROWS           = ROWS_PER_PAGE
  MAX_ROWS           = 262_112

  private alias Half = ML::GGUF::Inkling2ColdP4Codec

  # The Array fields keep the decoded slices' storage alive while a candidate
  # is retained by the caller.
  class Candidates
    getter compact : Bytes?
    getter wide : Bytes

    @compact_values : Array(UInt16)?
    @wide_values : Array(UInt16)

    def initialize(@compact : Bytes?, @wide : Bytes, @compact_values : Array(UInt16)?, @wide_values : Array(UInt16))
    end

    def compact_decoded : Slice(UInt16)?
      @compact_values.try { |values| Slice.new(values.to_unsafe, values.size) }
    end

    def wide_decoded : Slice(UInt16)
      Slice.new(@wide_values.to_unsafe, @wide_values.size)
    end
  end

  # Pack one page of 32 rows. The caller supplies the all-zero dummy row in
  # slot zero of the first page. Compact uses native Compact4 refinement;
  # Wide keeps mandatory tails and fills up to eight slots by residual rank.
  def candidates(source : Slice(UInt16)) : Candidates
    validate_page_source!(source)

    compact = Bytes.new(COMPACT_PAGE_BYTES, 0_u8)
    compact_values = Array(UInt16).new(PAGE_VALUES, 0_u16)
    compact_valid = true
    begin
      P8Codec.pack!(source, compact, compact: true, refine: true)
      decode_page!(compact, true, Slice.new(compact_values.to_unsafe, compact_values.size))
    rescue ex : P8Codec::NeedsWide
      compact_valid = false
      compact_values.clear
    end

    wide = Bytes.new(WIDE_PAGE_BYTES, 0_u8)
    P8Codec.pack!(source, wide, refine: true)
    widen_refinement!(source, wide)
    wide_values = Array(UInt16).new(PAGE_VALUES, 0_u16)
    decode_page!(wide, false, Slice.new(wide_values.to_unsafe, wide_values.size))

    Candidates.new(compact_valid ? compact : nil, wide,
      compact_valid ? compact_values : nil, wide_values)
  end

  # Pack a complete prefix. Row zero is copied verbatim to the FP16 header;
  # its native P8 slot is zeroed and skipped by decode.
  def pack(source : Slice(UInt16), wide_pages : Array(Int32)) : Bytes
    rows = rows_for_source!(source)
    page_count = rows // ROWS_PER_PAGE
    wide = Array(Bool).new(page_count, false)
    wide_pages.each do |page|
      unless page >= 0 && page < page_count
        raise ArgumentError.new("Paged P8 Wide page index is out of range")
      end
      raise ArgumentError.new("Paged P8 Wide page index is duplicated") if wide[page]
      wide[page] = true
    end

    # P8Codec validates every page. Row zero is omitted from page zero's
    # input, so validate the preserved header separately.
    (HEADER_BYTES // 2).times do |i|
      half = source[i]
      raise ArgumentError.new("QBit state values must be finite") if (half & 0x7c00_u16) == 0x7c00_u16
    end

    directory_end = DIRECTORY_OFFSET.to_i64 + page_count.to_i64 * sizeof(UInt32)
    data_start = align16(directory_end)
    total_bytes = data_start
    page_count.times do |page|
      total_bytes += wide[page] ? WIDE_PAGE_BYTES : COMPACT_PAGE_BYTES
    end
    if total_bytes > Int32::MAX
      raise ArgumentError.new("Paged P8 stream is too large")
    end

    packed = Bytes.new(total_bytes.to_i32, 0_u8)
    (HEADER_BYTES // 2).times do |i|
      write_u16(packed, i.to_i64 * 2, source[i])
    end

    # One reusable page buffer keeps allocation bounded even for the largest
    # supported prefix.
    page_values = Array(UInt16).new(PAGE_VALUES, 0_u16)
    page_source = Slice.new(page_values.to_unsafe, page_values.size)
    cursor = data_start
    page_count.times do |page|
      fill_page_source!(source, page_source, page)
      use_wide = wide[page]
      page_bytes = use_wide ? WIDE_PAGE_BYTES : COMPACT_PAGE_BYTES
      write_u32(packed, DIRECTORY_OFFSET.to_i64 + page.to_i64 * 4,
        cursor.to_u32 | (use_wide ? 1_u32 : 0_u32))
      target = packed[cursor, page_bytes]
      begin
        if use_wide
          P8Codec.pack!(page_source, target, refine: true)
          widen_refinement!(page_source, target)
        else
          P8Codec.pack!(page_source, target, compact: true, refine: true)
        end
      rescue ex : P8Codec::NeedsWide
        raise ArgumentError.new("Paged P8 page #{page} requires Wide storage")
      end
      cursor += page_bytes
    end

    packed
  end

  # Check directory offsets, page extents, native record structure, and the
  # decoded zero dummy without allocating a decoded prefix.
  def validate!(data : Bytes, rows : Int32) : Nil
    levels = P8Codec.levels
    visit_pages(data, rows) do |payload, wide, first|
      validate_page!(payload, wide, levels, first)
    end
  end

  # Fresh GPU records have already passed native packing checks. Validate
  # the exact header and every address without reconstructing each channel.
  def validate_directory!(data : Bytes, rows : Int32) : Nil
    visit_pages(data, rows) { |_, _, _| }
  end

  private def visit_pages(data : Bytes, rows : Int32, &) : Nil
    validate_rows!(rows)
    page_count = rows // ROWS_PER_PAGE
    directory_end = DIRECTORY_OFFSET.to_i64 + page_count.to_i64 * sizeof(UInt32)
    data_start = align16(directory_end)
    raise ArgumentError.new("Paged P8 stream is shorter than its directory") if data.size.to_i64 < data_start
    (HEADER_BYTES // 2).times do |i|
      half = read_u16(data, i.to_i64 * 2)
      raise ArgumentError.new("Paged P8 header contains a nonfinite FP16 value") if (half & 0x7c00_u16) == 0x7c00_u16
    end

    cursor = data_start
    page_count.times do |page|
      entry = read_u32(data, DIRECTORY_OFFSET.to_i64 + page.to_i64 * 4)
      use_wide = (entry & 1_u32) != 0
      offset = (entry & 0xffff_fffe_u32).to_i64
      page_bytes = use_wide ? WIDE_PAGE_BYTES : COMPACT_PAGE_BYTES
      unless offset == cursor
        raise ArgumentError.new("Paged P8 directory offsets are invalid")
      end
      if offset + page_bytes > data.size.to_i64
        raise ArgumentError.new("Paged P8 page is truncated")
      end
      yield data[offset, page_bytes], use_wide, page == 0
      cursor += page_bytes
    end
    unless cursor == data.size.to_i64
      raise ArgumentError.new("Paged P8 stream has trailing or missing bytes")
    end
  end

  # Decode to row-major [rows, 2, 8, 128] FP16 bits. The first page's slot
  # zero is a dummy; row zero is restored from the exact header instead.
  def decode(data : Bytes, rows : Int32) : Slice(UInt16)
    validate!(data, rows)
    output = Array(UInt16).new(rows.to_i64 * VALUES_PER_ROW, 0_u16)
    (HEADER_BYTES // 2).times do |i|
      output[i] = read_u16(data, i.to_i64 * 2)
    end

    levels = P8Codec.levels
    page_count = rows // ROWS_PER_PAGE
    page_count.times do |page|
      entry = read_u32(data, DIRECTORY_OFFSET.to_i64 + page.to_i64 * 4)
      use_wide = (entry & 1_u32) != 0
      offset = (entry & 0xffff_fffe_u32).to_i64
      page_bytes = use_wide ? WIDE_PAGE_BYTES : COMPACT_PAGE_BYTES
      decode_page!(data[offset, page_bytes], !use_wide,
        Slice.new(output.to_unsafe, output.size), page.to_i32, levels)
    end
    Slice.new(output.to_unsafe, output.size)
  end

  private def validate_page_source!(source : Slice(UInt16)) : Nil
    unless source.size == PAGE_VALUES
      raise ArgumentError.new("Paged P8 candidates require exactly 32 rows")
    end
  end

  private def rows_for_source!(source : Slice(UInt16)) : Int32
    unless source.size % VALUES_PER_ROW == 0
      raise ArgumentError.new("Paged P8 source must contain complete rows")
    end
    rows = source.size // VALUES_PER_ROW
    validate_rows!(rows)
    rows
  end

  private def validate_rows!(rows : Int32) : Nil
    unless rows >= MIN_ROWS && rows <= MAX_ROWS && rows % ROWS_PER_PAGE == 0
      raise ArgumentError.new("Paged P8 rows must be a supported multiple of 32")
    end
  end

  private def fill_page_source!(source : Slice(UInt16), page : Slice(UInt16), page_index : Int32) : Nil
    source_offset = page_index.to_i64 * PAGE_VALUES
    PAGE_VALUES.times do |i|
      page[i] = source[source_offset + i]
    end
    if page_index == 0
      VALUES_PER_ROW.times { |i| page[i] = 0_u16 }
    end
  end

  # P8Codec's native refinement selects mandatory tails plus at most four
  # residuals. Keep that set and merge the next residuals into the Wide record
  # until eight slots are used.
  private def widen_refinement!(source : Slice(UInt16), packed : Bytes) : Nil
    levels = P8Codec.levels
    heads = source.size // VALUES_PER_HEAD
    heads.times do |head|
      offset = head.to_i64 * P8Codec::HEAD_BYTES
      source_offset = head.to_i64 * VALUES_PER_HEAD
      tail_indices = StaticArray(Int32, 8).new(-1)
      tail_count = 0
      8.times do |slot|
        channel = packed[offset + 136 + slot].to_i
        break if channel == 255
        tail_indices[tail_count] = channel
        tail_count += 1
      end
      next if tail_count == 8

      capacity = 8 - tail_count
      errors = StaticArray(Float32, 8).new(0.0_f32)
      extras = StaticArray(Int32, 8).new(-1)
      mean = read_u32(packed, offset + 128).unsafe_as(Float32)
      sigma = read_u32(packed, offset + 132).unsafe_as(Float32)
      VALUES_PER_HEAD.times do |channel|
        already_tail = false
        tail_count.times { |slot| already_tail = true if tail_indices[slot] == channel }
        next if already_tail
        value = Half.fp16_to_f32(source[source_offset + channel])
        reconstructed = mean + sigma * levels[packed[offset + channel]]
        rounded = Half.fp16_to_f32(round_f16(reconstructed))
        error = (value - rounded).abs
        next unless error > 0.0_f32
        capacity.times do |slot|
          next unless error > errors[slot]
          (capacity - 1).downto(slot + 1) do |j|
            errors[j] = errors[j - 1]
            extras[j] = extras[j - 1]
          end
          errors[slot] = error
          extras[slot] = channel
          break
        end
      end

      capacity.times do |slot|
        channel = extras[slot]
        next if channel < 0
        position = tail_count
        while position > 0 && packed[offset + 136 + position - 1].to_i > channel
          packed[offset + 136 + position] = packed[offset + 136 + position - 1]
          write_u16(packed, offset + 144 + position * 2,
            read_u16(packed, offset + 144 + (position - 1) * 2))
          position -= 1
        end
        packed[offset + 136 + position] = channel.to_u8
        write_u16(packed, offset + 144 + position * 2, source[source_offset + channel])
        tail_count += 1
      end
    end
  end

  private def decode_page!(packed : Bytes, compact : Bool, output : Slice(UInt16), page_index : Int32 = -1,
                           levels : Array(Float32) = P8Codec.levels) : Nil
    head_bytes = compact ? P8Codec::COMPACT_HEAD_BYTES : P8Codec::HEAD_BYTES
    row_bytes = compact ? P8Codec::COMPACT_ROW_BYTES : P8Codec::ROW_BYTES
    ROWS_PER_PAGE.times do |row|
      next if page_index == 0 && row == 0
      output_row = page_index < 0 ? row : page_index * ROWS_PER_PAGE + row
      HEADS_PER_ROW.times do |head|
        record_offset = row.to_i64 * row_bytes + head.to_i64 * head_bytes
        output_offset = output_row.to_i64 * VALUES_PER_ROW + head.to_i64 * VALUES_PER_HEAD
        decode_record!(packed, record_offset, compact, output, output_offset, levels)
      end
    end
  end

  private def decode_record!(packed : Bytes, offset : Int64, compact : Bool, output : Slice(UInt16),
                             output_offset : Int64, levels : Array(Float32)) : Nil
    tail_capacity = compact ? 4 : 8
    tail_map = StaticArray(Int8, VALUES_PER_HEAD).new(-1_i8)
    tail_capacity.times do |slot|
      channel = packed[offset + 136 + slot].to_i
      break if channel == 255
      tail_map[channel] = slot.to_i8
    end
    mean = read_u32(packed, offset + 128).unsafe_as(Float32)
    sigma = read_u32(packed, offset + 132).unsafe_as(Float32)
    VALUES_PER_HEAD.times do |channel|
      slot = tail_map[channel]
      bits = if slot >= 0
               slot_i = slot.to_i
               if compact
                 (packed[offset + 140 + slot_i].to_u16 << 8) | packed[offset + channel].to_u16
               else
                 read_u16(packed, offset + 144 + slot_i * 2)
               end
             else
               round_f16(mean + sigma * levels[packed[offset + channel]])
             end
      output[output_offset + channel] = bits
    end
  end

  private def validate_page!(page : Bytes, wide : Bool, levels : Array(Float32), check_dummy : Bool) : Nil
    head_bytes = wide ? P8Codec::HEAD_BYTES : P8Codec::COMPACT_HEAD_BYTES
    row_bytes = wide ? P8Codec::ROW_BYTES : P8Codec::COMPACT_ROW_BYTES
    ROWS_PER_PAGE.times do |row|
      HEADS_PER_ROW.times do |head|
        record_offset = row.to_i64 * row_bytes + head.to_i64 * head_bytes
        validate_record!(page, record_offset, wide, levels, check_dummy && row == 0)
      end
    end
  end

  private def validate_record!(packed : Bytes, offset : Int64, wide : Bool, levels : Array(Float32), check_zero : Bool) : Nil
    compact = !wide
    capacity = wide ? 8 : 4
    mean = read_u32(packed, offset + 128).unsafe_as(Float32)
    sigma = read_u32(packed, offset + 132).unsafe_as(Float32)
    unless mean.finite? && sigma.finite? && sigma >= 0.0_f32
      raise ArgumentError.new("Paged P8 record has invalid moments")
    end

    tail_map = StaticArray(Int8, VALUES_PER_HEAD).new(-1_i8)
    tail_count = 0
    previous = -1
    sentinel = false
    capacity.times do |slot|
      channel = packed[offset + 136 + slot].to_i
      if channel == 255
        sentinel = true
        next
      end
      if sentinel || channel >= VALUES_PER_HEAD || channel <= previous
        raise ArgumentError.new("Paged P8 record has invalid tail indices")
      end
      tail_map[channel] = slot.to_i8
      previous = channel
      tail_count += 1
    end
    if compact
      tail_count.upto(3) do |slot|
        unless packed[offset + 140 + slot] == 0_u8
          raise ArgumentError.new("Paged P8 compact record has nonzero unused tails")
        end
      end
    else
      tail_count.upto(7) do |slot|
        unless read_u16(packed, offset + 144 + slot * 2) == 0_u16
          raise ArgumentError.new("Paged P8 Wide record has nonzero unused tails")
        end
      end
    end

    VALUES_PER_HEAD.times do |channel|
      slot = tail_map[channel]
      bits = if slot >= 0
               slot_i = slot.to_i
               if compact
                 (packed[offset + 140 + slot_i].to_u16 << 8) | packed[offset + channel].to_u16
               else
                 read_u16(packed, offset + 144 + slot_i * 2)
               end
             else
               reconstructed = mean + sigma * levels[packed[offset + channel]]
               unless reconstructed.finite? && reconstructed.abs < 65_520.0_f32
                 raise ArgumentError.new("Paged P8 reconstruction overflows FP16")
               end
               round_f16(reconstructed)
             end
      if (bits & 0x7c00_u16) == 0x7c00_u16
        raise ArgumentError.new("Paged P8 record contains a nonfinite FP16 value")
      end
      if check_zero && bits != 0_u16
        raise ArgumentError.new("Paged P8 first page is missing its zero dummy")
      end
    end
  end

  private def round_f16(value : Float32) : UInt16
    bits = value.unsafe_as(UInt32)
    sign = (bits >> 16) & 0x8000_u32
    exponent = ((bits >> 23) & 0xff_u32).to_i32
    mantissa = bits & 0x007f_ffff_u32
    raise ArgumentError.new("Nonfinite Paged P8 reconstruction") if exponent == 255
    return sign.to_u16 if exponent == 0

    unbiased = exponent - 127
    if unbiased > 15
      raise ArgumentError.new("Paged P8 reconstruction overflows FP16")
    elsif unbiased >= -14
      rounded = mantissa + 0xfff_u32 + ((mantissa >> 13) & 1_u32)
      magnitude = ((exponent - 112).to_u32 << 10) + (rounded >> 13)
      raise ArgumentError.new("Paged P8 reconstruction overflows FP16") if magnitude >= 0x7c00_u32
      (sign | magnitude).to_u16
    elsif unbiased < -25
      sign.to_u16
    else
      significand = 0x0080_0000_u32 | mantissa
      shift = -unbiased - 1
      rounded = (significand + ((1_u32 << (shift - 1)) - 1_u32) +
                 ((significand >> shift) & 1_u32)) >> shift
      (sign | rounded).to_u16
    end
  end

  private def align16(value : Int64) : Int64
    (value + 15) & ~15_i64
  end

  private def read_u16(bytes : Bytes, offset : Int64) : UInt16
    bytes[offset].to_u16 | (bytes[offset + 1].to_u16 << 8)
  end

  private def write_u16(bytes : Bytes, offset : Int64, value : UInt16) : Nil
    bytes[offset] = (value & 0xff_u16).to_u8
    bytes[offset + 1] = (value >> 8).to_u8
  end

  private def read_u32(bytes : Bytes, offset : Int64) : UInt32
    bytes[offset].to_u32 | (bytes[offset + 1].to_u32 << 8) |
      (bytes[offset + 2].to_u32 << 16) | (bytes[offset + 3].to_u32 << 24)
  end

  private def write_u32(bytes : Bytes, offset : Int64, value : UInt32) : Nil
    4.times { |i| bytes[offset + i] = ((value >> (8 * i)) & 0xff_u32).to_u8 }
  end
end
