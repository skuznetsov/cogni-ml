require "../../src/ml/models/dory2/metal/p8_attention"

module Dory2Reference::KVDeltaAttention
  extend self

  HEADS           =   8
  CHANNELS        = 128
  VECTORS_PER_ROW = HEADS
  P8_BYTES        = 144
  P4_BYTES        =  72
  EXACT_BYTES     = CHANNELS * 2
  PAGE_VECTORS    = 64
  HEADER_BYTES    = 16

  record VectorRecord,
    tag : UInt8,
    offset : Int32,
    bytes : Int32

  class Payload
    getter bytes : String
    getter rows : Int32
    getter vectors : Int32
    getter records : Array(VectorRecord)

    @data : Bytes

    def initialize(@bytes : String, @rows : Int32)
      raise ArgumentError.new("DVV2 row count must be positive and addressable") unless @rows.in?(1..ML::Dory2::Config::CONTEXT_4B)
      @data = @bytes.to_slice
      @vectors = @rows * VECTORS_PER_ROW
      @records = [] of VectorRecord
      validate!
    end

    private def read_u16(offset : Int32) : UInt16
      @data[offset].to_u16 | (@data[offset + 1].to_u16 << 8)
    end

    private def read_u32(offset : Int32) : UInt32
      @data[offset].to_u32 |
        (@data[offset + 1].to_u32 << 8) |
        (@data[offset + 2].to_u32 << 16) |
        (@data[offset + 3].to_u32 << 24)
    end

    private def read_f32(offset : Int32) : Float32
      read_u32(offset).unsafe_as(Float32)
    end

    private def align(value : Int32, boundary : Int32) : Int32
      (value + boundary - 1) // boundary * boundary
    end

    private def validate_moments!(offset : Int32) : Nil
      mean = read_f32(offset)
      sigma = read_f32(offset + 4)
      unless mean.finite? && sigma.finite? && sigma >= 0.0_f32
        raise ArgumentError.new("DVV2 record has invalid moments")
      end
    end

    private def validate_half!(offset : Int32) : Nil
      bits = read_u16(offset)
      raise ArgumentError.new("DVV2 record contains nonfinite FP16") if (bits & 0x7c00_u16) == 0x7c00_u16
    end

    private def validate_p4!(offset : Int32, patches : Int32) : Int32
      validate_moments!(offset)
      seen = StaticArray(Bool, CHANNELS).new(false)
      patches.times do |slot|
        patch = offset + P4_BYTES + slot * 3
        channel = @data[patch].to_i
        if channel >= CHANNELS || seen[channel]
          raise ArgumentError.new("DVV2 P4 record has duplicate or invalid patch channels")
        end
        seen[channel] = true
        validate_half!(patch + 1)
      end
      record_bytes = P4_BYTES + patches * 3
      padded_bytes = align(record_bytes, 4)
      (record_bytes...padded_bytes).each do |index|
        raise ArgumentError.new("DVV2 P4 record has nonzero alignment padding") unless @data[offset + index] == 0
      end
      padded_bytes
    end

    private def validate! : Nil
      data = @data
      size = data.size
      raise ArgumentError.new("Truncated DVV2 header") if size < HEADER_BYTES
      unless String.new(data[0, 4]) == "DVV2" && read_u32(4) == @vectors.to_u32 &&
             read_u32(8) == PAGE_VECTORS.to_u32 && read_u32(12) == 0_u32
        raise ArgumentError.new("Invalid DVV2 header")
      end

      page_count = (@vectors + PAGE_VECTORS - 1) // PAGE_VECTORS
      offsets_start = HEADER_BYTES
      descriptors_start = offsets_start + page_count * 4
      descriptors_end = descriptors_start + @vectors * 2
      body_start = align(descriptors_end, 16)
      raise ArgumentError.new("Invalid DVV2 length") unless size.in?(body_start..(body_start + @vectors * EXACT_BYTES))
      (descriptors_end...body_start).each do |index|
        raise ArgumentError.new("DVV2 descriptor padding is nonzero") unless data[index] == 0
      end

      page_offsets = Array(Int32).new(page_count) do |page|
        raw = read_u32(offsets_start + page * 4)
        raise ArgumentError.new("DVV2 page offset exceeds addressable payload") if raw > Int32::MAX
        raw.to_i32
      end
      unless page_offsets.first? == body_start && page_offsets.all? { |offset| offset % 16 == 0 && offset >= body_start && offset < size }
        raise ArgumentError.new("DVV2 page offsets are unaligned or out of bounds")
      end
      (1...page_offsets.size).each do |page|
        raise ArgumentError.new("DVV2 page offsets are not strictly increasing") unless page_offsets[page - 1] < page_offsets[page]
      end

      descriptor_values = Array(UInt16).new(@vectors) do |index|
        read_u16(descriptors_start + index * 2)
      end
      @records = Array(VectorRecord).new(@vectors, VectorRecord.new(0_u8, 0, 0))

      page_count.times do |page|
        page_start = page_offsets[page]
        page_end = page + 1 < page_count ? page_offsets[page + 1] : size
        first_vector = page * PAGE_VECTORS
        vector_count = Math.min(PAGE_VECTORS, @vectors - first_vector)
        cursor = page_start
        p8_vectors = [] of {Int32, UInt16}
        exact_vectors = [] of {Int32, UInt16}
        p4_vectors = [] of {Int32, UInt16}
        vector_count.times do |page_index|
          vector_index = first_vector + page_index
          descriptor = descriptor_values[vector_index]
          tag = (descriptor >> 12).to_u8
          unless tag == 15 || tag == 14 || tag <= 8
            raise ArgumentError.new("DVV2 descriptor has an unsupported tag")
          end
          if tag == 15
            p8_vectors << {vector_index, descriptor}
          elsif tag == 14
            exact_vectors << {vector_index, descriptor}
          else
            p4_vectors << {vector_index, descriptor}
          end
        end

        (p8_vectors + exact_vectors + p4_vectors).each do |entry|
          vector_index, descriptor = entry
          tag = (descriptor >> 12).to_u8
          word_offset = (descriptor & 0x0fff_u16).to_i32
          offset = page_start + word_offset * 4
          raise ArgumentError.new("DVV2 descriptor does not match its page record") unless offset == cursor
          record_bytes = tag == 15 ? P8_BYTES : (tag == 14 ? EXACT_BYTES : align(P4_BYTES + tag.to_i * 3, 4))
          record_end = offset + record_bytes
          raise ArgumentError.new("DVV2 record exceeds its page bounds") if record_end > page_end
          case tag
          when 15
            KVDeltaAttention.validate_p8_record!(data, offset, "DVV2")
          when 14
            CHANNELS.times { |channel| validate_half!(offset + channel * 2) }
          else
            validate_p4!(offset, tag.to_i)
          end
          @records[vector_index] = VectorRecord.new(tag, offset, record_bytes)
          cursor = record_end
        end

        padded_end = align(cursor, 16)
        unless padded_end == page_end && page_end <= size
          raise ArgumentError.new("DVV2 page bounds do not match packed records")
        end
        (cursor...page_end).each do |index|
          raise ArgumentError.new("DVV2 page alignment padding is nonzero") unless data[index] == 0
        end
      end
    end
  end

  def load_payload(path : String, rows : Int32) : Payload
    raise "Missing DVV2 payload #{path}" unless File.file?(path)
    Payload.new(File.read(path), rows)
  end

  def validate_compact_p8!(bytes : String, records : Int32, label : String) : Nil
    expected = records.to_i64 * P8_BYTES
    raise "#{label} must be exactly #{expected} bytes" unless bytes.bytesize.to_i64 == expected
    data = bytes.to_slice
    records.times { |record| validate_p8_record!(data, record * P8_BYTES, label) }
  end

  # Compact P8 stores the original low byte at the exceptional channel
  # and the high byte next to its index in the record trailer.
  def validate_p8_record!(data : Bytes, offset : Int32, label : String) : Nil
    mean = IO::ByteFormat::LittleEndian.decode(Float32, data[offset + 128, 4])
    sigma = IO::ByteFormat::LittleEndian.decode(Float32, data[offset + 132, 4])
    unless mean.finite? && sigma.finite? && sigma >= 0.0_f32
      raise ArgumentError.new("#{label} P8 record has invalid moments")
    end
    previous = -1
    4.times do |slot|
      channel = data[offset + 136 + slot].to_i
      if channel != 255
        unless previous < channel < CHANNELS
          raise ArgumentError.new("#{label} P8 record has an invalid exception list")
        end
        half = data[offset + channel].to_u16 | (data[offset + 140 + slot].to_u16 << 8)
        raise ArgumentError.new("#{label} P8 record has a nonfinite exception") if (half & 0x7c00_u16) == 0x7c00_u16
      end
      previous = channel
    end
  end
end

struct ML::Dory2::Metal::Ops
  private DELTA_SOURCE = P8_SINGLE_SOURCE + "\n" + {{ read_file("#{__DIR__}/kv_delta.metal") }}

  # The same append and reduction path as production P8 attention, with K
  # decoded from compact P8 and V reconstructed from the DVV2 donor stream.
  def attention_delta_v(q : Rows, k : Rows, v : Rows, hot : View, cold_keys : View,
                        p8_levels : View, cold_rows : Int32, donor : View, dvv : View,
                        p4_levels : View, pos : Int32, output : Rows, scratch : View) : Nil
    unless !@strict_prefill && q.count == 1 && pos.in?(ATTENTION_SPLIT_MIN_POS...Config::CONTEXT_4B) &&
           cold_rows > 0 && cold_rows <= pos && cold_keys.offset % 16 == 0 &&
           cold_keys.size == cold_rows.to_i64 * 8 * 144 && p8_levels.offset % 4 == 0 &&
           p8_levels.size == 256 * 4 && donor.offset % 16 == 0 &&
           donor.size == cold_rows.to_i64 * 8 * 144 && dvv.offset % 16 == 0 && dvv.size >= 16 &&
           p4_levels.offset % 4 == 0 && p4_levels.size == 16 * 4 && hot.size % KV_BYTES_PER_TOKEN == 0
      raise ArgumentError.new("Invalid Dory2 delta-V prefix or decode position")
    end

    local_pos = pos - cold_rows
    validate_attention(q, k, v, hot, local_pos, output)
    planes = (pos + 4096) // 4096
    inputs = {q.storage, k.storage, v.storage, cold_keys, p8_levels, donor, dvv, p4_levels}
    writers = {hot, output.storage, scratch}
    if scratch.offset % 16 != 0 || scratch.size < (planes + 1) * ATTENTION_PARTIAL_FLOATS * 4 ||
       writers.any? { |dst| inputs.any? { |src| src.buffer.same?(dst.buffer) } } ||
       hot.buffer.same?(output.storage.buffer) || hot.buffer.same?(scratch.buffer) || output.storage.buffer.same?(scratch.buffer)
      raise ArgumentError.new("Invalid Dory2 delta-V scratch or aliased buffers")
    end

    partials = scratch.slice(0, ATTENTION_PARTIAL_FLOATS)
    blocks = scratch.slice(ATTENTION_PARTIAL_FLOATS, ATTENTION_PARTIAL_FLOATS * planes)
    kernel("dory2_kv_append", k.storage, v.storage, hot)
    @encoder.set_value(local_pos.to_u32, 3)
    @encoder.dispatch_1d(1024)
    set_attention_pipeline("dory2_attention_delta_split", DELTA_SOURCE)
    q[0].bind(@encoder, 0)
    hot.bind(@encoder, 1)
    blocks.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
    @encoder.set_value(pos.to_u32, 3)
    cold_keys.bind(@encoder, 4)
    p8_levels.bind(@encoder, 5)
    @encoder.set_value(cold_rows.to_u32, 6)
    donor.bind(@encoder, 7)
    dvv.bind(@encoder, 8)
    p4_levels.bind(@encoder, 9)
    @encoder.dispatch_threadgroups({8, 16, planes}, {32, 1, 1})
    reduce_p8(blocks, partials, output[0], pos)
  end

  # Diagnostic path: one SIMD32 threadgroup reconstructs one 128-channel V
  # vector and writes 32 half4 values for bitwise comparison with slotN.kv.
  def delta_v_unpack(donor : View, dvv : View, p8_levels : View, p4_levels : View,
                     rows : Int32, output : View) : Nil
    unless rows.in?(1..Config::CONTEXT_4B) && donor.offset % 16 == 0 && donor.size == rows.to_i64 * 8 * 144 && dvv.offset % 16 == 0 && dvv.size >= 16 &&
           p8_levels.offset % 4 == 0 && p4_levels.offset % 4 == 0 && output.offset % 8 == 0 &&
           p8_levels.size == 256 * 4 && p4_levels.size == 16 * 4 &&
           output.size == rows.to_i64 * 8 * 128 * 2 &&
           {donor, dvv, p8_levels, p4_levels}.all?(&.buffer.valid?) &&
           {donor, dvv, p8_levels, p4_levels}.all? { |view| !view.buffer.same?(output.buffer) }
      raise ArgumentError.new("Invalid Dory2 delta-V diagnostic buffers")
    end
    set_attention_pipeline("dory2_delta_v_unpack", DELTA_SOURCE)
    donor.bind(@encoder, 0)
    dvv.bind(@encoder, 1)
    p8_levels.bind(@encoder, 2)
    p4_levels.bind(@encoder, 3)
    output.bind(@encoder, 4, ML::Metal::BufferAccess::Write)
    @encoder.dispatch_threadgroups({rows * 8, 1, 1}, {32, 1, 1})
  end
end
