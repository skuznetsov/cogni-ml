require "digest/sha256"

module ML::Dory2::LUT8Bundle
  extend self

  # One half2 table, one index per 32 weights, and paired four-bit codes.
  MATRIX_BYTES = 1024 + 12288 * 3072 // 32 + 12288 * 3072 // 2
  private LE           = IO::ByteFormat::LittleEndian

  # Each edit replaces one native code byte. Offsets refer to the original
  # down matrix and must never touch its scales or minima.
  struct DownPatch
    getter size : Int32

    def initialize(stride : Int32, @edits : Bytes)
      raise ArgumentError.new("Invalid LUT8 down type") unless stride.in?(144, 210)
      @size = 3072 * 48 * stride
      raise ArgumentError.new("Invalid LUT8 down edits") if @edits.empty? || @edits.size % 5 != 0
      previous = -1
      each_edit do |offset, _|
        pos = offset % stride
        unless previous < offset < @size && (stride == 144 ? pos >= 16 : pos < 192)
          raise ArgumentError.new("LUT8 down edit outside ordered code bytes")
        end
        previous = offset
      end
    end

    def apply(data : Bytes) : Nil
      raise ArgumentError.new("LUT8 down size mismatch") unless data.size == @size
      each_edit { |offset, code| data[offset] = code }
    end

    private def each_edit(& : Int32, UInt8 ->) : Nil
      (@edits.size // 5).times do |i|
        yield LE.decode(Int32, @edits[i * 5, 4]), @edits[i * 5 + 4]
      end
    end
  end

  # The payload is borrowed until the end of the block. The owner must discard
  # all earlier entries on failure, including a bad trailer or truncated entry.
  def read(io : IO, model : Bytes, allowed : Array(Int32), & : Int32, Bytes ->) : Nil
    read_pairs(io, model, allowed, allow_pairs: false) do |id, bytes, _|
      yield id, bytes
    end
  end

  def read_pairs(io : IO, model : Bytes, allowed : Array(Int32), *, allow_pairs = true,
                 & : Int32, Bytes, DownPatch? ->) : Nil
    magic = Bytes.new(8)
    io.read_fully(magic)
    paired = allow_pairs && magic == "DORYLUT2".to_slice
    raise ArgumentError.new("Invalid LUT8 bundle version") unless paired || magic == "DORYLUT1".to_slice
    digest = Bytes.new(32)
    io.read_fully(digest)
    raise ArgumentError.new("LUT8 base GGUF mismatch") unless digest == model
    count = io.read_bytes(UInt32, LE)
    raise ArgumentError.new("Invalid LUT8 entry count") unless count > 0 && count <= allowed.size
    key = Bytes.new(paired ? 12 : 4)
    data = Bytes.new(MATRIX_BYTES)
    previous = -1
    count.times do
      io.read_fully(key)
      id = LE.decode(Int32, key[0, 4])
      unless id > previous && allowed.includes?(id)
        raise ArgumentError.new("Invalid or unordered LUT8 FFN layer")
      end
      previous = id
      stride = paired ? LE.decode(Int32, key[4, 4]) : 0
      edits = paired ? LE.decode(Int32, key[8, 4]) : 0
      unless (stride == 0 && edits == 0) ||
             (stride.in?(144, 210) && 0 < edits <= 3072 * 48 * (stride == 144 ? 128 : 192))
        raise ArgumentError.new("Invalid LUT8 down descriptor")
      end
      io.read_fully(digest)
      io.read_fully(data)
      delta = Bytes.new(edits * 5)
      io.read_fully(delta) unless delta.empty?
      unless Digest::SHA256.new.update(model).update(key).update(data).update(delta).final == digest
        raise ArgumentError.new("Damaged LUT8 entry for FFN #{id}")
      end
      256.times do |i|
        scale = LE.decode(UInt16, data[i * 4, 2])
        minimum = LE.decode(UInt16, data[i * 4 + 2, 2])
        unless 0 < scale < 0x7c00 && (minimum & 0x7fff) < 0x7c00
          raise ArgumentError.new("Invalid LUT8 table for FFN #{id}")
        end
      end
      yield id, data, edits > 0 ? DownPatch.new(stride, delta) : nil
    end
    raise ArgumentError.new("Trailing LUT8 data") if io.read_byte
  end
end
