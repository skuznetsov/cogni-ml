require "digest/sha256"

module ML::Dory2::LUT8Bundle
  extend self

  # One half2 table, one index per 32 weights, and paired four-bit codes.
  MATRIX_BYTES = 1024 + 12288 * 3072 // 32 + 12288 * 3072 // 2
  private LE           = IO::ByteFormat::LittleEndian

  # The payload is borrowed until the end of the block. The owner must discard
  # all earlier entries on failure, including a bad trailer or truncated entry.
  def read(io : IO, model : Bytes, allowed : Array(Int32), & : Int32, Bytes ->) : Nil
    magic = Bytes.new(8)
    io.read_fully(magic)
    raise ArgumentError.new("Invalid LUT8 bundle version") unless magic == "DORYLUT1".to_slice
    digest = Bytes.new(32)
    io.read_fully(digest)
    raise ArgumentError.new("LUT8 base GGUF mismatch") unless digest == model
    count = io.read_bytes(UInt32, LE)
    raise ArgumentError.new("Invalid LUT8 entry count") unless count > 0 && count <= allowed.size
    key = Bytes.new(4)
    data = Bytes.new(MATRIX_BYTES)
    previous = -1
    count.times do
      io.read_fully(key)
      id = LE.decode(Int32, key)
      unless id > previous && allowed.includes?(id)
        raise ArgumentError.new("Invalid or unordered LUT8 FFN layer")
      end
      previous = id
      io.read_fully(digest)
      io.read_fully(data)
      unless Digest::SHA256.new.update(model).update(key).update(data).final == digest
        raise ArgumentError.new("Damaged LUT8 entry for FFN #{id}")
      end
      256.times do |i|
        scale = LE.decode(UInt16, data[i * 4, 2])
        minimum = LE.decode(UInt16, data[i * 4 + 2, 2])
        unless 0 < scale < 0x7c00 && (minimum & 0x7fff) < 0x7c00
          raise ArgumentError.new("Invalid LUT8 table for FFN #{id}")
        end
      end
      yield id, data
    end
    raise ArgumentError.new("Trailing LUT8 data") if io.read_byte
  end
end
