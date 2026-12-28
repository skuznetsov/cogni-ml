module ML::Dory2::Metal::Q4Wave
  extend self

  BLOCK_BYTES       = 144
  HEADER_BYTES      =  16
  PAYLOAD_BYTES     = 128
  BLOCKS_PER_ROW    =  12
  ROW_BYTES         = BLOCK_BYTES * BLOCKS_PER_ROW
  PAYLOAD_ROW_BYTES = PAYLOAD_BYTES * BLOCKS_PER_ROW

  # Reorder a row-major Q4_K matrix with input width 3072. Each of three
  # waves contains four blocks, with 16 bytes per lane drawn from the two
  # halves of the block payload. The original headers follow the waves.
  # Every byte is preserved, including arbitrary header bit patterns.
  def pack!(source : Bytes, target : Bytes) : Nil
    unless source.size > 0 && source.size == target.size && source.size % ROW_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 wave source or destination size")
    end
    raise ArgumentError.new("Read-only Q4 wave destination") if target.read_only?

    src = source.to_unsafe.address
    dst = target.to_unsafe.address
    size = source.size.to_u64
    if src <= dst ? dst - src < size : src - dst < size
      raise ArgumentError.new("Overlapping Q4 wave buffers")
    end

    source_ptr = source.to_unsafe
    target_ptr = target.to_unsafe
    (source.size // ROW_BYTES).times do |row|
      source_row = source_ptr + row * ROW_BYTES
      target_row = target_ptr + row * ROW_BYTES

      3.times do |wave|
        32.times do |lane|
          block = 4 * wave + lane // 8
          segment = lane % 8
          source_segment = source_row + block * BLOCK_BYTES + HEADER_BYTES + segment * 8
          target_segment = target_row + (wave * 32 + lane) * 16
          target_segment.copy_from(source_segment, 8)
          (target_segment + 8).copy_from(source_segment + 64, 8)
        end
      end

      BLOCKS_PER_ROW.times do |block|
        (target_row + PAYLOAD_ROW_BYTES + block * HEADER_BYTES).copy_from(
          source_row + block * BLOCK_BYTES, HEADER_BYTES)
      end
    end
  end
end
