module ML::Dory2::Metal::Q4Zip
  extend self

  BLOCK_BYTES    = 144
  HEADER_BYTES   =  16
  BLOCKS_PER_ROW =  12
  ROW_BYTES      = BLOCK_BYTES * BLOCKS_PER_ROW
  PAIR_BYTES     = 2 * ROW_BYTES
  WAVE_BYTES     = 1152

  # Pack pairs of consecutive 3072-wide Q4_K rows into three waves each.
  # Each lane contains eight native bytes per row in each of two code planes.
  # The sixteen-byte block headers follow the planes unchanged within a wave.
  def pack!(source : Bytes, target : Bytes) : Nil
    unless source.size > 0 && source.size == target.size && source.size % PAIR_BYTES == 0
      raise ArgumentError.new("Invalid Dory2 Q4 zip source or destination size")
    end
    raise ArgumentError.new("Read-only Q4 zip destination") if target.read_only?

    src = source.to_unsafe.address
    dst = target.to_unsafe.address
    size = source.size.to_u64
    if src <= dst ? dst - src < size : src - dst < size
      raise ArgumentError.new("Overlapping Q4 zip buffers")
    end

    source_ptr = source.to_unsafe
    target_ptr = target.to_unsafe
    (source.size // PAIR_BYTES).times do |pair|
      source_pair = source_ptr + pair * PAIR_BYTES
      target_pair = target_ptr + pair * PAIR_BYTES

      3.times do |wave|
        target_wave = target_pair + wave * WAVE_BYTES
        32.times do |lane|
          block_in_wave = lane // 8
          block = 4 * wave + block_in_wave
          segment = lane % 8
          source_segment = source_pair + block * BLOCK_BYTES + HEADER_BYTES + segment * 8
          low = target_wave + lane * 16
          high = target_wave + 512 + lane * 16
          low.copy_from(source_segment, 8)
          (low + 8).copy_from(source_segment + ROW_BYTES, 8)
          high.copy_from(source_segment + 64, 8)
          (high + 8).copy_from(source_segment + ROW_BYTES + 64, 8)
        end

        2.times do |row|
          4.times do |ix|
            (target_wave + 1024 + (row * 4 + ix) * HEADER_BYTES).copy_from(
              source_pair + row * ROW_BYTES + (4 * wave + ix) * BLOCK_BYTES, HEADER_BYTES)
          end
        end
      end
    end
  end
end
