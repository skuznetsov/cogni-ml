require "./g32_stripe"

# Two-bank dictionary packing for the compact physical G32 Stripe layout.
# A false result means one bank exceeded 256 distinct words. Callers must
# discard this scratch destination and use the ordinary Stripe packer.
module Dory2Reference::G32::Palette
  ROW_BYTES   = 1792
  TABLE_BYTES = 2048

  # Packs raw G32 rows into a 2,048-byte palette prefix and 1,792-byte rows.
  # The first table bank stores slot zero words in full. The second stores
  # slots 1..15 with only their low 18 bits. Keys are assigned by first
  # occurrence in row-major, slot-major order.
  def self.pack?(source : Bytes, target : Bytes) : Bool
    Dory2Reference::G32.check_pack_buffers!(source, target, ROW_BYTES, "palette", TABLE_BYTES)
    rows = target[TABLE_BYTES..]
    target[0, TABLE_BYTES].fill(0_u8)
    banks = {Hash(UInt32, UInt8).new, Hash(UInt32, UInt8).new}
    row_count = source.size // Stripe::SOURCE_ROW
    # Reuse Stripe in bounded chunks without allocating a second matrix.
    scratch = Bytes.new(Math.min(row_count, 64) * Stripe::ROW_BYTES)
    row_count.times do |row|
      local = row % 64
      if local == 0
        chunk = Math.min(row_count - row, 64)
        Stripe.pack!(source[row * Stripe::SOURCE_ROW, chunk * Stripe::SOURCE_ROW],
          scratch[0, chunk * Stripe::ROW_BYTES])
      end
      stripe_row = scratch[local * Stripe::ROW_BYTES, Stripe::ROW_BYTES]
      output = rows[row * ROW_BYTES, ROW_BYTES]
      output[0, 48].copy_from(stripe_row[0, 48])
      output[256, 1536].copy_from(stripe_row[304, 1536])

      16.times do |slot|
        stripe_record = 48 + 16 * slot
        output_record = 64 + 12 * slot
        output[output_record, 12].copy_from(stripe_row[stripe_record, 12])

        word = stripe_row[stripe_record + 12].to_u32 |
               (stripe_row[stripe_record + 13].to_u32 << 8) |
               (stripe_row[stripe_record + 14].to_u32 << 16) |
               (stripe_row[stripe_record + 15].to_u32 << 24)

        bank = slot == 0 ? 0 : 1
        word &= 0x3ffff_u32 unless slot == 0
        keys = banks[bank]
        key = keys[word]?
        unless key
          return false if keys.size == 256
          key = keys.size.to_u8
          keys[word] = key
          offset = bank * 1024 + key.to_i * 4
          4.times do |byte|
            target[offset + byte] = ((word >> (8 * byte)) & 255_u32).to_u8
          end
        end
        output[48 + slot] = key
      end
    end
    true
  end
end
