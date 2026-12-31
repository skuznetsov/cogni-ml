require "../../src/ml/models/dory2/metal/p8_session"
require "./qbit_reconstruction"

module Dory2Reference::QBitReplay
  alias Dory = ML::Dory2::Metal
  alias Reconstruction = Dory2Reference::QBitReconstruction
  VOCAB         = 131072
  KV_HEADS      =      8
  KV_ROW_BYTES  =   4096
  HEADS_PER_ROW = 2 * KV_HEADS
  STAGING_ROWS  = 32

  record ColdReconstructionStats, packed_bytes : Int64, tail_exceptions : Int64

  class ReplayQbitSession < Dory::P8Session
    def reconstruct_cold!(first : Int32, last : Int32, kv_mode : String, precision : Int32, keep_outliers : Bool,
                          fp16_slots : Array(Int32) = [] of Int32, *, refine : Bool = false) : Int64
      reconstruct_cold_with_stats!(first, last, kv_mode, precision, keep_outliers, fp16_slots, refine: refine).packed_bytes
    end

    def reconstruct_cold_with_stats!(first : Int32, last : Int32, kv_mode : String, precision : Int32, keep_outliers : Bool,
                                     fp16_slots : Array(Int32) = [] of Int32, *, refine : Bool = false) : ColdReconstructionStats
      unless 0 <= first <= last <= @position
        raise ArgumentError.new("Invalid cold KV interval")
      end
      return ColdReconstructionStats.new(0_i64, 0_i64) if first == last

      staging = ML::MetalBuffer.new(STAGING_ROWS.to_i64 * KV_ROW_BYTES)
      begin
        source = Slice.new(staging.contents.as(UInt16*), STAGING_ROWS * KV_ROW_BYTES // sizeof(UInt16))
        packed_bytes = 0_i64
        tail_exceptions = 0_i64
        @kv.each_with_index do |slot, index|
          next if fp16_slots.includes?(index)
          unless slot.offset % 4 == 0 && slot.size == @context.to_i64 * KV_ROW_BYTES
            raise "Unexpected Dory2 KV slot layout"
          end
          pos = first
          while pos < last
            rows = Math.min(STAGING_ROWS, last - pos)
            offset = (slot.offset + pos.to_i64 * KV_ROW_BYTES).to_i32
            bytes = rows * KV_ROW_BYTES
            ML::Metal::Dispatch.execute_blit do |blit|
              blit.copy_buffer(slot.buffer, offset, staging, 0, bytes)
            end
            # Each token contains eight K heads followed by eight V heads.
            first_head = kv_mode == "v" ? KV_HEADS : 0
            heads_per_row = kv_mode == "kv" ? HEADS_PER_ROW : KV_HEADS
            stats = Reconstruction.reconstruct_with_stats!(source[0, bytes // sizeof(UInt16)], rows, HEADS_PER_ROW, first_head, heads_per_row, precision, keep_outliers: keep_outliers, refine: refine)
            packed_bytes += stats.packed_bytes
            tail_exceptions += stats.tail_exceptions.to_i64
            ML::Metal::Dispatch.execute_blit do |blit|
              blit.copy_buffer(staging, 0, slot.buffer, offset, bytes)
            end
            pos += rows
          end
        end
        ColdReconstructionStats.new(packed_bytes, tail_exceptions)
      ensure
        staging.release
      end
    end

    def slot_count : Int32
      @kv.size
    end
  end
end
