# Compare a forced Dory2 continuation with FP16 and reconstructed QBit KV.
# Usage: replay_qbit MODEL.gguf CODE.ids [HOT=1024] [STEPS=128] [SINK=0] [cycle|greedy] [kv|k|v] [p4|p6|p8|p6-tail|p8-tail]
# CODE.ids is a comma-separated prompt. Cycle its first STEPS IDs or
# replay a greedy continuation collected with intact FP16 KV. The packed-byte estimate covers prompt KV only.
require "../../src/ml/models/dory2/metal/checkpoint"
require "./qbit_reconstruction"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private alias Reconstruction = Dory2Reference::QBitReconstruction
private VOCAB         = 131072
private KV_HEADS      =      8
private KV_ROW_BYTES  =   4096
private HEADS_PER_ROW = 2 * KV_HEADS
private STAGING_ROWS  = 32

# This tool owns the session and changes only the already committed prefix.
# All session commands and each blit complete before the next CPU access.
private class ReplayQbitSession < Dory::CheckpointSession
  def reconstruct_cold!(first : Int32, last : Int32, kv_mode : String, precision : Int32, keep_outliers : Bool) : Int64
    unless 0 <= first <= last <= @position
      raise ArgumentError.new("Invalid cold KV interval")
    end
    return 0_i64 if first == last

    staging = ML::MetalBuffer.new(STAGING_ROWS.to_i64 * KV_ROW_BYTES)
    begin
      source = Slice.new(staging.contents.as(UInt16*), STAGING_ROWS * KV_ROW_BYTES // sizeof(UInt16))
      packed_bytes = 0_i64
      @kv.each do |slot|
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
          packed_bytes += Reconstruction.reconstruct!(source[0, bytes // sizeof(UInt16)], rows, HEADS_PER_ROW, first_head, heads_per_row, precision, keep_outliers: keep_outliers)
          ML::Metal::Dispatch.execute_blit do |blit|
            blit.copy_buffer(staging, 0, slot.buffer, offset, bytes)
          end
          pos += rows
        end
      end
      packed_bytes
    ensure
      staging.release
    end
  end

  def slot_count : Int32
    @kv.size
  end
end

# Validate the entire row and independently check the GPU's greedy result.
private def checked_row(session : ReplayQbitSession, greedy : Int32, step : Int32) : Array(Float32)
  row = session.logits
  raise "Unexpected logit width at step #{step}" unless row.size == VOCAB
  best = 0
  row.each_with_index do |value, i|
    raise "Nonfinite logit at step #{step}, token #{i}" unless value.finite?
    best = i if value > row[best]
  end
  raise "Greedy result differs from logits at step #{step}: #{greedy} != #{best}" unless greedy == best
  row
end

private def forced_token(ids : Array(Int32), step : Int32) : Int32
  ids[step % ids.size]
end

private def baseline(session : ReplayQbitSession, ids : Array(Int32), steps : Int32, first : Int32?) : {Array(Array(Float32)), Array(Int32)}
  rows = [] of Array(Float32)
  greedy = [] of Int32
  # In greedy mode the first input comes from the intact prompt head.
  # Freeze the subsequent inputs before the QBit pass to compare equal histories.
  if first
    ids.clear
    ids << first
  end
  steps.times do |step|
    result = session.append([forced_token(ids, step)])
    ids << result if first && step + 1 < steps
    rows << checked_row(session, result, step)
    greedy << result
  end
  {rows, greedy}
end

private def check_control(session : ReplayQbitSession, ids : Array(Int32), rows : Array(Array(Float32)),
                          greedy : Array(Int32)) : Nil
  rows.each_with_index do |expected, step|
    result = session.append([forced_token(ids, step)])
    actual = checked_row(session, result, step)
    raise "FP16 control greedy mismatch at step #{step}" unless result == greedy[step]
    actual.each_with_index do |value, token|
      unless value.unsafe_as(UInt32) == expected[token].unsafe_as(UInt32)
        raise "FP16 control bit mismatch at step #{step}, token #{token}"
      end
    end
  end
end

private def compare_qbit(session : ReplayQbitSession, ids : Array(Int32), rows : Array(Array(Float32)),
                         greedy : Array(Int32)) : Nil
  bit_mismatches = 0_i64
  greedy_mismatches = 0
  first_bit = nil.as(Tuple(Int32, Int32)?)
  first_greedy = nil.as(Tuple(Int32, Int32, Int32)?)
  max_abs = 0.0_f64
  error_sq = 0.0_f64
  reference_sq = 0.0_f64
  rows.each_with_index do |expected, step|
    result = session.append([forced_token(ids, step)])
    actual = checked_row(session, result, step)
    if result != greedy[step]
      greedy_mismatches += 1
      first_greedy ||= {step, greedy[step], result}
    end
    actual.each_with_index do |value, token|
      reference = expected[token]
      if value.unsafe_as(UInt32) != reference.unsafe_as(UInt32)
        bit_mismatches += 1
        first_bit ||= {step, token}
      end
      error = value.to_f64 - reference.to_f64
      max_abs = Math.max(max_abs, error.abs)
      error_sq += error * error
      reference_sq += reference.to_f64 * reference.to_f64
    end
  end
  relative_l2 = if reference_sq == 0
                  error_sq == 0 ? 0.0_f64 : Float64::INFINITY
                else
                  Math.sqrt(error_sq / reference_sq)
                end
  puts "compared_rows=#{rows.size} logits=#{rows.size.to_i64 * VOCAB} bit_mismatches=#{bit_mismatches} " \
       "max_abs=#{max_abs} relative_l2=#{relative_l2} greedy_mismatches=#{greedy_mismatches}"
  puts "first_bit_disagreement=#{first_bit || "none"} first_greedy_disagreement=#{first_greedy || "none"}"
end

private def argument(index : Int32, default : Int32) : Int32
  return default if index >= ARGV.size
  ARGV[index].to_i? || raise ArgumentError.new("Invalid integer argument #{index + 1}")
end

abort "Usage: replay_qbit MODEL.gguf CODE.ids [HOT=1024] [STEPS=128] [SINK=0] [cycle|greedy] [kv|k|v] [p4|p6|p8|p6-tail|p8-tail]" unless ARGV.size.in?(2..8)

begin
  mode = ARGV[5]? || "cycle"
  raise ArgumentError.new("Expected cycle or greedy") unless mode.in?("cycle", "greedy")
  kv_mode = ARGV[6]? || "kv"
  raise ArgumentError.new("Expected kv, k or v") unless kv_mode.in?("kv", "k", "v")
  precision_mode = ARGV[7]? || "p4"
  raise ArgumentError.new("Expected p4, p6, p8, p6-tail or p8-tail") unless precision_mode.in?("p4", "p6", "p8", "p6-tail", "p8-tail")
  keep_outliers = precision_mode.ends_with?("-tail")
  precision = precision_mode[1, 1].to_i
  hot = argument(2, 1024)
  steps = argument(3, 128)
  sink = argument(4, 0)
  raise ArgumentError.new("HOT must be in 0..#{Dory::Session::MAX_CONTEXT}") unless hot.in?(0..Dory::Session::MAX_CONTEXT)
  raise ArgumentError.new("STEPS must be in 1..128") unless steps.in?(1..128)
  ids = File.read(ARGV[1]).strip.split(',').map do |part|
    part.strip.to_i? || raise ArgumentError.new("Invalid token ID")
  end
  unless !ids.empty? && ids.all? { |id| id.in?(0...VOCAB) }
    raise ArgumentError.new("Expected token IDs in 0...#{VOCAB}")
  end
  unless sink.in?(0..ids.size) && ids.size.to_i64 + steps <= Dory::Session::MAX_CONTEXT
    raise ArgumentError.new("SINK or prompt plus steps exceeds native context bounds")
  end
  cold_first = sink
  cold_last = Math.max(cold_first, ids.size - hot)
  cold_rows = cold_last - cold_first
  context = ids.size + steps

  STDOUT.sync = true
  lease = ML::Metal::ProcessLease.acquire
  begin
    weights = Dory::Weights.new(ARGV[0])
    begin
      raise "Expected Dory2 Q4_K_M weights" unless weights.inspector.quantized?
      session = ReplayQbitSession.new(weights, 2, context)
      begin
        first = session.append(ids)
        continuation = ids.dup
        session.save_checkpoint
        rows, greedy = baseline(session, continuation, steps, mode == "greedy" ? first : nil)
        session.restore_checkpoint
        session.save_checkpoint
        check_control(session, continuation, rows, greedy)
        session.restore_checkpoint
        puts "fp16_control=bitwise_equal mode=#{mode} prompt=#{ids.size} steps=#{steps} slots=#{session.slot_count}"
        packed_cold_bytes = session.reconstruct_cold!(cold_first, cold_last, kv_mode, precision, keep_outliers)
        fp16_bytes = ids.size.to_i64 * KV_ROW_BYTES * session.slot_count
        packed_heads = kv_mode == "kv" ? HEADS_PER_ROW : KV_HEADS
        exact_cold_row_bytes = KV_ROW_BYTES - packed_heads * Reconstruction::HEAD_VALUES * sizeof(UInt16)
        packed_bytes = packed_cold_bytes +
                       (cold_rows.to_i64 * exact_cold_row_bytes +
                        (ids.size - cold_rows).to_i64 * KV_ROW_BYTES) * session.slot_count
        puts "qbit_precision=#{precision} kv_mode=#{kv_mode}"
        puts "keep_outliers=true" if keep_outliers
        puts "p4_mode=#{kv_mode}" if precision == 4 && kv_mode != "kv"
        puts "cold_interval=[#{cold_first},#{cold_last}) cold_rows=#{cold_rows} " \
             "hot_rows_requested=#{hot} sink_rows=#{sink} hypothetical_packed_prompt_bytes=#{packed_bytes} " \
             "fp16_prompt_bytes=#{fp16_bytes}"
        compare_qbit(session, continuation, rows, greedy)
      ensure
        session.close
      end
    ensure
      weights.close
    end
  ensure
    lease.close
  end
rescue ex
  STDERR.puts "replay_qbit: #{ex.message}"
  exit 1
end
