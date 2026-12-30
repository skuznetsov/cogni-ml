require "digest/sha256"
require "file_utils"
require "json"
require "../../src/ml/models/dory2/metal/session"
require "../../src/ml/metal/process_lease"

private alias Dory = ML::Dory2::Metal
private alias DoryView = ML::Dory2::View
private alias DoryRows = ML::Dory2::Metal::Rows
private alias DoryOps = ML::Dory2::Metal::Ops

private CONTEXT            = 4096
private WIDTH              = 3072
private PAIR_SLOTS         = [2, 3, 4, 5, 6, 7]
private KV_BYTES_PER_TOKEN = Dory::Ops::KV_BYTES_PER_TOKEN
private SLOT_KV_BYTES      = CONTEXT.to_i64 * KV_BYTES_PER_TOKEN

private class KVPairCapture
  @queries = {} of Int32 => DoryView
  @outputs = {} of Int32 => DoryView
  @calibration_queries = {} of Int32 => DoryView
  @calibration_outputs = {} of Int32 => DoryView
  @calibration_hits = {} of Int32 => Array(Int32)
  @step : Int32? = nil
  @completed = 0
  @hits = {} of Int32 => Int32
  @calibration_active = false

  def initialize(@steps : Int32, @calibration_steps : Int32, @calibration_start : Int32, @slots : Array(Int32))
    @slots.each do |slot|
      byte_count = @steps.to_i64 * WIDTH * sizeof(Float32)
      @queries[slot] = DoryView.new(ML::MetalBuffer.new(byte_count, ML::StorageMode::Shared))
      @outputs[slot] = DoryView.new(ML::MetalBuffer.new(byte_count, ML::StorageMode::Shared))
      if @calibration_steps > 0
        calibration_bytes = @calibration_steps.to_i64 * WIDTH * sizeof(Float32)
        @calibration_queries[slot] = DoryView.new(ML::MetalBuffer.new(calibration_bytes, ML::StorageMode::Shared))
        @calibration_outputs[slot] = DoryView.new(ML::MetalBuffer.new(calibration_bytes, ML::StorageMode::Shared))
        @calibration_hits[slot] = Array.new(@calibration_steps, 0)
      end
    end
    @calibration_active = @calibration_steps > 0
  end

  def begin_step(step : Int32) : Nil
    unless @step.nil? && step == @completed && step.in?(0...@steps)
      raise "Invalid KV pair capture step #{step}"
    end
    @step = step
    @hits.clear
  end

  def finish_step : Nil
    step = @step || raise "No active KV pair capture step"
    unless @slots.all? { |slot| @hits[slot]? == 1 }
      raise "Missing or duplicated attention visits at capture step #{step}: #{@hits}"
    end
    @completed += 1
    @step = nil
  end

  def cancel_step : Nil
    @step = nil
    @hits.clear
  end

  def finish_calibration : Nil
    return unless @calibration_active
    @slots.each do |slot|
      hits = @calibration_hits[slot]
      unless hits.all? { |count| count == 1 }
        missing = hits.each_index.select { |index| hits[index] == 0 }
        duplicated = hits.each_index.select { |index| hits[index] > 1 }
        raise "Incomplete or duplicated calibration visits for slot #{slot}: missing=#{missing}, duplicated=#{duplicated}"
      end
    end
    @calibration_active = false
  end

  def record(op : DoryOps, slot : Int32, q : DoryRows, output : DoryRows, pos : Int32) : Nil
    return unless @slots.includes?(slot)
    unless q.count == output.count && q.width == WIDTH && output.width == WIDTH &&
           q.stride >= WIDTH && output.stride >= WIDTH
      raise "Unexpected Dory2 Q/output shape for slot #{slot}: q=#{q.count}x#{q.width}/#{q.stride}, " \
            "out=#{output.count}x#{output.width}/#{output.stride}"
    end

    if step = @step
      unless q.count == 1
        raise "Expected one attention row during teacher-forced capture for slot #{slot}, got #{q.count}"
      end
      expected_pos = CONTEXT - @steps + step
      raise "Unexpected teacher-forced position #{pos}, expected #{expected_pos}" unless pos == expected_pos
      unless @hits[slot]?.nil?
        raise "Duplicate Dory2 attention visit for slot #{slot} at capture step #{step}"
      end
      copy_row(op, @queries[slot].slice(step * WIDTH, WIDTH), q[0], slot, "Q")
      copy_row(op, @outputs[slot].slice(step * WIDTH, WIDTH), output[0], slot, "output")
      @hits[slot] = 1
    end

    return unless @calibration_active
    q.count.times do |row|
      index = pos + row - @calibration_start
      next unless index.in?(0...@calibration_steps)
      hits = @calibration_hits[slot]
      unless hits[index] == 0
        raise "Duplicate Dory2 calibration visit for slot #{slot} at position #{pos + row}"
      end
      offset = index * WIDTH
      copy_row(op, @calibration_queries[slot].slice(offset, WIDTH), q[row], slot, "calibration Q")
      copy_row(op, @calibration_outputs[slot].slice(offset, WIDTH), output[row], slot, "calibration output")
      hits[index] = 1
    end
  end

  def complete? : Bool
    @completed == @steps && @step.nil?
  end

  def query_bytes(slot : Int32) : Bytes
    bytes(@queries[slot])
  end

  def output_bytes(slot : Int32) : Bytes
    bytes(@outputs[slot])
  end

  def calibration_query_bytes(slot : Int32) : Bytes
    bytes(@calibration_queries[slot])
  end

  def calibration_output_bytes(slot : Int32) : Bytes
    bytes(@calibration_outputs[slot])
  end

  def validate_finite! : Nil
    raise "KV pair capture is incomplete" unless complete?
    @slots.each do |slot|
      [{"q", @queries[slot]}, {"out", @outputs[slot]}].each do |name, view|
        values = view.buffer.contents.as(Float32*)
        count = @steps * WIDTH
        count.times do |index|
          raise "Nonfinite #{name} value for slot #{slot} at #{index}" unless values[index].finite?
        end
      end
      if @calibration_steps > 0
        unless !@calibration_active && @calibration_hits[slot].all? { |count| count == 1 }
          raise "KV pair calibration is incomplete for slot #{slot}"
        end
        [{"cal.q", @calibration_queries[slot]}, {"cal.out", @calibration_outputs[slot]}].each do |name, view|
          values = view.buffer.contents.as(Float32*)
          count = @calibration_steps * WIDTH
          count.times do |index|
            raise "Nonfinite #{name} value for slot #{slot} at #{index}" unless values[index].finite?
          end
        end
      end
    end
  end

  def close : Nil
    @queries.each_value { |view| view.buffer.release }
    @outputs.each_value { |view| view.buffer.release }
    @calibration_queries.each_value { |view| view.buffer.release }
    @calibration_outputs.each_value { |view| view.buffer.release }
    @queries.clear
    @outputs.clear
    @calibration_queries.clear
    @calibration_outputs.clear
  end

  private def copy_row(op : DoryOps, destination : DoryView, source : DoryView, slot : Int32, name : String) : Nil
    unless source.size == WIDTH * sizeof(Float32) && destination.size == WIDTH * sizeof(Float32)
      raise "Dory2 #{name} row views do not contain #{WIDTH} FP32 values for slot #{slot}"
    end
    op.map("dory2_copy", destination, source)
  end

  private def bytes(view : DoryView) : Bytes
    Slice.new(view.buffer.contents.as(UInt8*), view.size.to_i32)
  end
end

module ML::Dory2::Metal
  class Session
    @kv_pair_capture : KVPairCapture? = nil

    def kv_pair_capture=(capture : KVPairCapture?) : Nil
      @kv_pair_capture = capture
    end

    def capture_kv_view(slot : Int32) : DoryView
      @kv[slot]
    end

    # Keep the production attention path and copy only the requested live Q
    # and pre-W_o attention output rows into the fixture buffers.
    private def attend(op : Ops, slot : Int32, q : Rows, k : Rows, v : Rows, pos : Int32, output : Rows) : Nil
      op.attention(q, k, v, @kv[slot], pos, output, @scratch[:workspace])
      @kv_pair_capture.try &.record(op, slot, q, output, pos)
    end
  end
end

private def target_slots(layout : ML::Dory2::Layout) : Array(NamedTuple(slot: Int32, loop: Int32, logical: Int32, physical: Int32))
  PAIR_SLOTS.map do |slot|
    layers = layout.layers.select { |layer| layer.kind.attention? && layer.kv_slot == slot }
    raise "Expected exactly one attention layer for KV slot #{slot}, found #{layers.size}" unless layers.size == 1
    layer = layers.first
    loop = layer.loop_index || raise "KV slot #{slot} is not recurrent"
    expected_loop = slot <= 4 ? 0 : 1
    unless layer.section.recurrent? && loop == expected_loop
      raise "KV slot #{slot} maps to loop #{loop}, expected recurrent loop #{expected_loop}"
    end
    {slot: slot, loop: loop, logical: layer.logical, physical: layer.physical}
  end
end

private def check_slot_pairs!(slots : Array(NamedTuple(slot: Int32, loop: Int32, logical: Int32, physical: Int32))) : Nil
  (2..4).each do |first|
    a = slots.find { |item| item[:slot] == first } || raise "Missing KV slot #{first}"
    b = slots.find { |item| item[:slot] == first + 3 } || raise "Missing KV slot #{first + 3}"
    unless a[:loop] == 0 && b[:loop] == 1 && a[:physical] == b[:physical]
      raise "KV pair #{first}/#{first + 3} does not share one physical recurrent layer across loops"
    end
  end
end

private def check_kv_finite!(bytes : Bytes, slot : Int32) : Nil
  unless bytes.size == SLOT_KV_BYTES
    raise "Wrong KV byte count for slot #{slot}: #{bytes.size}, expected #{SLOT_KV_BYTES}"
  end
  half = bytes.to_unsafe.as(UInt16*)
  (bytes.size // 2).times do |index|
    raise "Nonfinite FP16 KV value for slot #{slot} at #{index}" if half[index] & 0x7c00_u16 == 0x7c00_u16
  end
end

all_slots = ARGV.last? == "--all-slots"
ARGV.pop if all_slots
slots = all_slots ? (0..8).to_a : PAIR_SLOTS
abort "Usage: capture_kv_pairs IDS_FILE OUTPUT_DIR STEPS [--calibration N] [--all-slots]" unless ARGV.size == 3 || ARGV.size == 5
steps = ARGV[2].to_i?
abort "STEPS must be 12 or 16" unless steps && steps.in?(12, 16)
steps = steps.not_nil!
prefix_count = CONTEXT - steps
calibration_steps = 0
if ARGV.size == 5
  abort "Expected trailing --calibration N" unless ARGV[3] == "--calibration"
  parsed_calibration = ARGV[4].to_i?
  abort "CALIBRATION must be an integer in 1..#{prefix_count}" unless parsed_calibration && parsed_calibration.in?(1..prefix_count)
  calibration_steps = parsed_calibration.not_nil!
end
calibration_start = prefix_count - calibration_steps
raw_ids = File.read(ARGV[0]).strip
fields = raw_ids.split(',')
abort "IDS_FILE must contain comma-delimited integer token IDs" if fields.empty? || fields.any? { |field| field.strip.empty? }
all_ids = fields.map do |field|
  value = field.strip.to_i?
  abort "IDS_FILE contains a non-integer token ID" unless value
  value.not_nil!
end
abort "IDS_FILE must contain at least #{CONTEXT} token IDs" if all_ids.size < CONTEXT
ids = all_ids.first(CONTEXT)
abort "Token IDs must be in 0..131071" unless ids.all? { |id| id.in?(0...131072) }

model_path = ENV["DORY2_Q4_GGUF"]? || abort "Set DORY2_Q4_GGUF to the local Dory2 Q4_K_M GGUF"
output_dir = File.expand_path(ARGV[1])
abort "OUTPUT_DIR already exists: #{output_dir}" if File.exists?(output_dir)
parent_dir = File.dirname(output_dir)
Dir.mkdir_p(parent_dir)
staging_dir = "#{output_dir}.tmp-#{Process.pid}"
abort "Temporary output path already exists: #{staging_dir}" if File.exists?(staging_dir)
Dir.mkdir(staging_dir)

lease = ML::Metal::ProcessLease.acquire
begin
  weights = Dory::Weights.new(model_path)
  begin
    raise "Expected Dory2 Q4_K_M weights" unless weights.inspector.quantized?
    session = Dory::Session.new(weights, 2, CONTEXT)
    begin
      raise "Expected per-loop cache mode" unless session.layout.cache_mode.per_loop?
      slot_metadata = target_slots(session.layout)
      check_slot_pairs!(slot_metadata)
      raise "Unexpected Dory2 KV slot count: #{session.layout.kv_slots}" if session.layout.kv_slots != 9

      capture = KVPairCapture.new(steps, calibration_steps, calibration_start, slots)
      session.kv_pair_capture = capture
      begin
        session.append(ids.first(prefix_count))
        capture.finish_calibration
        captured_logits = [] of Bytes
        steps.times do |step|
          capture.begin_step(step)
          successful = false
          begin
            # Keep the production non-trace execution path. The attend hook
            # captures the live operands without changing Session control flow.
            session.append([ids[prefix_count + step]], trace: false)
            logits = session.logits
            raise "Invalid captured logits at step #{step}" unless logits.size == 131072 && logits.all?(&.finite?)
            captured_logits << Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes.dup
            capture.finish_step
            successful = true
          ensure
            capture.cancel_step unless successful
          end
        end
        raise "Captured prompt position #{session.position}, expected #{CONTEXT}" unless session.position == CONTEXT
        capture.validate_finite!

        # Re-run the same teacher-forced tokens without tracing. Bitwise logits
        # parity is an independent guard that capture did not alter inference.
        session.reset
        session.append(ids.first(prefix_count))
        ordinary_logits = [] of Bytes
        steps.times do |step|
          session.append([ids[prefix_count + step]], trace: false)
          logits = session.logits
          raise "Invalid ordinary logits at step #{step}" unless logits.size == 131072 && logits.all?(&.finite?)
          ordinary_logits << Slice.new(logits.to_unsafe, logits.size).to_unsafe_bytes.dup
        end
        raise "Ordinary replay position #{session.position}, expected #{CONTEXT}" unless session.position == CONTEXT
        unless captured_logits == ordinary_logits
          mismatch = (0...steps).find { |index| captured_logits[index] != ordinary_logits[index] }
          raise "Captured/ordinary logits differ at teacher-forced step #{mismatch}"
        end

        # One blit stages the requested exact FP16 KV regions. Q and pre-W_o output
        # rows were copied into shared FP32 buffers at each live attention visit.
        stage = ML::MetalBuffer.new(SLOT_KV_BYTES * slots.size, ML::StorageMode::Shared)
        begin
          ML::Metal::Dispatch.execute_blit do |blit|
            slots.each_with_index do |slot, index|
              view = session.capture_kv_view(slot)
              destination_offset = (index.to_i64 * SLOT_KV_BYTES).to_i32
              blit.copy_buffer(view.buffer, view.offset.to_i32, stage, destination_offset, SLOT_KV_BYTES.to_i32)
            end
          end

          artifacts = {} of String => String
          slots.each_with_index do |slot, index|
            kv = Slice.new(stage.contents.as(UInt8*) + (index.to_i64 * SLOT_KV_BYTES).to_i32, SLOT_KV_BYTES.to_i32)
            check_kv_finite!(kv, slot)
            kv_path = File.join(staging_dir, "slot#{slot}.kv")
            File.write(kv_path, kv)
            artifacts["slot#{slot}.kv"] = Digest::SHA256.hexdigest(kv)

            q = capture.query_bytes(slot)
            attn_out = capture.output_bytes(slot)
            raise "Wrong Q bytes for slot #{slot}" unless q.size == steps * WIDTH * sizeof(Float32)
            raise "Wrong output bytes for slot #{slot}" unless attn_out.size == steps * WIDTH * sizeof(Float32)
            q_path = File.join(staging_dir, "slot#{slot}.q")
            out_path = File.join(staging_dir, "slot#{slot}.out")
            File.write(q_path, q)
            File.write(out_path, attn_out)
            artifacts["slot#{slot}.q"] = Digest::SHA256.hexdigest(q)
            artifacts["slot#{slot}.out"] = Digest::SHA256.hexdigest(attn_out)
            if calibration_steps > 0
              calibration_q = capture.calibration_query_bytes(slot)
              calibration_out = capture.calibration_output_bytes(slot)
              expected_bytes = calibration_steps * WIDTH * sizeof(Float32)
              raise "Wrong calibration Q bytes for slot #{slot}" unless calibration_q.size == expected_bytes
              raise "Wrong calibration output bytes for slot #{slot}" unless calibration_out.size == expected_bytes
              calibration_q_path = File.join(staging_dir, "slot#{slot}.cal.q")
              calibration_out_path = File.join(staging_dir, "slot#{slot}.cal.out")
              File.write(calibration_q_path, calibration_q)
              File.write(calibration_out_path, calibration_out)
              artifacts["slot#{slot}.cal.q"] = Digest::SHA256.hexdigest(calibration_q)
              artifacts["slot#{slot}.cal.out"] = Digest::SHA256.hexdigest(calibration_out)
            end
          end

          final_logits_sha256 = captured_logits.map { |bytes| Digest::SHA256.hexdigest(bytes) }
          metadata = {
            schema:                                    "dory2-kv-pairs",
            version:                                   1,
            model_kind:                                "Dory2 Q4_K_M",
            loops:                                     2,
            cache_mode:                                "per_loop",
            context_tokens:                            CONTEXT,
            ids_file_tokens:                           all_ids.size,
            ids_used_tokens:                           CONTEXT,
            ids_used_sha256:                           Digest::SHA256.hexdigest(ids.join(",")),
            query_steps:                               steps,
            kv_dtype:                                  "float16",
            kv_shape:                                  [CONTEXT, 2, 8, 128],
            query_dtype:                               "float32",
            query_shape:                               [steps, 24, 128],
            output_dtype:                              "float32",
            output_shape:                              [steps, 24, 128],
            output_semantics:                          "attention output before attn_output projection W_o",
            pair_mapping:                              slot_metadata,
            captured_vs_ordinary_logits_bitwise_equal: true,
            final_logits_sha256:                       final_logits_sha256,
            artifacts_sha256:                          artifacts,
          }
          if all_slots
            mapping = session.layout.layers.select(&.kind.attention?).map do |layer|
              {slot: layer.kv_slot.not_nil!, loop: layer.loop_index, logical: layer.logical, physical: layer.physical}
            end
            raise "Unexpected attention slot order" unless mapping.map(&.[:slot]) == slots
            metadata = metadata.merge({attention_mapping: mapping})
          end
          if calibration_steps > 0
            metadata = metadata.merge({
              calibration_steps:        calibration_steps,
              calibration_start:        calibration_start,
              calibration_dtype:        "float32",
              calibration_query_shape:  [calibration_steps, 24, 128],
              calibration_output_shape: [calibration_steps, 24, 128],
            })
          end
          File.write(File.join(staging_dir, "metadata.json"), metadata.to_pretty_json)
          File.rename(staging_dir, output_dir)
        ensure
          stage.release
        end
      ensure
        capture.close
        session.close
      end
    ensure
      weights.close
    end
  ensure
    # The output staging directory is removed only on failure; a successful
    # capture atomically renames it to OUTPUT_DIR above.
    FileUtils.rm_rf(staging_dir) if File.exists?(staging_dir)
  end
ensure
  lease.close
end

puts({capture: "complete", steps: steps, slots: slots, output_dir: output_dir}.to_json)
