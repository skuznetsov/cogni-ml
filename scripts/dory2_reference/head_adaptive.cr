# Opt-in output-head overlay. The original Q4_K_M mmap remains the verifier's
# source; this packs only the rows named by the order sidecar for one-token GEMV.
module ML::Dory2::Metal
  struct HeadAdaptive
    ROWS         = 131_072
    WIDTH        =   3_072
    Q6_ROW_BYTES =   2_520
    Q4_ROW_BYTES =   1_728
    ORDER_BYTES  = ROWS * 4

    getter q6_weight : View
    getter q4_weight : View
    getter q6_ids : View
    getter q4_ids : View
    getter prefix : Int32
    getter suffix : Int32
    getter order_digest : String
    getter q4_digest : String
    getter selection_digest : String

    def initialize(@q6_weight, @q4_weight, @q6_ids, @q4_ids, @prefix, @suffix,
                   @order_digest, @q4_digest, @selection_digest)
    end

    def bytes : Int64
      @prefix.to_i64 * Q6_ROW_BYTES + @suffix.to_i64 * Q4_ROW_BYTES
    end
  end

  class Weights
    getter head_adaptive : HeadAdaptive?
    @head_adaptive_calls = 0

    def count_head_adaptive : Nil
      @head_adaptive_calls += 1
    end

    def check_visits!(n : Int32, prompt_rows : Int32) : Nil
      previous_def
      return unless trial = @head_adaptive
      expected = 1 + n - prompt_rows
      raise "Adaptive head visit count #{@head_adaptive_calls} vs #{expected}" unless @head_adaptive_calls == expected
      STDERR.puts "head_order_sha256=#{trial.order_digest} prefix=#{trial.prefix} suffix=#{trial.suffix} calls=#{@head_adaptive_calls} bytes=#{trial.bytes}"
      @head_adaptive_calls = 0
    end

    # The G32 manifest supplies the hash of the exact selection.json bytes it
    # parsed. The head order pins those bytes along with the native GGUF and
    # gamma Q4_K payload, so no independently re-read selection file is used.
    private def install_head_adaptive!(manifest : Dory2Reference::G32::Manifest,
                                       order_dir : String, q4_dir : String,
                                       requested_prefix : Int32) : Nil
      raise ArgumentError.new("Invalid adaptive head order directory") unless File.info(order_dir).directory?
      order_path = File.join(order_dir, "order.u32")
      order_json_path = File.join(order_dir, "order.json")
      raise ArgumentError.new("Missing adaptive head order files") unless File.file?(order_path) && File.file?(order_json_path)

      metadata = JSON.parse(File.read(order_json_path))
      prefix = metadata["prefix"].as_i.to_i32
      unless metadata["schema"].as_s == "dory2-head-order" && metadata["version"].as_i == 1 &&
             prefix.in?(4..131_068) && prefix % 4 == 0 && requested_prefix == prefix
        raise ArgumentError.new("Unexpected adaptive head order schema or prefix")
      end
      suffix = HeadAdaptive::ROWS - prefix
      unless suffix > 0 && suffix % 4 == 0
        raise ArgumentError.new("Adaptive head segments do not match indexed kernel geometry")
      end

      order_digest = Dory2Reference::G32::Manifest.hash!(metadata["sha256"])
      q4_digest = Dory2Reference::G32::Manifest.hash!(metadata["q4_sha256"])
      base_digest = Dory2Reference::G32::Manifest.hash!(metadata["base_sha256"])
      selection_digest = Dory2Reference::G32::Manifest.hash!(metadata["selection_sha256"])
      raise "Adaptive head base checkpoint mismatch" unless base_digest == manifest.base
      raise "Adaptive head selection checkpoint mismatch" unless selection_digest == manifest.selection_digest
      raise "Invalid adaptive head order size" unless File.size(order_path) == HeadAdaptive::ORDER_BYTES

      order_raw = File.read(order_path)
      order_bytes = order_raw.to_slice
      raise "Short adaptive head order read" unless order_bytes.size == HeadAdaptive::ORDER_BYTES
      raise "Adaptive head order digest mismatch" unless Digest::SHA256.hexdigest(order_bytes) == order_digest
      ids = Array(UInt32).new(HeadAdaptive::ROWS) do |i|
        IO::ByteFormat::LittleEndian.decode(UInt32, order_bytes[i * 4, 4])
      end
      seen = Bytes.new(HeadAdaptive::ROWS, 0_u8)
      previous = -1_i32
      ids.each_with_index do |id, index|
        raise "Adaptive head ID out of range at #{index}" unless id < HeadAdaptive::ROWS
        logical_id = id.to_i32
        raise "Duplicate adaptive head ID #{logical_id}" unless seen[logical_id] == 0
        seen[logical_id] = 1
        if index == prefix
          previous = -1
        end
        raise "Unsorted adaptive head segment at #{index}" unless logical_id > previous
        previous = logical_id
      end

      native = @inspector.tensor("output.weight")
      native_view = self["output.weight"]
      unless native.type.q6_k? && native.dims == [HeadAdaptive::WIDTH.to_i64, HeadAdaptive::ROWS.to_i64] &&
             native.data_bytes == HeadAdaptive::ROWS * HeadAdaptive::Q6_ROW_BYTES &&
             native_view.size == native.data_bytes && native_view.offset % 16 == 0
        raise ArgumentError.new("Unexpected native Dory2 output head")
      end
      source_offset = @inspector.gguf.data_offset.to_i64 + native.offset.to_i64
      unless source_offset >= 0 && source_offset + native.data_bytes <= @inspector.gguf.file_info.size
        raise ArgumentError.new("Native Dory2 output head is outside the mapped GGUF")
      end

      q4_path = File.join(q4_dir, "output.q4k")
      q4_manifest_path = File.join(q4_dir, "output.json")
      raise ArgumentError.new("Missing gamma Q4_K head files") unless File.file?(q4_path) && File.file?(q4_manifest_path)
      q4_manifest = JSON.parse(File.read(q4_manifest_path))
      checked_q4_digest = head_q4_manifest!(q4_manifest, manifest)
      unless q4_digest == checked_q4_digest && File.size(q4_path) == HeadAdaptive::ROWS * HeadAdaptive::Q4_ROW_BYTES
        raise "Adaptive head Q4_K checkpoint mismatch"
      end

      q6_bytes = prefix.to_i64 * HeadAdaptive::Q6_ROW_BYTES
      q4_bytes = suffix.to_i64 * HeadAdaptive::Q4_ROW_BYTES
      total_bytes = q6_bytes + q4_bytes
      ids_bytes = HeadAdaptive::ORDER_BYTES.to_i64
      device = ML::Metal::Device.instance
      max_buffer = WeightPlatform.gs_max_buffer_length
      available = device.recommended_working_set_size - device.current_allocated_size
      if total_bytes > max_buffer || ids_bytes > max_buffer || total_bytes + ids_bytes > available
        raise IO::Error.new("Insufficient Metal working set for adaptive head")
      end

      packed = ML::MetalBuffer.new(total_bytes)
      id_buffer = nil.as(ML::MetalBuffer?)
      begin
        id_buffer = ML::MetalBuffer.new(ids_bytes)
        ids_buffer = id_buffer.not_nil!
        raw_ids = Bytes.new(ids_buffer.contents.as(UInt8*), HeadAdaptive::ORDER_BYTES)
        raw_ids.copy_from(order_bytes)
        packed_bytes = Bytes.new(packed.contents.as(UInt8*), total_bytes.to_i)
        q6_target = packed_bytes[0, q6_bytes.to_i]
        source = @base + source_offset
        packed_rows = 0
        while packed_rows < prefix
          first_id = ids[packed_rows].to_i32
          run = 1
          while packed_rows + run < prefix && ids[packed_rows + run].to_i32 == first_id + run
            run += 1
          end
          byte_start = packed_rows * HeadAdaptive::Q6_ROW_BYTES
          byte_count = run * HeadAdaptive::Q6_ROW_BYTES
          q6_target[byte_start, byte_count].copy_from(Bytes.new(source + first_id.to_i64 * HeadAdaptive::Q6_ROW_BYTES, byte_count))
          packed_rows += run
        end

        q4_target = packed_bytes[q6_bytes.to_i, q4_bytes.to_i]
        q4_hash = Digest::SHA256.new
        next_selected = prefix
        File.open(q4_path, "rb") do |file|
          raise "Invalid adaptive head Q4_K extent" unless file.size == HeadAdaptive::ROWS * HeadAdaptive::Q4_ROW_BYTES
          first_row = 0
          batch_rows = 256
          scratch = Bytes.new(batch_rows * HeadAdaptive::Q4_ROW_BYTES)
          while first_row < HeadAdaptive::ROWS
            count = Math.min(batch_rows, HeadAdaptive::ROWS - first_row)
            chunk = scratch[0, count * HeadAdaptive::Q4_ROW_BYTES]
            file.read_fully(chunk)
            q4_hash.update(chunk)
            limit = first_row + count
            while next_selected < HeadAdaptive::ROWS && ids[next_selected].to_i32 < limit
              local_row = ids[next_selected].to_i32 - first_row
              dst_offset = (next_selected - prefix) * HeadAdaptive::Q4_ROW_BYTES
              src_offset = local_row * HeadAdaptive::Q4_ROW_BYTES
              q4_target[dst_offset, HeadAdaptive::Q4_ROW_BYTES].copy_from(chunk[src_offset, HeadAdaptive::Q4_ROW_BYTES])
              next_selected += 1
            end
            first_row = limit
          end
          raise "Trailing adaptive head Q4_K bytes" if file.read_byte
        end
        raise "Incomplete adaptive head Q4_K selection" unless next_selected == HeadAdaptive::ROWS
        raise "Adaptive head Q4_K digest mismatch" unless q4_hash.final.hexstring == q4_digest

        adaptive = HeadAdaptive.new(
          View.new(packed, 0_i64, q6_bytes),
          View.new(packed, q6_bytes, q4_bytes),
          View.new(ids_buffer, 0_i64, prefix.to_i64 * 4),
          View.new(ids_buffer, prefix.to_i64 * 4, suffix.to_i64 * 4),
          prefix, suffix, order_digest, q4_digest, selection_digest)
        @windows << packed
        @windows << ids_buffer
        @head_adaptive = adaptive
      rescue ex
        packed.release
        id_buffer.try(&.release)
        raise ex
      end
    end
  end

  struct Ops
    private ADAPTIVE_SOURCE = "#define DORY2_ADAPTIVE_HEAD 1\n" + GDP_MV

    def project(name : String, input : View, output : View) : Nil
      trial = @weights.head_adaptive
      return previous_def unless trial && name == "output.weight" && !@strict_prefill && !@decode_rows

      native = @weights[name]
      unless input.size == HeadAdaptive::WIDTH * 4 && output.size == HeadAdaptive::ROWS * 4 &&
             input.offset % 16 == 0 && output.offset % 4 == 0 && input.buffer != output.buffer &&
             output.buffer != native.buffer && output.buffer != trial.q6_weight.buffer &&
             output.buffer != trial.q4_weight.buffer && output.buffer != trial.q6_ids.buffer &&
             input.buffer != trial.q6_weight.buffer && input.buffer != trial.q6_ids.buffer
        raise ArgumentError.new("Invalid adaptive Dory2 head buffers")
      end

      project_head_segment(trial.q6_weight, trial.q6_ids, input, output, trial.prefix,
        "dory2_head_q6_k_indexed", {trial.prefix // 2, 1, 1})
      project_head_segment(trial.q4_weight, trial.q4_ids, input, output, trial.suffix,
        "dory2_head_q4_k_indexed", {1, trial.suffix // 4, 1})
      @weights.count_head_adaptive
    end

    private def project_head_segment(weight : View, ids : View, input : View, output : View,
                                     rows : Int32, pipeline : String,
                                     grid : Tuple(Int32, Int32, Int32)) : Nil
      set_simd_pipeline(pipeline, ADAPTIVE_SOURCE, 64)
      weight.bind(@encoder, 0)
      input.bind(@encoder, 1)
      output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(HeadAdaptive::WIDTH.to_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      @encoder.set_value(1_u32, 5)
      ids.bind(@encoder, 6)
      @encoder.dispatch_threadgroups(grid, {64, 1, 1})
    end
  end
end
