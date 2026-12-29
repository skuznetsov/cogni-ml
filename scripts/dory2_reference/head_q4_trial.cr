# Opt-in research overlay for a single greedy vocabulary projection. The
# GGUF, its inspector and the strict, verifier and draft paths stay intact.
module ML::Dory2::Metal
  record HeadQ4, suffix : View, prefix : Int32, digest : String do
    ROWS = 131072
    Q6   =   2520
    Q4   =   1728

    def bytes : Int64
      prefix.to_i64 * Q6 + suffix.size
    end
  end

  class Weights
    getter head_q4 : HeadQ4?
    @head_q4_calls = 0

    def count_head_q4 : Nil
      @head_q4_calls += 1
    end

    def check_visits!(n : Int32, prompt_rows : Int32) : Nil
      previous_def
      return unless trial = @head_q4
      # One projection produces the first token, then one per decode step.
      expected = 1 + n - prompt_rows
      raise "Q4 head visit count #{@head_q4_calls} vs #{expected}" unless @head_q4_calls == expected
      STDERR.puts "head_q4=#{trial.digest} prefix=#{trial.prefix} calls=#{@head_q4_calls} bytes=#{trial.bytes}"
      @head_q4_calls = 0
    end

    # The enclosing Six installer has already hashed the mapped native GGUF.
    # Hash the entire Q4 artifact, but keep only the suffix on the device.
    private def install_head_q4!(manifest : Dory2Reference::G32::Manifest, dir : String, prefix : Int32) : Nil
      unless prefix.in?(0...HeadQ4::ROWS) && prefix % 4 == 0
        raise ArgumentError.new("Expected a Q6 prefix aligned to four rows and a nonempty Q4 suffix")
      end
      native = @inspector.tensor("output.weight")
      unless native.type.q6_k? && native.dims == [3072_i64, HeadQ4::ROWS.to_i64] &&
             self["output.weight"].size == HeadQ4::ROWS * HeadQ4::Q6 && self["output.weight"].offset % 16 == 0
        raise ArgumentError.new("Unexpected native Dory2 output head")
      end
      data = JSON.parse(File.read(File.join(dir, "output.json")))
      digest = head_q4_manifest!(data, manifest)
      size = (HeadQ4::ROWS - prefix).to_i64 * HeadQ4::Q4
      device = ML::Metal::Device.instance
      if size > Math.min(WeightPlatform.gs_max_buffer_length, device.recommended_working_set_size - device.current_allocated_size)
        raise IO::Error.new("Insufficient Metal working set for Q4 head")
      end
      buffer = ML::MetalBuffer.new(size)
      begin
        hash = Digest::SHA256.new
        File.open(File.join(dir, "output.q4k")) do |file|
          raise IO::Error.new("Invalid Q4 head extent") unless file.size == HeadQ4::ROWS * HeadQ4::Q4
          remaining = prefix * HeadQ4::Q4
          scratch = Bytes.new(1 << 20)
          while remaining > 0
            chunk = scratch[0, Math.min(remaining, scratch.size)]
            file.read_fully(chunk)
            hash.update(chunk)
            remaining -= chunk.size
          end
          bytes = Bytes.new(buffer.contents.as(UInt8*), size.to_i)
          file.read_fully(bytes)
          raise IO::Error.new("Trailing Q4 head bytes") if file.read_byte
          hash.update(bytes)
        end
        raise IO::Error.new("Q4 head digest mismatch") unless hash.final.hexstring == digest
        @windows << buffer
      rescue ex
        buffer.release
        raise ex
      end
      @head_q4 = HeadQ4.new(View.new(buffer), prefix, digest)
    end

    private def head_q4_manifest!(data, manifest) : String
      tensor = data["tensor"]
      unless data["schema"].as_s == "dory2-output-head-q4k" && data["version"].as_i == 1 &&
             tensor["name"].as_s == "output.weight" && tensor["type"].as_s == "Q4_K" &&
             tensor["shape"].as_a.map(&.as_i) == [HeadQ4::ROWS, 3072] && tensor["row_bytes"].as_i == HeadQ4::Q4 &&
             tensor["bytes"].as_i == HeadQ4::ROWS * HeadQ4::Q4
        raise "Unexpected Q4 head manifest"
      end
      unless data["source_gguf"]["sha256"].as_s == manifest.model && data["native_q6_gguf"]["sha256"].as_s == manifest.base
        raise "Q4 head checkpoint mismatch"
      end
      Dory2Reference::G32::Manifest.hash!(tensor["sha256"])
    end
  end

  struct Ops
    def project(name : String, input : View, output : View) : Nil
      trial = @weights.head_q4
      return previous_def unless trial && name == "output.weight" && !@strict_prefill && !@decode_rows
      native = @weights[name]
      unless input.size == 3072 * 4 && output.size == HeadQ4::ROWS * 4 && input.offset % 16 == 0 &&
             output.offset % 4 == 0 && output.buffer != input.buffer && output.buffer != native.buffer &&
             output.buffer != trial.suffix.buffer
        raise ArgumentError.new("Invalid Dory2 head trial buffers")
      end
      prefix = trial.prefix
      if prefix > 0
        set_simd_pipeline(DecodeUnpack::Q6_MV, Q6_DECODE_MV, 64)
        head_segment(native, input, output.slice(0, prefix), prefix)
        @encoder.dispatch_threadgroups({prefix // 2, 1, 1}, {64, 1, 1})
      end
      rows = HeadQ4::ROWS - prefix
      set_simd_pipeline("dory2_mv_q4_k_decode", GDP_MV, 64)
      head_segment(trial.suffix, input, output.slice(prefix, rows), rows)
      @encoder.dispatch_threadgroups({1, rows // 4, 1}, {64, 1, 1})
      @weights.count_head_q4
    end

    private def head_segment(weight : View, input : View, output : View, rows : Int32) : Nil
      weight.bind(@encoder, 0)
      input.bind(@encoder, 1)
      output.bind(@encoder, 2, ML::Metal::BufferAccess::Write)
      @encoder.set_value(3072_u32, 3)
      @encoder.set_value(rows.to_u32, 4)
      @encoder.set_value(1_u32, 5)
    end
  end
end
