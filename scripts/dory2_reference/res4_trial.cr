# Standalone diagnostic only. No loader or dispatch changes in the runtime.
require "../../src/ml/models/dory2/metal/queued"
require "../../src/ml/metal/process_lease"
require "./activation_quant"
require "digest/sha256"

module ML::Dory2::Metal
  # Load every candidate, including rejected layers, for forced comparisons.
  # The original native GGUF stays resident throughout the diagnostic.
  class Weights
    private Q4_BYTES   = 21_233_664
    private RES4_BYTES =  1_179_872
    @trial = {} of String => Tuple(View, View?)
    @table : View?
    getter counts = {} of String => Int64

    def install_trial(path : String, corrected : Bool) : Nil
      raise "wrong base" unless @inspector.quantized? && @sessions == 0 && @trial.empty?
      hash = Digest::SHA256.new
      size = @inspector.gguf.file_info.size
      offset = 0_i64
      while offset < size
        length = Math.min(size - offset, 1_i64 << 26).to_i32
        hash.update(Bytes.new(@base + offset, length))
        offset += length
      end
      digest = hash.final
      if corrected
        buf = ML::MetalBuffer.new(12288_i64 * 4)
        @windows << buf
        @table = View.new(buf)
      end
      Inspector::Q6_K_FFN_DOWN.each do |id|
        name = "blk.#{id}.ffn_down.weight"
        target = @inspector.tensor(name)
        raise "expected Q6_K" unless target.type.q6_k? && target.dims == [12288_i64, 3072_i64]
        File.open(File.join(path, "#{id}.q4r")) do |f|
          header = Bytes.new(76)
          f.read_fully(header)
          raise "trial mismatch" unless header[0, 8] == "DORYQ4R1".to_slice && header[8, 32] == digest &&
                                        IO::ByteFormat::LittleEndian.decode(Int32, header[40, 4]) == id && f.size == 76 + Q4_BYTES + RES4_BYTES
          buffer = ML::MetalBuffer.new(Q4_BYTES.to_i64)
          @windows << buffer
          raw = Bytes.new(buffer.contents.as(UInt8*), Q4_BYTES)
          f.read_fully(raw)
          blob = Bytes.new(RES4_BYTES)
          f.read_fully(blob)
          raise "bad digest" unless Digest::SHA256.new.update(header[8, 36]).update(raw).update(blob).final == header[44, 32]
          raise "reserved selector" if blob[224..].any? { |b| (b & 15) == 15 || b >= 240 }
          112.times do |i|
            h = IO::ByteFormat::LittleEndian.decode(UInt16, blob[i*2, 2])
            raise "bad table" if (h & 0x7c00) == 0x7c00
          end
          (Q4_BYTES // 144).times do |i|
            raise "bad Q4_K scale" if (raw[144*i + 1] & 0x7c) == 0x7c || (raw[144*i + 3] & 0x7c) == 0x7c
          end
          residual = nil.as(View?)
          if corrected
            extra = ML::MetalBuffer.new(blob.size.to_i64)
            @windows << extra
            Bytes.new(extra.contents.as(UInt8*), blob.size).copy_from(blob)
            residual = View.new(extra)
          end
          @trial[name] = {View.new(buffer), residual}
          @counts[name] = 0_i64
        end
      end
    end

    def trial?(name : String)
      @trial[name]?
    end

    def table : View
      @table.not_nil!
    end

    def check_visits!(n : Int32)
      return if @trial.empty?
      visits = @inspector.config.layout(2, CacheMode::PerLoop).layers.select(&.kind.mlp?)
      actual = 0_i64
      @counts.each do |name, count|
        expected = visits.count { |l| "blk.#{l.physical}.ffn_down.weight" == name } * n
        raise "dispatch count #{name}: #{count} vs #{expected}" unless count == expected
        actual += count
        @counts[name] = 0_i64
      end
      raise "missing projection" unless actual == 26_i64*n
    end
  end

  struct Ops
    private TRIAL = Q4_MV + "\n" + {{ read_file("#{__DIR__}/res4_trial.metal") }}

    # A sparse or fused down would bypass the substituted weights.
    def ffn_down_residual?(name : String, input : Rows, hidden : Rows, gate : View) : Bool
      return false if @weights.trial?(name)
      previous_def
    end

    # Measure dense GEMV for each row, even during prompt ingestion.
    # One shared scratch table is safe only with ordered encoder barriers.
    def project(name : String, input : Rows, output : Rows) : Nil
      pair = @weights.trial?(name)
      return previous_def unless pair
      weight, blob = pair
      raise "trial shape" unless input.count == output.count && input.width == 12288 && input.stride == 12288 &&
                                 output.width == 3072 && output.stride == 3072 && input.storage.offset % 16 == 0
      @weights.counts[name] += input.count
      input.count.times do |i|
        if blob
          set_simd_pipeline("res4_prepare", TRIAL, 64)
          input[i].bind(@encoder, 1)
          blob.bind(@encoder, 6)
          @weights.table.bind(@encoder, 7, ML::Metal::BufferAccess::Write)
          @encoder.dispatch_threadgroups({96, 1, 1}, {64, 1, 1})
          @encoder.memory_barrier
          set_simd_pipeline("res4_corrected", TRIAL, 64)
          blob.bind(@encoder, 6)
          @weights.table.bind(@encoder, 7)
        else
          set_simd_pipeline("dory2_mv_q4_k_decode", GDP_MV, 64)
        end
        weight.bind(@encoder, 0)
        input[i].bind(@encoder, 1)
        output[i].bind(@encoder, 2, ML::Metal::BufferAccess::Write)
        @encoder.set_value(12288_u32, 3)
        @encoder.set_value(3072_u32, 4)
        @encoder.set_value(1_u32, 5)
        @encoder.dispatch_threadgroups({1, 768, 1}, {64, 1, 1})
        @encoder.memory_barrier if blob
      end
    end
  end
end
