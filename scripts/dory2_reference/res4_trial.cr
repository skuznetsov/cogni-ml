require "./down_trial"

module ML::Dory2::Metal
  class Weights
    private Q4_BYTES   = 21_233_664
    private RES4_BYTES =  1_179_872
    @trial = {} of String => Tuple(View, View?)
    @table : View?

    def install_trial(path : String, corrected : Bool) : Nil
      digest = trial_digest
      if corrected
        buf = ML::MetalBuffer.new(12288_i64 * 4)
        @windows << buf
        @table = View.new(buf)
      end
      each_trial_layer do |id, name|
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
        end
      end
    end

    def table : View
      @table.not_nil!
    end
  end

  struct Ops
    private TRIAL = Q4_MV + "\n" + {{ read_file("#{__DIR__}/res4_trial.metal") }}

    # One shared scratch table is safe only with ordered encoder barriers.
    private def project_trial(pair, input : Rows, output : Rows) : Nil
      weight, blob = pair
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
