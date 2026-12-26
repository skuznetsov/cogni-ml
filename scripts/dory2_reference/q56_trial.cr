require "./down_trial"

module ML::Dory2::Metal
  class Weights
    private BUDGETS = {"mix4" => 4, "mix12" => 12, "mix24" => 24, "mix36" => 36, "q5" => 48}
    @trial = {} of String => Tuple(View, UInt32)

    def install_trial(path : String, mode : String) : Nil
      n5 = BUDGETS[mode]
      digest = trial_digest
      size = 3072 * (n5 * 176 + (48 - n5) * 210 + 48)
      each_trial_layer do |id, name|
        File.open(File.join(path, "#{id}.#{mode}")) do |f|
          header = Bytes.new(80)
          f.read_fully(header)
          raise "trial mismatch" unless header[0, 8] == "DORYQ561".to_slice && header[8, 32] == digest &&
                                        IO::ByteFormat::LittleEndian.decode(Int32, header[40, 4]) == id &&
                                        IO::ByteFormat::LittleEndian.decode(Int32, header[44, 4]) == n5 && f.size == 80 + size
          buffer = ML::MetalBuffer.new(size.to_i64)
          @windows << buffer
          raw = Bytes.new(buffer.contents.as(UInt8*), size)
          f.read_fully(raw)
          raise "bad digest" unless Digest::SHA256.new.update(header[8, 40]).update(raw).final == header[48, 32]
          validate_streams(raw, n5)
          @trial[name] = {View.new(buffer), n5.to_u32}
        end
      end
    end

    private def validate_streams(raw : Bytes, n5 : Int32) : Nil
      (3072*n5).times do |i|
        raise "bad Q5_K scale" if (raw[i*176 + 1] & 0x7c) == 0x7c || (raw[i*176 + 3] & 0x7c) == 0x7c
      end
      offset = 3072*n5*176
      (3072*(48 - n5)).times do |i|
        raise "bad Q6_K scale" if (raw[offset + i*210 + 209] & 0x7c) == 0x7c
      end
      # IDs drive unguarded float4 gathers. Check the whole permutation as
      # well as the increasing order within each independent stream.
      ids = raw[raw.size - 3072*48, 3072*48]
      3072.times do |row|
        seen = 0_u64
        48.times do |i|
          j = row*48 + i
          id = ids[j]
          raise "invalid column id" if id >= 48 || (i > 0 && i != n5 && id <= ids[j - 1])
          seen |= 1_u64 << id
        end
        raise "duplicate column id" unless seen == (1_u64 << 48) - 1
      end
    end
  end

  struct Ops
    private TRIAL = Q6_MV + "\n" + {{ read_file("#{__DIR__}/q56_trial.metal") }}

    private def project_trial(pair, input : Rows, output : Rows) : Nil
      weight, n5 = pair
      input.count.times do |i|
        set_simd_pipeline("dory2_q56_down", TRIAL, 64)
        weight.bind(@encoder, 0)
        input[i].bind(@encoder, 1)
        output[i].bind(@encoder, 2, ML::Metal::BufferAccess::Write)
        @encoder.set_value(n5, 3)
        @encoder.dispatch_threadgroups({1536, 1, 1}, {64, 1, 1})
      end
    end
  end
end
