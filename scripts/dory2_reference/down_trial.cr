# Standalone diagnostic only. No loader or dispatch changes in the runtime.
require "../../src/ml/models/dory2/metal/queued"
require "../../src/ml/metal/process_lease"
require "./activation_quant"
require "digest/sha256"

module ML::Dory2::Metal
  # Only diagnostic binaries import these hooks. Both formats replace the
  # same physical layers and must hit every logical visit, including prefill.
  class Weights
    getter counts = {} of String => Int64

    private def trial_digest : Bytes
      raise "wrong base" unless @inspector.quantized? && @sessions == 0 && @counts.empty?
      hash = Digest::SHA256.new
      size = @inspector.gguf.file_info.size
      offset = 0_i64
      while offset < size
        length = Math.min(size - offset, 1_i64 << 26).to_i32
        hash.update(Bytes.new(@base + offset, length))
        offset += length
      end
      hash.final
    end

    private def each_trial_layer(&)
      Inspector::Q6_K_FFN_DOWN.each do |id|
        name = "blk.#{id}.ffn_down.weight"
        target = @inspector.tensor(name)
        raise "expected Q6_K" unless target.type.q6_k? && target.dims == [12288_i64, 3072_i64]
        yield id, name
        @counts[name] = 0_i64
      end
    end

    def trial?(name : String)
      @trial[name]?
    end

    # The selected down projections exclude the terminal MLP.
    def check_visits!(n : Int32, _prompt_rows : Int32)
      return if @counts.empty?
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
    # A sparse or fused down would bypass the substituted weights.
    def ffn_down_residual?(name : String, input : Rows, hidden : Rows, gate : View) : Bool
      return false if @weights.trial?(name)
      previous_def
    end

    # Measure dense GEMV for each row, even during prompt ingestion.
    def project(name : String, input : Rows, output : Rows) : Nil
      pair = @weights.trial?(name)
      return previous_def unless pair
      raise "trial shape" unless input.count == output.count && input.width == 12288 && input.stride == 12288 &&
                                 output.width == 3072 && output.stride == 3072 && input.storage.offset % 16 == 0
      @weights.counts[name] += input.count
      project_trial(pair, input, output)
    end
  end
end
