module ML::Dory2::Metal
  struct Ops
    # Fold a one-token Q4_K projection into the hidden residual in the same
    # threadgroup that completes each output row's native SIMD reduction.
    def producer_residual?(name : String, input : Rows, hidden : Rows, gate : View? = nil) : Bool
      return false if @strict_prefill || @decode_rows || input.count != 1 || hidden.count != 1

      ffn_down = name.ends_with?("ffn_down.weight")
      unless ffn_down || name.ends_with?("ssm_out.weight") || name.ends_with?("attn_output.weight")
        return false
      end

      tensor = @weights.inspector.tensor(name)
      return false unless tensor.type.q4_k?
      return false if ffn_down && @weights.sparse_down?(name)

      width = ffn_down ? 12288 : 3072
      weight = @weights[name]
      unless tensor.dims.size == 2 && tensor.dims[0] == width && tensor.dims[1] == 3072 &&
             input.width == width && input.stride == width && input.storage.size == width.to_i64 * 4 &&
             hidden.width == 3072 && hidden.stride == 3072 && hidden.storage.size == 3072 * 4 &&
             weight.size == tensor.data_bytes && weight.offset % 16 == 0 && input.storage.offset % 16 == 0 &&
             hidden.storage.offset % 16 == 0 && weight.buffer != input.storage.buffer &&
             weight.buffer != hidden.storage.buffer && input.storage.buffer != hidden.storage.buffer
        raise ArgumentError.new("Invalid Dory2 producer residual projection")
      end
      if gate
        unless gate.size == 3072 * 4 && gate.offset % 4 == 0 && gate.buffer != weight.buffer &&
               gate.buffer != input.storage.buffer && gate.buffer != hidden.storage.buffer
          raise ArgumentError.new("Invalid Dory2 producer residual gate")
        end
      end

      set_simd_pipeline(gate ? "dory2_mv_q4_k_residual_gate" : "dory2_mv_q4_k_residual_add", GDP_MV, 64)
      weight.bind(@encoder, 0)
      input.storage.bind(@encoder, 1)
      hidden.storage.bind(@encoder, 2, ML::Metal::BufferAccess::ReadWrite)
      (gate || hidden.storage).bind(@encoder, 3)
      @encoder.set_value(width.to_u32, 4)
      @encoder.set_value(3072_u32, 5)
      @encoder.set_value(1_u32, 6)
      @encoder.dispatch_threadgroups({1, 3072 // 4, 1}, {64, 1, 1})
      true
    end
  end
end
