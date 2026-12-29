module ML::Dory2::Metal
  struct Ops
    # Add an unmodulated sparse Q6_K FFN down projection directly to hidden.
    # The ordinary projection remains available to strict and verifier rows.
    def sparse_down_add?(name : String, input : Rows, hidden : Rows) : Bool
      return false if @strict_prefill || @decode_rows
      return false unless input.count == 1 && hidden.count == 1 &&
                          input.width == 12288 && input.stride == input.width &&
                          hidden.width == 3072 && hidden.stride == hidden.width
      return false unless input.storage.offset % 16 == 0 && hidden.storage.offset % 16 == 0

      inspector = @weights.inspector
      return false unless inspector.tensors.has_key?(name)
      tensor = inspector.tensor(name)
      return false unless tensor.type.q6_k? && tensor.dims.size == 2 &&
                          tensor.dims[0] == 12288 && tensor.dims[1] == 3072

      weight = @weights[name]
      return false unless weight.size == tensor.data_bytes && weight.offset % 16 == 0
      return false if hidden.storage.buffer == weight.buffer

      sparse_down?(name, input.storage, hidden.storage, add: true)
    end
  end
end
