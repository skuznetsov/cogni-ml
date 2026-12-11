require "../../../metal/dispatch"

module ML::Ideogram46::Metal
  # Fused BF16 block-0 attention projections. The checkpoint stores three
  # independent row-major [out, in] tensors; the output is token-major
  # [Q, K, V], matching the upstream fused linear's row order.
  module BF16Projection
    QKV_WEIGHT_NAMES = {
      "layers.0.attention.to_q.weight",
      "layers.0.attention.to_k.weight",
      "layers.0.attention.to_v.weight",
    }
    TILE = 32

    record View, buffer : ML::MetalBuffer, offset : Int64 = 0_i64, length : Int64? = nil do
      def validate!(bytes : Int64, label : String) : Nil
        unless buffer.valid? && offset >= 0 && offset % 2 == 0 &&
               bytes >= 0 && offset <= buffer.size && bytes <= buffer.size - offset &&
               (!length || (length.not_nil! >= 0 && bytes <= length.not_nil! &&
               length.not_nil! <= buffer.size - offset))
          raise ArgumentError.new("Invalid Ideogram BF16 #{label} view")
        end
      end

      # Metal binding offsets must be four-byte aligned. BF16 tensor starts
      # may be aligned to only two bytes, so the kernel receives a halfword
      # prefix relative to this aligned binding point.
      def binding_offset : Int64
        offset & ~3_i64
      end

      def binding_prefix_elements : Int64
        (offset - binding_offset) // 2_i64
      end

      def binding_bytes(bytes : Int64) : Int64
        bytes + offset - binding_offset
      end

      # Both ranges must have passed validate! before checking aliasing.
      def overlaps?(bytes : Int64, other : View, other_bytes : Int64) : Bool
        buffer == other.buffer && offset < other.offset + other_bytes &&
          other.offset < offset + bytes
      end
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/bf16_projection.metal") }}
      private KERNEL = "ideogram46_bf16_qkv_projection"

      def self.available? : Bool
        true
      end

      # Inputs and split weights are raw BF16 bytes. Output is raw BF16 bytes
      # in [token, Q, K, V] order. Views may point into small no-copy mmap
      # windows; no checkpoint shard or expanded weight matrix is staged.
      def self.encode(encoder : ML::Metal::ComputeEncoder,
                      q_weights : View, k_weights : View, v_weights : View,
                      input : View, output : View,
                      in_dim : Int32, out_dim : Int32, tokens : Int32) : Bool
        return false unless in_dim > 0 && in_dim % TILE == 0 && out_dim > 0 && tokens > 0

        weight_bytes = matrix_bytes(out_dim, in_dim, 2)
        input_bytes = matrix_bytes(tokens, in_dim, 2)
        output_bytes = matrix_bytes(tokens, out_dim, 6)
        q_weights.validate!(weight_bytes, "Q weights")
        k_weights.validate!(weight_bytes, "K weights")
        v_weights.validate!(weight_bytes, "V weights")
        input.validate!(input_bytes, "input")
        output.validate!(output_bytes, "output")
        if output.overlaps?(output_bytes, q_weights, weight_bytes) ||
           output.overlaps?(output_bytes, k_weights, weight_bytes) ||
           output.overlaps?(output_bytes, v_weights, weight_bytes) ||
           output.overlaps?(output_bytes, input, input_bytes)
          raise ArgumentError.new("Ideogram BF16 QKV output must not overlap a read view")
        end

        {
          {q_weights, weight_bytes}, {k_weights, weight_bytes},
          {v_weights, weight_bytes}, {input, input_bytes}, {output, output_bytes},
        }.each do |view, bytes|
          prefix = view.binding_prefix_elements
          raise ArgumentError.new("Ideogram BF16 view offset exceeds kernel bounds") if prefix > UInt32::MAX
          bound_bytes = view.binding_bytes(bytes)
          raise ArgumentError.new("Ideogram BF16 binding exceeds buffer bounds") if
            bound_bytes > view.buffer.size - view.binding_offset
        end

        pipeline = ML::Metal::PipelineCache.get_or_compile(KERNEL, SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(q_weights.buffer, 0, offset: q_weights.binding_offset,
          length: q_weights.binding_bytes(weight_bytes))
        encoder.set_buffer(k_weights.buffer, 1, offset: k_weights.binding_offset,
          length: k_weights.binding_bytes(weight_bytes))
        encoder.set_buffer(v_weights.buffer, 2, offset: v_weights.binding_offset,
          length: v_weights.binding_bytes(weight_bytes))
        encoder.set_buffer(input.buffer, 3, offset: input.binding_offset,
          length: input.binding_bytes(input_bytes))
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write,
          offset: output.binding_offset, length: output.binding_bytes(output_bytes))
        encoder.set_value(in_dim.to_u32, 5)
        encoder.set_value(out_dim.to_u32, 6)
        encoder.set_value(tokens.to_u32, 7)
        encoder.set_value(q_weights.binding_prefix_elements.to_u32, 8)
        encoder.set_value(k_weights.binding_prefix_elements.to_u32, 9)
        encoder.set_value(v_weights.binding_prefix_elements.to_u32, 10)
        encoder.set_value(input.binding_prefix_elements.to_u32, 11)
        encoder.set_value(output.binding_prefix_elements.to_u32, 12)
        encoder.dispatch_threadgroups(
          {(out_dim - 1) // TILE + 1, (tokens - 1) // TILE + 1, 3},
          {128, 1, 1}
        )
        true
      end

      private def self.matrix_bytes(rows : Int32, columns : Int32, multiplier : Int32) : Int64
        elements = rows.to_i64 * columns
        if elements > Int64::MAX // multiplier
          raise ArgumentError.new("Ideogram BF16 projection size exceeds Int64")
        end
        elements * multiplier
      end
    {% else %}
      def self.available? : Bool
        false
      end

      def self.encode(encoder : ML::Metal::ComputeEncoder,
                      q_weights : View, k_weights : View, v_weights : View,
                      input : View, output : View,
                      in_dim : Int32, out_dim : Int32, tokens : Int32) : Bool
        false
      end
    {% end %}
  end
end
