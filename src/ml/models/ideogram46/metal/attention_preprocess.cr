require "../../../metal/dispatch"
require "./bf16_projection"

module ML::Ideogram46::Metal
  # Converts one token-major BF16 QKV projection into the FP32 head tensors
  # consumed by ML::Video::MetalOps.attention, applying the official Q/K path.
  module AttentionPreprocess
    alias BF16View = BF16Projection::View

    HEADS          =  18
    HEAD_DIM       = 256
    HIDDEN         = HEADS * HEAD_DIM
    QKV_WIDTH      = 3 * HIDDEN
    EPSILON        =      1.0e-5_f32
    ROPE_THETA     = 5_000_000.0_f32
    MROPE_SECTIONS = {24, 20, 20}
    THREADS        = HEAD_DIM

    record F32View, buffer : ML::MetalBuffer, offset : Int64 = 0_i64, length : Int64? = nil do
      def validate!(bytes : Int64, label : String) : Nil
        unless buffer.valid? && offset >= 0 && offset % sizeof(Float32) == 0 &&
               bytes >= 0 && offset <= buffer.size && bytes <= buffer.size - offset &&
               (!length || (length.not_nil! >= 0 && bytes <= length.not_nil! &&
               length.not_nil! <= buffer.size - offset))
          raise ArgumentError.new("Invalid Ideogram F32 #{label} view")
        end
      end
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/attention_preprocess.metal") }}
      private KERNEL = "ideogram46_attention_preprocess_bf16"

      def self.available? : Bool
        true
      end

      # qkv contains [tokens, Q/K/V, heads, head_dim] BF16 words. Position IDs
      # contain [tokens, t/h/w] Int32 values. Outputs are separate contiguous
      # [tokens, heads, head_dim] Float32 tensors for the unmasked SDPA path.
      # This kernel is block-local; attention masking and softmax stay downstream.
      def self.encode(encoder : ML::Metal::ComputeEncoder,
                      qkv : BF16View, q_norm : BF16View, k_norm : BF16View,
                      position_ids : ML::MetalBuffer,
                      q_out : F32View, k_out : F32View, v_out : F32View,
                      tokens : Int32, position_offset : Int64 = 0_i64) : Bool
        return false unless tokens > 0

        qkv_bytes = tokens.to_i64 * QKV_WIDTH * sizeof(UInt16)
        norm_bytes = HEAD_DIM.to_i64 * sizeof(UInt16)
        position_bytes = tokens.to_i64 * 3 * sizeof(Int32)
        output_bytes = tokens.to_i64 * HIDDEN * sizeof(Float32)

        qkv.validate!(qkv_bytes, "QKV input")
        q_norm.validate!(norm_bytes, "Q norm weight")
        k_norm.validate!(norm_bytes, "K norm weight")
        unless position_ids.valid? && position_offset >= 0 && position_offset % sizeof(Int32) == 0 &&
               position_offset <= position_ids.size && position_bytes <= position_ids.size - position_offset
          raise ArgumentError.new("Invalid Ideogram MRoPE position IDs")
        end
        q_out.validate!(output_bytes, "Q output")
        k_out.validate!(output_bytes, "K output")
        v_out.validate!(output_bytes, "V output")

        reject_output_aliases!(q_out, k_out, v_out, output_bytes,
          qkv, qkv_bytes, q_norm, norm_bytes, k_norm, position_ids, position_offset, position_bytes)
        validate_bf16_binding!(qkv, qkv_bytes)
        validate_bf16_binding!(q_norm, norm_bytes)
        validate_bf16_binding!(k_norm, norm_bytes)

        pipeline = ML::Metal::PipelineCache.get_or_compile(KERNEL, SOURCE)
        unless pipeline.thread_execution_width == 32 &&
               pipeline.max_total_threads_per_threadgroup >= THREADS
          raise "Unsupported Ideogram attention preprocessing threadgroup layout"
        end

        encoder.set_pipeline(pipeline)
        encoder.set_buffer(qkv.buffer, 0, offset: qkv.binding_offset,
          length: qkv.binding_bytes(qkv_bytes))
        encoder.set_buffer(q_norm.buffer, 1, offset: q_norm.binding_offset,
          length: q_norm.binding_bytes(norm_bytes))
        encoder.set_buffer(k_norm.buffer, 2, offset: k_norm.binding_offset,
          length: k_norm.binding_bytes(norm_bytes))
        encoder.set_buffer(position_ids, 3, offset: position_offset, length: position_bytes)
        encoder.set_buffer(q_out.buffer, 4, ML::Metal::BufferAccess::Write,
          offset: q_out.offset, length: output_bytes)
        encoder.set_buffer(k_out.buffer, 5, ML::Metal::BufferAccess::Write,
          offset: k_out.offset, length: output_bytes)
        encoder.set_buffer(v_out.buffer, 6, ML::Metal::BufferAccess::Write,
          offset: v_out.offset, length: output_bytes)
        encoder.set_value(tokens.to_u32, 7)
        encoder.set_value(qkv.binding_prefix_elements.to_u32, 8)
        encoder.set_value(q_norm.binding_prefix_elements.to_u32, 9)
        encoder.set_value(k_norm.binding_prefix_elements.to_u32, 10)
        encoder.dispatch_threadgroups({tokens, HEADS, 3}, {THREADS, 1, 1})
        true
      end

      private def self.validate_bf16_binding!(view : BF16View, bytes : Int64) : Nil
        prefix = view.binding_prefix_elements
        raise ArgumentError.new("Ideogram BF16 view offset exceeds kernel bounds") if prefix > UInt32::MAX
        bound_bytes = view.binding_bytes(bytes)
        if bound_bytes > view.buffer.size - view.binding_offset
          raise ArgumentError.new("Ideogram BF16 binding exceeds buffer bounds")
        end
      end

      private def self.reject_output_aliases!(q : F32View, k : F32View, v : F32View,
                                               output_bytes : Int64,
                                               qkv : BF16View, qkv_bytes : Int64,
                                               q_norm : BF16View, norm_bytes : Int64,
                                               k_norm : BF16View,
                                               positions : ML::MetalBuffer,
                                               position_offset : Int64, position_bytes : Int64) : Nil
        outputs = {q, k, v}
        3.times do |left|
          (left + 1...3).each do |right|
            if overlaps?(outputs[left].buffer, outputs[left].offset, output_bytes,
                         outputs[right].buffer, outputs[right].offset, output_bytes)
              raise ArgumentError.new("Ideogram Q, K, and V outputs must not overlap")
            end
          end
        end

        reads = {
          {qkv.buffer, qkv.offset, qkv_bytes},
          {q_norm.buffer, q_norm.offset, norm_bytes},
          {k_norm.buffer, k_norm.offset, norm_bytes},
          {positions, position_offset, position_bytes},
        }
        outputs.each do |output|
          reads.each do |buffer, offset, bytes|
            if overlaps?(output.buffer, output.offset, output_bytes, buffer, offset, bytes)
              raise ArgumentError.new("Ideogram attention output overlaps a read view")
            end
          end
        end
      end

      private def self.overlaps?(left_buffer : ML::MetalBuffer, left_offset : Int64, left_bytes : Int64,
                                 right_buffer : ML::MetalBuffer, right_offset : Int64, right_bytes : Int64) : Bool
        left_buffer == right_buffer && left_offset < right_offset + right_bytes &&
          right_offset < left_offset + left_bytes
      end
    {% else %}
      def self.available? : Bool
        false
      end

      def self.encode(encoder : ML::Metal::ComputeEncoder,
                      qkv : BF16View, q_norm : BF16View, k_norm : BF16View,
                      position_ids : ML::MetalBuffer,
                      q_out : F32View, k_out : F32View, v_out : F32View,
                      tokens : Int32, position_offset : Int64 = 0_i64) : Bool
        false
      end
    {% end %}
  end
end
