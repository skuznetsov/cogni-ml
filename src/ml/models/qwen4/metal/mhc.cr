require "./expert_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Encode-only Qwen4 mHC transforms. All activations and workspace remain
    # in caller-owned Metal views and all operations append to the caller encoder.
    class Mhc
      alias View = ExpertProjection::View

      private KERNELS = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/mhc.metal") }}
      private THREADS = 256
      private MAX_STREAMS = 4

      @width : Int32
      @count : Int32
      @rank : Int32
      @epsilon : Float32

      def initialize(@width : Int32, @count : Int32, @rank : Int32, @epsilon : Float32)
        unless @width > 0 && @count.in?(1..MAX_STREAMS) && @rank > 0 &&
               @width <= Int32::MAX // @count && @rank <= Int32::MAX - @count
          raise ArgumentError.new("Invalid Qwen4 mHC dimensions")
        end
        unless @epsilon.finite? && @epsilon > 0.0_f32
          raise ArgumentError.new("Qwen4 mHC epsilon must be finite and positive")
        end
      end

      # FP32 normalized streams, merged down/injection projection, and up gates.
      # The extra injection rows are reserved even when merged=false so callers
      # can size one stable workspace for both supported variants.
      def workspace_bytes : Int64
        stream_bytes + projection_bytes(true) + stream_bytes
      end

      # Encode RMS normalization, down projection, SiLU, up projection, gated
      # stream reduction, and injection extraction. `weights` is already bound
      # to this encoder; its project calls append GEMVs to the same command stream.
      def encode_pre(
        encoder : ML::Metal::ComputeEncoder,
        weights,
        name : String,
        streams : View,
        mixed : View,
        inject : View,
        workspace : View,
        *,
        merged : Bool = true,
      ) : Nil
        streams_bytes = stream_bytes
        mixed_bytes = vector_bytes(@width)
        inject_bytes = vector_bytes(@count)
        normalized_bytes = streams_bytes
        projected_bytes = projection_bytes(merged)
        gates_bytes = streams_bytes
        required_workspace = workspace_bytes

        streams.validate!(streams_bytes, "mHC streams")
        mixed.validate!(mixed_bytes, "mHC mixed output")
        inject.validate!(inject_bytes, "mHC injection output")
        workspace.validate!(required_workspace, "mHC workspace")
        gamma = weights.vector("#{name}_norm.weight")
        gamma.validate!(streams_bytes, "mHC norm weights")

        reject_overlap!(workspace, required_workspace, streams, streams_bytes, "mHC workspace and streams must be disjoint")
        reject_overlap!(workspace, required_workspace, mixed, mixed_bytes, "mHC workspace and mixed output must be disjoint")
        reject_overlap!(workspace, required_workspace, inject, inject_bytes, "mHC workspace and injection output must be disjoint")
        reject_overlap!(workspace, required_workspace, gamma, streams_bytes, "mHC workspace and norm weights must be disjoint")
        reject_overlap!(mixed, mixed_bytes, streams, streams_bytes, "mHC mixed output and streams must be disjoint")
        reject_overlap!(mixed, mixed_bytes, gamma, streams_bytes, "mHC mixed output and norm weights must be disjoint")
        reject_overlap!(inject, inject_bytes, streams, streams_bytes, "mHC injection output and streams must be disjoint")
        reject_overlap!(inject, inject_bytes, gamma, streams_bytes, "mHC injection output and norm weights must be disjoint")
        reject_overlap!(mixed, mixed_bytes, inject, inject_bytes, "mHC mixed and injection outputs must be disjoint")

        normalized = View.new(workspace.buffer, workspace.offset)
        projected = View.new(workspace.buffer, workspace.offset + normalized_bytes)
        gates = View.new(workspace.buffer, workspace.offset + normalized_bytes + projection_bytes(true))
        normalized.validate!(normalized_bytes, "mHC normalized workspace")
        projected.validate!(projected_bytes, "mHC projection workspace")
        gates.validate!(gates_bytes, "mHC gate workspace")

        encode_normalize(encoder, streams, gamma, normalized)
        down_suffix = merged ? "#{name}_down_inject.weight" : "#{name}_down.weight"
        down_outputs = merged ? @rank + @count : @rank
        weights.project(down_suffix, normalized, projected, @count * @width, down_outputs)
        encode_prepare_down(encoder, projected, inject, merged)
        weights.project("#{name}_up.weight", projected, gates, @rank, @count * @width)
        encode_mix(encoder, normalized, gates, mixed)
      end

      # Scatter the block result into every residual stream. Exact in-place
      # streams/output aliasing is safe; partial overlap and read aliasing are not.
      def encode_combine(
        encoder : ML::Metal::ComputeEncoder,
        streams : View,
        block : View,
        inject : View,
        output : View,
      ) : Nil
        streams_bytes = stream_bytes
        block_bytes = vector_bytes(@width)
        inject_bytes = vector_bytes(@count)
        streams.validate!(streams_bytes, "mHC residual streams")
        block.validate!(block_bytes, "mHC block output")
        inject.validate!(inject_bytes, "mHC injection")
        output.validate!(streams_bytes, "mHC residual output")

        if output.overlaps?(streams_bytes, streams, streams_bytes) &&
           !(output.buffer == streams.buffer && output.offset == streams.offset)
          raise ArgumentError.new("Qwen4 mHC residual output may only alias streams exactly")
        end
        reject_overlap!(output, streams_bytes, block, block_bytes, "mHC residual output and block output must be disjoint")
        reject_overlap!(output, streams_bytes, inject, inject_bytes, "mHC residual output and injection must be disjoint")

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_combine", KERNELS))
        encoder.set_buffer(streams.buffer, 0, offset: streams.offset)
        encoder.set_buffer(block.buffer, 1, offset: block.offset)
        encoder.set_buffer(inject.buffer, 2, offset: inject.offset)
        encoder.set_buffer(output.buffer, 3, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(@width.to_u32, 4)
        encoder.set_value(@count.to_u32, 5)
        encoder.dispatch_1d(@width * @count)
      end

      private def encode_normalize(encoder, streams, gamma, output) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_normalize", KERNELS)
        unless pipeline.max_total_threads_per_threadgroup >= THREADS
          raise "Unsupported Metal threadgroup size for Qwen4 mHC RMSNorm"
        end
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(streams.buffer, 0, offset: streams.offset)
        encoder.set_buffer(gamma.buffer, 1, offset: gamma.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(@width.to_u32, 3)
        encoder.set_value(@count.to_u32, 4)
        encoder.set_value(@epsilon, 5)
        encoder.dispatch_threadgroups({1, @count, 1}, {THREADS, 1, 1})
      end

      private def encode_prepare_down(encoder, projected, inject, merged) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_prepare_down", KERNELS))
        encoder.set_buffer(projected.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: projected.offset)
        encoder.set_buffer(inject.buffer, 1, ML::Metal::BufferAccess::Write, offset: inject.offset)
        encoder.set_value(@rank.to_u32, 2)
        encoder.set_value(@count.to_u32, 3)
        encoder.set_value(merged ? 1_u32 : 0_u32, 4)
        encoder.dispatch_1d(Math.max(@rank, @count))
      end

      private def encode_mix(encoder, normalized, gates, mixed) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_mix", KERNELS))
        encoder.set_buffer(normalized.buffer, 0, offset: normalized.offset)
        encoder.set_buffer(gates.buffer, 1, offset: gates.offset)
        encoder.set_buffer(mixed.buffer, 2, ML::Metal::BufferAccess::Write, offset: mixed.offset)
        encoder.set_value(@width.to_u32, 3)
        encoder.set_value(@count.to_u32, 4)
        encoder.dispatch_1d(@width)
      end

      private def reject_overlap!(target, target_bytes, other, other_bytes, message) : Nil
        raise ArgumentError.new(message) if target.overlaps?(target_bytes, other, other_bytes)
      end

      private def stream_bytes : Int64
        @width.to_i64 * @count * sizeof(Float32)
      end

      private def vector_bytes(elements : Int32) : Int64
        elements.to_i64 * sizeof(Float32)
      end

      private def projection_bytes(merged : Bool) : Int64
        vector_bytes(merged ? @rank + @count : @rank)
      end
    end
  end
{% end %}
