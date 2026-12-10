require "./batch_projection"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Encode-only Qwen4 mHC transforms. All activations and workspace remain
    # in caller-owned Metal views and all operations append to the caller encoder.
    class Mhc
      alias View = ExpertProjection::View

      private KERNELS = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/mhc.metal") }}
      private THREADS = 256
      private MAX_STREAMS = 4
      private REGISTER_NORM_WIDTH = 2048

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
      def workspace_bytes(tokens : Int32 = 1) : Int64
        raise ArgumentError.new("Invalid Qwen4 mHC token count") if tokens < 1
        total = (stream_bytes + projection_bytes(true) + stream_bytes) * tokens
        tokens == 1 ? total : total + projection_bytes(false) * tokens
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
        encode_pre_rows(encoder, weights, name, streams, mixed, inject, workspace, 1, merged, false, false) do |suffix, input, output, in_dim, out_dim|
          weights.project(suffix, input, output, in_dim, out_dim)
        end
      end

      def encode_pre_batch(encoder : ML::Metal::ComputeEncoder, weights, name : String,
                           streams : View, mixed : View, inject : View, workspace : View,
                           tokens : Int32, *, fold_norm : Bool = false, fuse_up_mix : Bool = false) : Nil
        encode_pre_rows(encoder, weights, name, streams, mixed, inject, workspace, tokens, true, fold_norm, fuse_up_mix) do |suffix, input, output, in_dim, out_dim|
          weights.project(suffix, input, output, in_dim, out_dim, tokens)
        end
      end

      private def encode_pre_rows(encoder : ML::Metal::ComputeEncoder, weights, name : String,
                                  streams : View, mixed : View, inject : View, workspace : View,
                                  tokens : Int32, merged : Bool, fold_norm : Bool, fuse_up_mix : Bool, &) : Nil
        streams_bytes = stream_bytes * tokens
        mixed_bytes = vector_bytes(@width) * tokens
        inject_bytes = vector_bytes(@count) * tokens
        projected_bytes = projection_bytes(merged) * tokens
        required_workspace = workspace_bytes(tokens)

        streams.validate!(streams_bytes, "mHC streams")
        mixed.validate!(mixed_bytes, "mHC mixed output")
        inject.validate!(inject_bytes, "mHC injection output")
        workspace.validate!(required_workspace, "mHC workspace")
        gamma = weights.vector("#{name}_norm.weight")
        gamma.validate!(stream_bytes, "mHC norm weights")

        reject_overlap!(workspace, required_workspace, streams, streams_bytes, "mHC workspace and streams must be disjoint")
        reject_overlap!(workspace, required_workspace, mixed, mixed_bytes, "mHC workspace and mixed output must be disjoint")
        reject_overlap!(workspace, required_workspace, inject, inject_bytes, "mHC workspace and injection output must be disjoint")
        reject_overlap!(workspace, required_workspace, gamma, stream_bytes, "mHC workspace and norm weights must be disjoint")
        reject_overlap!(mixed, mixed_bytes, streams, streams_bytes, "mHC mixed output and streams must be disjoint")
        reject_overlap!(mixed, mixed_bytes, gamma, stream_bytes, "mHC mixed output and norm weights must be disjoint")
        reject_overlap!(inject, inject_bytes, streams, streams_bytes, "mHC injection output and streams must be disjoint")
        reject_overlap!(inject, inject_bytes, gamma, stream_bytes, "mHC injection output and norm weights must be disjoint")
        reject_overlap!(mixed, mixed_bytes, inject, inject_bytes, "mHC mixed and injection outputs must be disjoint")

        normalized = View.new(workspace.buffer, workspace.offset, streams_bytes)
        projected = View.new(workspace.buffer, workspace.offset + streams_bytes, projected_bytes)
        gates = View.new(workspace.buffer, workspace.offset + streams_bytes + projection_bytes(true) * tokens, streams_bytes)

        down_suffix = merged ? "#{name}_down_inject.weight" : "#{name}_down.weight"
        down_outputs = merged ? @rank + @count : @rank
        prepared = if tokens == 1
                     projected
                   else
                     View.new(workspace.buffer, gates.offset + streams_bytes, projection_bytes(false) * tokens)
                   end
        folded = fold_norm && tokens == 2 && merged &&
                 encode_down_prepared(encoder, weights, down_suffix, normalized, prepared, inject, tokens,
                   normalization: {streams, gamma, @epsilon})
        unless folded
          encode_normalize(encoder, streams, gamma, normalized, tokens)
          unless merged && encode_down_prepared(encoder, weights, down_suffix, normalized, prepared, inject, tokens)
            yield down_suffix, normalized, projected, @count * @width, down_outputs
            if tokens == 1
              encode_prepare_down(encoder, projected, inject, merged)
            else
              encode_prepare_batch(encoder, projected, inject, prepared, tokens)
            end
          end
        end
        up_suffix = "#{name}_up.weight"
        if fuse_up_mix && tokens == 2 && @width == 2048 && @rank == 256 && @count == 4
          if weights.responds_to?(:q6_mhc_up_view?) && (up = weights.q6_mhc_up_view?(up_suffix))
            return if BatchProjection.encode_mhc_up_mix(encoder, up, prepared, normalized, mixed)
          end
        end
        yield up_suffix, prepared, gates, @rank, @count * @width
        encode_mix(encoder, normalized, gates, mixed, tokens)
      end

      private def encode_down_prepared(encoder, weights, suffix, input : View, prepared : View, inject : View, tokens : Int32, *, normalization : {View, View, Float32}? = nil) : Bool
        return false unless tokens.in?(1..2) && @width == 2048 && @rank == 256 && @count == 4
        return false unless weights.responds_to?(:q8_projection_view?)
        weight = weights.q8_projection_view?(suffix, 8192, 260)
        return false unless weight
        BatchProjection.encode_mhc_down_prepared(encoder, weight, input, prepared, inject, tokens, normalization: normalization)
      end

      private def encode_prepare_batch(encoder, projected, inject, prepared, tokens) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_prepare_batch", KERNELS))
        encoder.set_buffer(projected.buffer, 0, offset: projected.offset)
        encoder.set_buffer(inject.buffer, 1, ML::Metal::BufferAccess::Write, offset: inject.offset)
        encoder.set_buffer(prepared.buffer, 2, ML::Metal::BufferAccess::Write, offset: prepared.offset)
        encoder.set_value(@rank.to_u32, 3)
        encoder.set_value(@count.to_u32, 4)
        encoder.dispatch_threadgroups({(Math.max(@rank, @count) + 127) // 128, tokens, 1}, {128, 1, 1})
      end

      # Scatter each token's block result into its residual streams. Exact in-place
      # streams/output aliasing is safe; partial overlap and read aliasing are not.
      def encode_combine(
        encoder : ML::Metal::ComputeEncoder,
        streams : View,
        block : View,
        inject : View,
        output : View,
        tokens : Int32 = 1,
      ) : Nil
        raise ArgumentError.new("Invalid Qwen4 mHC token count") if tokens < 1
        streams_bytes = stream_bytes * tokens
        block_bytes = vector_bytes(@width) * tokens
        inject_bytes = vector_bytes(@count) * tokens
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
        encoder.dispatch_2d(@width * @count, tokens, {THREADS, 1})
      end

      private def encode_normalize(encoder, streams, gamma, output, tokens) : Nil
        if @width == REGISTER_NORM_WIDTH
          specialized = ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_normalize_2048", KERNELS)
          pipeline = specialized if specialized.thread_execution_width == 32 &&
                                    specialized.max_total_threads_per_threadgroup >= THREADS
        end
        pipeline ||= ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_normalize", KERNELS)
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
        encoder.dispatch_threadgroups({1, @count, tokens}, {THREADS, 1, 1})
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

      private def encode_mix(encoder, normalized, gates, mixed, tokens) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mhc_mix", KERNELS))
        encoder.set_buffer(normalized.buffer, 0, offset: normalized.offset)
        encoder.set_buffer(gates.buffer, 1, offset: gates.offset)
        encoder.set_buffer(mixed.buffer, 2, ML::Metal::BufferAccess::Write, offset: mixed.offset)
        encoder.set_value(@width.to_u32, 3)
        encoder.set_value(@count.to_u32, 4)
        encoder.dispatch_2d(@width, tokens, {THREADS, 1})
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
