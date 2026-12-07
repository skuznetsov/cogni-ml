require "./expert_projection"
require "./session_snapshot"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # PLE batches its dense key/value projections while advancing causal history
    # in token order.
    class Ple
      alias View = ExpertProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/ple.metal") }}
      private PROJECTION_BATCH = 32

      @history : ML::MetalBuffer
      @channels : Int32

      def initialize(@width : Int32, @streams : Int32, @embedding_size : Int32,
                     @taps : Int32, @dilation : Int32, @eps : Float32,
                     layout : TensorInfo)
        @channels = @width * @streams
        unless @taps.in?(1..32) && @dilation.in?(1..32) && layout.dims == [@taps.to_i64, @channels.to_i64] &&
               (layout.type.f16? || layout.type.f32?)
          raise ArgumentError.new("Invalid Qwen4 Metal PLE filter")
        end
        @filter_f16 = layout.type.f16? ? 1_u32 : 0_u32
        slots = (@taps - 1) * @dilation + 1
        @history = ML::MetalBuffer.new(slots.to_i64 * @channels * sizeof(Float32), ML::StorageMode::Private)
      end

      def close : Nil
        @history.release
      end

      def transfer_session(snapshot : SessionSnapshot, count : Int32, restore_state : Bool) : Nil
        slots = (@taps - 1) * @dilation + 1
        bytes = Math.min(count, slots).to_i64 * @channels * sizeof(Float32)
        snapshot.transfer(@history, 0_i64, bytes, restore_buffer: restore_state)
      end

      def workspace_bytes(tokens : Int32 = 1) : Int64
        unless tokens.in?(1..ExpertProjection::MAX_TOKENS)
          raise ArgumentError.new("Invalid Qwen4 PLE token batch")
        end
        projection_tokens = Math.min(tokens, PROJECTION_BATCH)
        projection_tokens.to_i64 * (2 * @channels + @width) * sizeof(Float32)
      end

      def encode(encoder : ML::Metal::ComputeEncoder, weights, embedding : View,
                 streams : View, output : View, workspace : View, position : Int32) : Nil
        encode_batch(encoder, weights, embedding, streams, output, workspace, position, 1)
      end

      def encode_batch(encoder : ML::Metal::ComputeEncoder, weights, embedding : View,
                       streams : View, output : View, workspace : View,
                       position : Int32, tokens : Int32) : Nil
        workspace.validate!(workspace_bytes(tokens), "PLE workspace")
        embedding.validate!(tokens.to_i64 * @embedding_size * sizeof(Float32), "PLE embedding")
        streams.validate!(tokens.to_i64 * @channels * sizeof(Float32), "PLE residual")
        output.validate!(tokens.to_i64 * @channels * sizeof(Float32), "PLE output")

        key_gamma = weights.vector("ple_norm_key.weight")
        query_gamma = weights.vector("ple_norm_query.weight")
        conv_gamma = weights.vector("ple_norm_conv.weight")
        filter = weights.tensor("ple_conv1d.weight")
        history = View.new(@history)
        {key_gamma, query_gamma, conv_gamma}.each do |gamma|
          gamma.validate!(@channels.to_i64 * sizeof(Float32), "PLE norm")
        end

        offset = 0
        while offset < tokens
          projection_tokens = Math.min(PROJECTION_BATCH, tokens - offset)
          key_bytes = projection_tokens.to_i64 * @channels * sizeof(Float32)
          value_bytes = projection_tokens.to_i64 * @width * sizeof(Float32)
          keys = View.new(workspace.buffer, workspace.offset, key_bytes)
          values = View.new(workspace.buffer, workspace.offset + key_bytes, value_bytes)
          gated = View.new(workspace.buffer, workspace.offset + key_bytes + value_bytes, key_bytes)
          embedding_batch = View.new(embedding.buffer,
            embedding.offset + offset.to_i64 * @embedding_size * sizeof(Float32),
            projection_tokens.to_i64 * @embedding_size * sizeof(Float32))

          weights.project("ple_key.weight", embedding_batch, keys,
            @embedding_size, @channels, projection_tokens)
          weights.project("ple_value.weight", embedding_batch, values,
            @embedding_size, @width, projection_tokens)

          residual_batch = rows(streams, offset, @channels, projection_tokens)
          output_batch = rows(output, offset, @channels, projection_tokens)
          params = StaticArray[@width.to_u32, @channels.to_u32, @taps.to_u32, @dilation.to_u32,
            (position + offset).to_u32, @eps.unsafe_as(UInt32)]
          encode_gate(encoder, residual_batch, keys, values, key_gamma, query_gamma, gated, params, projection_tokens)
          if projection_tokens == 1
            encode_step(encoder, residual_batch, gated, conv_gamma, filter, history, output_batch, params)
          else
            # After the gate finishes the key rows can hold normalized values.
            encode_tile(encoder, residual_batch, gated, keys, conv_gamma, filter, history, output_batch, params, projection_tokens)
          end
          offset += projection_tokens
        end
      end

      private def encode_gate(encoder, streams, keys, values, key_gamma, query_gamma, gated, params, tokens) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_gate", SOURCE))
        {streams, keys, values, key_gamma, query_gamma}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(gated.buffer, 5, ML::Metal::BufferAccess::Write, offset: gated.offset)
        bind_params(encoder, params, 6)
        encoder.dispatch_threadgroups({@streams, tokens, 1}, {32, 1, 1})
      end

      private def encode_step(encoder, streams, gated, conv_gamma, filter, history, output, params) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_normalize", SOURCE))
        encoder.set_buffer(gated.buffer, 0, offset: gated.offset)
        encoder.set_buffer(conv_gamma.buffer, 1, offset: conv_gamma.offset)
        encoder.set_buffer(history.buffer, 2, ML::Metal::BufferAccess::Write)
        bind_params(encoder, params, 3)
        encoder.dispatch_threadgroups({@streams, 1, 1}, {32, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_convolve", SOURCE))
        {streams, gated, history, filter}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        bind_params(encoder, params, 5)
        encoder.set_value(@filter_f16, 6)
        encoder.dispatch_1d(@channels)
      end

      private def encode_tile(encoder, streams, gated, normalized, conv_gamma, filter, history, output, params, tokens) : Nil
        channel_groups = (@channels - 1) // 128 + 1
        slots = (@taps - 1) * @dilation + 1

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_normalize_batch", SOURCE))
        encoder.set_buffer(gated.buffer, 0, offset: gated.offset)
        encoder.set_buffer(conv_gamma.buffer, 1, offset: conv_gamma.offset)
        encoder.set_buffer(normalized.buffer, 2, ML::Metal::BufferAccess::Write, offset: normalized.offset)
        bind_params(encoder, params, 3)
        encoder.dispatch_threadgroups({@streams, tokens, 1}, {32, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_convolve_batch", SOURCE))
        {streams, gated, history, filter}.each_with_index do |view, index|
          encoder.set_buffer(view.buffer, index, offset: view.offset)
        end
        encoder.set_buffer(output.buffer, 4, ML::Metal::BufferAccess::Write, offset: output.offset)
        bind_params(encoder, params, 5)
        encoder.set_value(@filter_f16, 6)
        encoder.set_buffer(normalized.buffer, 7, offset: normalized.offset)
        encoder.dispatch_threadgroups({channel_groups, tokens, 1}, {128, 1, 1})

        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_ple_commit_batch", SOURCE))
        encoder.set_buffer(normalized.buffer, 0, offset: normalized.offset)
        encoder.set_buffer(history.buffer, 1, ML::Metal::BufferAccess::Write)
        bind_params(encoder, params, 2)
        encoder.set_value(tokens.to_u32, 3)
        encoder.dispatch_threadgroups({channel_groups, Math.min(tokens, slots), 1}, {128, 1, 1})
      end

      private def bind_params(encoder : ML::Metal::ComputeEncoder, params : StaticArray(UInt32, 6), index : Int32) : Nil
        encoder.set_bytes(params.to_unsafe.as(Void*), sizeof(StaticArray(UInt32, 6)), index)
      end

      private def rows(view : View, offset : Int32, elements : Int32, count : Int32) : View
        bytes = elements.to_i64 * sizeof(Float32)
        View.new(view.buffer, view.offset + bytes * offset, bytes * count)
      end
    end
  end
{% end %}
