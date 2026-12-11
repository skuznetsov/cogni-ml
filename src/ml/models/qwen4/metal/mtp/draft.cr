require "../../checkpoint"
require "../mapped_weights"
require "../attention"
require "../mhc"
require "../greedy_head"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Mtp
    alias View = ML::GGUF::Qwen4::Metal::ExpertProjection::View

    # Isolated Metal implementation of qwen4exp's single native MTP block.
    # The MappedWeights instance is borrowed; close releases only local state.
    class DraftGraph
      private HIDDEN = 2048
      private STREAMS = 4
      private STREAM_WIDTH = HIDDEN * STREAMS
      private RANK = 256
      private LAYER = 40
      private SHORT_CONTEXT_LIMIT = 2_056
      private FP32_KV_CONTEXT_LIMIT = 32_768
      private MAX_CONTEXT = 262_144
      private MAX_PREFILL_BATCH = 64
      # Keep Q5_K EH matrix projection batches within the currently qualified width.
      private MAX_EH_PROJECTION_ROWS = 64

      private INPUT_SOURCE = {{ read_file("#{__DIR__}/../../../../metal/kernels/qwen4/mtp_input.metal") }}

      private struct LayerWeights
        def initialize(@weights : ML::GGUF::Qwen4::Metal::MappedWeights,
                       @encoder : ML::Metal::ComputeEncoder)
          @prefix = "blk.40."
        end

        def project(suffix : String, input : View, output : View, in_dim : Int32,
                    out_dim : Int32, tokens : Int32 = 1) : Nil
          @weights.encode_project(@encoder, @prefix + suffix, input, output, in_dim, out_dim, tokens)
        end

        def vector(suffix : String) : View
          @weights.vector_view(@prefix + suffix)
        end
      end

      @weights : ML::GGUF::Qwen4::Metal::MappedWeights
      @capacity : Int32
      getter prefill_batch : Int32
      @position = 0
      @failed = false
      @closed = false
      @vocab : Int32
      @epsilon : Float32
      @greedy_head : ML::GGUF::Qwen4::Metal::GreedyHead
      @attention : ML::GGUF::Qwen4::Metal::AttentionBlock
      @mixing : ML::GGUF::Qwen4::Metal::Mhc
      @moe : ML::GGUF::Qwen4::Metal::Moe
      @expert_weights : ML::GGUF::Qwen4::Metal::Moe::Weights
      @output_weights : View
      @embedding_weights : View?
      @buffers = [] of ML::MetalBuffer

      @seed_residual : ML::MetalBuffer
      @embedding_input : ML::MetalBuffer
      @hidden_norm : ML::MetalBuffer
      @embedding_norm : ML::MetalBuffer
      @eh_input : ML::MetalBuffer
      @streams : ML::MetalBuffer
      @mixed : ML::MetalBuffer
      @inject : ML::MetalBuffer
      @block : ML::MetalBuffer
      @mhc_workspace : ML::MetalBuffer
      @attention_workspace : ML::MetalBuffer
      @moe_workspace : ML::MetalBuffer
      @head_mixed : ML::MetalBuffer
      @head_inject : ML::MetalBuffer

      def initialize(weights : ML::GGUF::Qwen4::Metal::MappedWeights,
                     @capacity : Int32, *, @prefill_batch : Int32,
                     kv_f16 : Bool = false, batched_sparse : Bool = false)
        @weights = weights
        unless @capacity.in?(1..MAX_CONTEXT) &&
               @prefill_batch.in?(1..MAX_PREFILL_BATCH)
          raise ArgumentError.new("Invalid Qwen4 MTP capacity or prefill batch")
        end
        if @capacity > FP32_KV_CONTEXT_LIMIT && !kv_f16
          raise ArgumentError.new("Qwen4 MTP capacity beyond #{FP32_KV_CONTEXT_LIMIT} requires FP16 KV")
        end
        if @capacity > SHORT_CONTEXT_LIMIT && !batched_sparse
          raise ArgumentError.new("Qwen4 MTP capacity beyond #{SHORT_CONTEXT_LIMIT} requires batched sparse QSA")
        end

        gguf = @weights.gguf
        unless gguf.get_string("general.architecture") == "qwen4exp" &&
               gguf.get_int("qwen4exp.nextn_predict_layers") == 1_i64 &&
               gguf.get_int("qwen4exp.block_count") == 41_i64
          raise ArgumentError.new("Expected a one-block Qwen4 MTP checkpoint")
        end
        unless positive(gguf, "embedding_length") == HIDDEN &&
               positive(gguf, "hyper_connection.count") == STREAMS &&
               positive(gguf, "hyper_connection.low_rank") == RANK &&
               @capacity <= positive(gguf, "context_length")
          raise ArgumentError.new("Qwen4 MTP capacity or text dimensions exceed checkpoint metadata")
        end
        @epsilon = (gguf.get_float("qwen4exp.attention.layer_norm_rms_epsilon") || 0.0).to_f32
        unless @epsilon.finite? && @epsilon > 0.0_f32
          raise ArgumentError.new("Invalid Qwen4 MTP RMSNorm epsilon")
        end

        unless @weights.resident?
          raise ArgumentError.new("Qwen4 MTP requires resident mapped weights")
        end
        @vocab = expect_output_head
        validate_mtp_tensors!
        @output_weights = @weights.tensor_view(@weights.tensor("output.weight"))
        embedding = @weights.tensor("token_embd.weight")
        if embedding.type.q5_k? && embedding.dims == [HIDDEN.to_i64, @vocab.to_i64]
          view = @weights.tensor_view(embedding)
          view.validate!(embedding.data_bytes, "MTP token embedding")
          @embedding_weights = view
        end
        @moe = ML::GGUF::Qwen4::Metal::Moe.from_gguf(gguf, draft: true)
        @expert_weights = @moe.bind_weights(gguf, LAYER) { |info| @weights.tensor_view(info) }
        @mixing = ML::GGUF::Qwen4::Metal::Mhc.new(HIDDEN, STREAMS, RANK, @epsilon)
        @attention = ML::GGUF::Qwen4::Metal::AttentionBlock.new(attention_config(gguf), @capacity,
          kv_f16: kv_f16, batched_sparse: batched_sparse)
        @greedy_head = begin
          ML::GGUF::Qwen4::Metal::GreedyHead.new(HIDDEN, @vocab, 1)
        rescue ex
          @attention.close
          raise ex
        end

        @seed_residual, @embedding_input, @hidden_norm, @embedding_norm, @eh_input, @streams,
          @mixed, @inject, @block, @mhc_workspace, @attention_workspace, @moe_workspace,
          @head_mixed, @head_inject = allocate_buffers
      end

      # Row zero is the initial all-zero target residual. Row one carries the
      # last residual across the next target prefill chunk.
      def seed_residual(*, saved : Bool = false) : View
        row_view(View.new(@seed_residual), saved ? 1 : 0, STREAM_WIDTH)
      end

      # The draft consumes the target residual from the previous position.
      # During prefill `leading_row` supplies position zero of this batch,
      # followed by the first tokens.size - 1 rows in `target_rows`.
      def advance(tokens : Indexable(Int32), target_rows : View, *,
                  leading_row : View? = nil, save_tail : View? = nil, score_last : Bool = false,
                  while_scoring : Proc(Proc(Int32), Nil)? = nil) : Int32?
        ensure_open!
        raise IO::Error.new("Qwen4 draft failed during an earlier row") if @failed
        unless tokens.size.in?(1..@prefill_batch) && @position + tokens.size <= @capacity
          raise ArgumentError.new("Invalid Qwen4 MTP advance batch")
        end
        raise ArgumentError.new("Qwen4 advance must score a draft to overlap verification") if while_scoring && !score_last

        result = nil
        begin
          token_count = tokens.size.to_i32
          token_ids = uninitialized StaticArray(Int32, MAX_PREFILL_BATCH)
          tokens.each_with_index do |token, i|
            raise ArgumentError.new("Qwen4 MTP token is out of range") unless token.in?(0...@vocab)
            token_ids[i] = token
          end
          embedding_weights = @embedding_weights
          load_host_embeddings(tokens) unless embedding_weights

          after = if tail = save_tail
                    ->(command : ML::Metal::CommandBuffer) do
                      save_seed_residual(command, tail)
                      nil
                    end
                  end
          overlap = if prepare = while_scoring
                      ->(command : ML::Metal::CommandBuffer) do
                        proposal = -> do
                          command.wait
                          id = @greedy_head.read(0)
                          result = id
                          id
                        end
                        prepare.call(proposal)
                        nil
                      end
                    end
          @weights.encode(after: after, while_pending: overlap,
            benchmark_stage: score_last ? :draft : :draft_seed) do |encoder|
            layer = LayerWeights.new(@weights, encoder)
            enorm = layer.vector("nextn.enorm.weight")
            if embedding_weights
              encode_embedding_norm(encoder, embedding_weights, enorm, token_ids.to_unsafe, token_count)
            else
              encode_rms(encoder, View.new(@embedding_input), enorm, View.new(@embedding_norm), HIDDEN, token_count)
            end
            encode_rms(encoder, target_rows, layer.vector("nextn.hnorm.weight"),
              View.new(@hidden_norm), STREAM_WIDTH, token_count, leading_row: leading_row)
            encode_prepare_eh_input(encoder, token_count)
            encode_eh_projection(encoder, layer, token_count)

            @mixing.encode_pre_batch(encoder, layer, "hc_attn", View.new(@streams), View.new(@mixed),
              View.new(@inject), View.new(@mhc_workspace), token_count)
            if score_last
              @attention.encode_batch(encoder, layer, View.new(@mixed), View.new(@block),
                View.new(@attention_workspace), @position, token_count)
              @mixing.encode_combine(encoder, View.new(@streams), View.new(@block), View.new(@inject),
                View.new(@streams), token_count)
              encode_ffn_and_head(encoder, layer, token_count - 1)
            else
              # This one-block draft consumes the target residual on every row.
              # Unscored rows contribute only through their attention cache.
              @attention.encode_cache_batch(encoder, layer, View.new(@mixed),
                View.new(@attention_workspace), @position, token_count)
            end
          end
          result ||= @greedy_head.read(0) if score_last
          @position += token_count
        rescue ex
          @failed = true
          raise ex
        end
        result
      end

      private def load_host_embeddings(tokens : Indexable(Int32)) : Nil
        rows = Array(Float32).new(tokens.size * HIDDEN)
        tokens.each do |token|
          embedding = @weights.row("token_embd.weight", token)
          unless embedding.size == HIDDEN
            raise ArgumentError.new("Qwen4 MTP token embedding has an invalid shape")
          end
          rows.concat(embedding)
        end
        @embedding_input.write(rows)
      end

      private def encode_embedding_norm(encoder : ML::Metal::ComputeEncoder, weights : View, gamma : View,
                                        tokens : Pointer(Int32), count : Int32) : Nil
        gamma.validate!(HIDDEN.to_i64 * sizeof(Float32), "MTP embedding gamma")
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mtp_q5k_embedding_norm", INPUT_SOURCE))
        encoder.set_buffer(weights.buffer, 0, offset: weights.offset)
        encoder.set_buffer(gamma.buffer, 1, offset: gamma.offset)
        encoder.set_buffer(@embedding_norm, 2, ML::Metal::BufferAccess::Write)
        encoder.set_bytes(tokens.as(Pointer(Void)), count * sizeof(Int32), 3)
        encoder.set_value(@epsilon, 4)
        encoder.dispatch_threadgroups({1, count, 1}, {256, 1, 1})
      end

      private def save_seed_residual(command : ML::Metal::CommandBuffer, tail : View) : Nil
        bytes = STREAM_WIDTH * sizeof(Float32)
        tail.validate!(bytes.to_i64, "MTP seed carry source")
        blit = ML::Metal::BlitEncoder.new(command)
        begin
          blit.copy_buffer(tail.buffer, tail.offset.to_i32, @seed_residual, bytes, bytes)
        ensure
          blit.end_encoding
        end
      end

      def close : Nil
        return if @closed
        @closed = true
        @attention.close
        @greedy_head.close
        release_buffers
      end

      private def encode_eh_projection(encoder : ML::Metal::ComputeEncoder, layer : LayerWeights,
                                       tokens : Int32) : Nil
        total_rows = tokens * STREAMS
        offset = 0
        while offset < total_rows
          rows = Math.min(MAX_EH_PROJECTION_ROWS, total_rows - offset)
          layer.project("nextn.eh_proj.weight", row_view(View.new(@eh_input), offset, HIDDEN * 2, rows),
            row_view(View.new(@streams), offset, HIDDEN, rows), HIDDEN * 2, HIDDEN, rows)
          offset += rows
        end
      end

      private def encode_ffn_and_head(encoder : ML::Metal::ComputeEncoder, layer : LayerWeights,
                                      row : Int32) : Nil
        streams = row_view(View.new(@streams), row, STREAM_WIDTH)
        mixed = row_view(View.new(@mixed), row, HIDDEN)
        inject = row_view(View.new(@inject), row, STREAMS)
        block = row_view(View.new(@block), row, HIDDEN)

        @mixing.encode_pre(encoder, layer, "hc_ffn", streams, mixed, inject, View.new(@mhc_workspace))

        @moe.encode(encoder, @expert_weights, mixed, block, View.new(@moe_workspace), 1)

        @mixing.encode_combine(encoder, streams, block, inject, streams)
        @mixing.encode_pre(encoder, layer, "nextn.hc_head", streams, View.new(@head_mixed),
          View.new(@head_inject), View.new(@mhc_workspace), merged: false)
        @greedy_head.encode(encoder, @output_weights, View.new(@head_mixed), 1)
      end

      private def encode_rms(encoder : ML::Metal::ComputeEncoder, input : View, gamma : View,
                             output : View, width : Int32, tokens : Int32, *, leading_row : View? = nil) : Nil
        stride = width.to_i64 * sizeof(Float32)
        input.validate!(stride * (leading_row ? Math.max(1, tokens - 1) : tokens), "MTP RMSNorm input")
        leading_row.try &.validate!(stride, "MTP RMSNorm leading row")
        gamma.validate!(stride, "MTP RMSNorm gamma")
        output.validate!(stride * tokens, "MTP RMSNorm output")
        first = leading_row || input
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mtp_rms_norm", INPUT_SOURCE))
        encoder.set_buffer(input.buffer, 0, offset: input.offset)
        encoder.set_buffer(gamma.buffer, 1, offset: gamma.offset)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset)
        encoder.set_value(width.to_u32, 3)
        encoder.set_value(@epsilon, 4)
        encoder.set_buffer(first.buffer, 5, offset: first.offset)
        encoder.set_value(leading_row ? 1_u32 : 0_u32, 6)
        encoder.dispatch_threadgroups({1, tokens, 1}, {256, 1, 1})
      end

      private def encode_prepare_eh_input(encoder : ML::Metal::ComputeEncoder, tokens : Int32) : Nil
        encoder.set_pipeline(ML::Metal::PipelineCache.get_or_compile("qwen4_mtp_prepare_eh_input", INPUT_SOURCE))
        encoder.set_buffer(@embedding_norm, 0)
        encoder.set_buffer(@hidden_norm, 1)
        encoder.set_buffer(@eh_input, 2, ML::Metal::BufferAccess::Write)
        encoder.dispatch_1d(tokens * STREAMS * HIDDEN * 2)
      end

      private def row_view(view : View, row : Int32, width : Int32, rows : Int32 = 1) : View
        stride = width.to_i64 * sizeof(Float32)
        View.new(view.buffer, view.offset + stride * row, stride * rows)
      end

      private def attention_config(gguf : ML::GGUF::GGUFFile) : ML::GGUF::Qwen4::AttentionConfig
        freq = (gguf.get_float("qwen4exp.rope.freq_base") || 0.0).to_f32
        head_dim = positive(gguf, "attention.key_length")
        value_dim = positive(gguf, "attention.value_length")
        ratio = gguf.get_int_array("qwen4exp.attention.compress_ratios")
        recurrent = gguf.get_bool_array("qwen4exp.attention.recurrent_layers")
        unless value_dim == head_dim && ratio && ratio.size == 41 && ratio[LAYER] == 4_i64 &&
               recurrent && recurrent.size == 41 && !recurrent[LAYER]
          raise ArgumentError.new("Unsupported Qwen4 MTP attention layout")
        end
        ML::GGUF::Qwen4::AttentionConfig.new(n_embd: HIDDEN,
          n_head: positive(gguf, "attention.head_count"),
          n_head_kv: positive(gguf, "attention.head_count_kv"), head_dim: head_dim,
          index_n_head: positive(gguf, "attention.indexer.head_count"),
          index_head_dim: positive(gguf, "attention.indexer.key_length"),
          indexer_top_k: positive(gguf, "attention.indexer.top_k"), compress_ratio: 4,
          rope_dim: positive(gguf, "rope.dimension_count"), rope_freq_base: freq, rms_eps: @epsilon)
      end

      private def validate_mtp_tensors! : Nil
        {
          {"nextn.eh_proj.weight", :q5_k, [4096_i64, 2048_i64]},
          {"nextn.enorm.weight", :f32, [2048_i64]},
          {"nextn.hnorm.weight", :f32, [8192_i64]},
          {"nextn.hc_head_norm.weight", :f32, [8192_i64]},
          {"nextn.hc_head_down.weight", :q5_k, [8192_i64, 256_i64]},
          {"nextn.hc_head_up.weight", :q5_k, [256_i64, 8192_i64]},
        }.each do |suffix, type, dimensions|
          info = @weights.tensor("blk.#{LAYER}.#{suffix}")
          valid_type = type == :f32 ? info.type.f32? : info.type.q5_k?
          unless valid_type && info.dims == dimensions
            raise ArgumentError.new("Unexpected Qwen4 MTP tensor metadata for blk.#{LAYER}.#{suffix}")
          end
          @weights.gguf.validate_tensor_storage!(info)
        end
      end

      private def expect_output_head : Int32
        info = @weights.tensor("output.weight")
        unless info.type.q6_k? && info.dims.size == 2 && info.dims[0] == HIDDEN &&
               info.dims[1].in?(1_i64..Int32::MAX)
          raise ArgumentError.new("Invalid Qwen4 shared output head")
        end
        @weights.gguf.validate_tensor_storage!(info)
        info.dims[1].to_i32
      end

      private def positive(gguf : ML::GGUF::GGUFFile, suffix : String) : Int32
        value = gguf.get_int("qwen4exp.#{suffix}")
        unless value && value.in?(1_i64..Int32::MAX)
          raise ArgumentError.new("Invalid Qwen4 metadata #{suffix}")
        end
        value.to_i32
      end

      private def allocate(bytes : Int64, private_storage : Bool) : ML::MetalBuffer
        buffer = ML::MetalBuffer.new(bytes, private_storage ? ML::StorageMode::Private : ML::StorageMode::Shared)
        @buffers << buffer
        buffer
      end

      private def allocate_buffers
        seed = allocate(2_i64 * STREAM_WIDTH * sizeof(Float32), false)
        Bytes.new(seed.contents.as(UInt8*), STREAM_WIDTH * sizeof(Float32)).fill(0_u8)
        {
          seed,
          allocate(HIDDEN.to_i64 * @prefill_batch * sizeof(Float32), false),
          allocate(STREAM_WIDTH.to_i64 * @prefill_batch * sizeof(Float32), true),
          allocate(HIDDEN.to_i64 * @prefill_batch * sizeof(Float32), true),
          allocate(STREAMS.to_i64 * HIDDEN * 2 * @prefill_batch * sizeof(Float32), true),
          allocate(STREAM_WIDTH.to_i64 * @prefill_batch * sizeof(Float32), true),
          allocate(HIDDEN.to_i64 * @prefill_batch * sizeof(Float32), true),
          allocate(STREAMS.to_i64 * @prefill_batch * sizeof(Float32), true),
          allocate(HIDDEN.to_i64 * @prefill_batch * sizeof(Float32), true),
          allocate(@mixing.workspace_bytes(@prefill_batch), true),
          allocate(@attention.workspace_bytes(@prefill_batch), true),
          allocate(@moe.workspace_bytes(1), true),
          allocate(HIDDEN * sizeof(Float32), true),
          allocate(STREAMS * sizeof(Float32), true),
        }
      rescue ex
        release_buffers
        @attention.close
        @greedy_head.close
        raise ex
      end

      private def release_buffers : Nil
        @buffers.each(&.release)
        @buffers.clear
      end

      private def ensure_open! : Nil
        raise IO::Error.new("Qwen4 MTP draft graph is closed") if @closed
      end
    end
  end
{% end %}
