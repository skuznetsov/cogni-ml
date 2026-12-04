require "./mapped_weights"
require "./mhc"
require "./recurrent"
require "./attention"
require "./ple"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Commands are synchronous at layer boundaries so windowed weights can be
    # released before the next layer binds its tensors.
    class Graph
      alias View = ExpertProjection::View
      alias Config = Recurrent::Config | AttentionConfig
      alias Layer = RecurrentBlock | AttentionBlock

      private struct LayerWeights
        def initialize(@weights : MappedWeights, @encoder : ML::Metal::ComputeEncoder, @prefix : String)
        end

        def project(suffix : String, input : View, output : View, in_dim : Int32, out_dim : Int32) : Nil
          @weights.encode_project(@encoder, @prefix + suffix, input, output, in_dim, out_dim)
        end

        def vector(suffix : String) : View
          @weights.vector_view(@prefix + suffix)
        end

        def tensor(suffix : String) : View
          @weights.tensor_view(@weights.tensor(@prefix + suffix))
        end
      end

      private class ExpertStaging
        getter route : Moe::Route
        getter compact_route : Moe::Route

        @arena : ML::MetalBuffer
        @control : ML::MetalBuffer
        @bytes : StaticArray(Int32, 3)

        def initialize(@weights : MappedWeights, @pread : Bool)
          @top_k = @weights.moe.top_k
          @experts = @weights.moe.experts
          first = @weights.moe.weight_infos(@weights.gguf, 0)
          @bytes = StaticArray[first[2], first[3], first[4]].map { |info| (info.data_bytes // @experts).to_i32 }
          @arena = ML::MetalBuffer.new(@bytes.sum.to_i64 * @top_k)
          @control = begin
            ML::MetalBuffer.new(3_i64 * @top_k * sizeof(UInt32))
          rescue ex
            @arena.release
            raise ex
          end
          stride = @top_k.to_i64 * sizeof(UInt32)
          probabilities = View.new(@control, stride)
          @route = Moe::Route.new(View.new(@control), probabilities)
          @compact_route = Moe::Route.new(View.new(@control, 2 * stride), probabilities)
          compact_ids = (@control.contents.as(UInt8*) + 2 * stride).as(UInt32*)
          @top_k.times { |rank| compact_ids[rank] = rank.to_u32 }
        end

        def close : Nil
          @control.release
          @arena.release
        end

        def pack(layer : Int32) : Moe::Weights
          ids = Slice.new(@control.contents.as(UInt32*), @top_k)
          ids.each_with_index do |id, rank|
            if id >= @experts || ids[0, rank].includes?(id)
              raise IO::Error.new("Invalid Qwen4 expert IDs from the Metal router")
            end
          end

          infos = @weights.moe.weight_infos(@weights.gguf, layer)
          gate = pack_tensor(infos[2], ids, @bytes[0], 0_i64)
          up = pack_tensor(infos[3], ids, @bytes[1], @bytes[0].to_i64 * @top_k)
          down = pack_tensor(infos[4], ids, @bytes[2], (@bytes[0].to_i64 + @bytes[1]) * @top_k)
          Moe::Weights.new(@weights.tensor_view(infos[0]), @weights.tensor_view(infos[1]),
            gate, up, down, @weights.tensor_view(infos[5]), @weights.tensor_view(infos[6]), @weights.tensor_view(infos[7]))
        end

        private def pack_tensor(info : TensorInfo, ids : Slice(UInt32), bytes : Int32, offset : Int64) : View
          ids.each_with_index do |id, rank|
            destination = Bytes.new(@arena.contents.as(UInt8*) + offset + rank.to_i64 * bytes, bytes)
            @weights.copy_expert(info, id, destination, pread: @pread)
          end
          View.new(@arena, offset)
        end
      end

      @layers = [] of Layer
      @buffers = [] of ML::MetalBuffer
      @staging : ExpertStaging? = nil
      @ple : Ple? = nil
      @closed = false

      @mixing : Mhc
      @left : View
      @right : View
      @mixed : View
      @block : View
      @inject : View
      @scratch : View
      @ple_embedding : View
      @logits : View

      def initialize(@weights : MappedWeights, configs : Array(Config), capacity : Int32, @width : Int32,
                     @streams : Int32, rank : Int32, eps : Float32, @vocab : Int32,
                     @ple_layer : Int32, @ple_elements : Int32, ple_taps : Int32, ple_ngram : Int32,
                     *, resident : Bool, staging_pread : Bool)
        @mixing = Mhc.new(@width, @streams, rank, eps)
        @left, @right, @mixed, @block, @inject, @ple_embedding, @logits, @scratch = begin
          configs.each do |config|
            @layers << case config
            when Recurrent::Config then RecurrentBlock.new(config)
            when AttentionConfig   then AttentionBlock.new(config, capacity)
            else                        raise ArgumentError.new("Invalid Qwen4 Metal layer")
            end
          end
          ple = Ple.new(@width, @streams, @ple_elements, ple_taps, ple_ngram, eps,
            @weights.tensor("blk.#{@ple_layer}.ple_conv1d.weight"))
          @ple = ple
          @staging = ExpertStaging.new(@weights, staging_pread) unless resident

          hidden_bytes = @width.to_i64 * sizeof(Float32)
          scratch_bytes = Math.max(@layers.max_of(&.workspace_bytes), @weights.moe.workspace_bytes(1))
          scratch_bytes = Math.max(scratch_bytes, Math.max(@mixing.workspace_bytes, ple.workspace_bytes))
          {
            allocate(hidden_bytes * @streams, ML::StorageMode::Shared),
            allocate(hidden_bytes * @streams, ML::StorageMode::Private),
            allocate(hidden_bytes, ML::StorageMode::Private),
            allocate(hidden_bytes, ML::StorageMode::Private),
            allocate(@streams.to_i64 * sizeof(Float32), ML::StorageMode::Private),
            allocate(@ple_elements.to_i64 * sizeof(Float32), ML::StorageMode::Shared),
            allocate(@vocab.to_i64 * sizeof(Float32), ML::StorageMode::Shared),
            allocate(scratch_bytes, ML::StorageMode::Private),
          }
        rescue ex
          close
          raise ex
        end
      end

      def close : Nil
        return if @closed
        @closed = true
        @layers.each(&.close)
        @staging.try &.close
        @ple.try &.close
        @buffers.each(&.release)
      end

      def advance(embedding : Array(Float32), ple_embedding : Array(Float32),
                  position : Int32, logits : Bool) : Array(Float32)?
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        unless embedding.size == @width && ple_embedding.size == @ple_elements
          raise ArgumentError.new("Invalid Qwen4 Metal graph embedding dimensions")
        end
        destination = @left.buffer.contents.as(Float32*)
        @streams.times { |stream| (destination + stream * @width).copy_from(embedding.to_unsafe, @width) }
        @ple_embedding.buffer.write(ple_embedding)
        streams, temporary = @left, @right

        @layers.each_with_index do |layer, index|
          prefix = "blk.#{index}."
          staging = @staging
          @weights.encode do |encoder|
            weights = LayerWeights.new(@weights, encoder, prefix)
            if index == @ple_layer
              @ple.not_nil!.encode(encoder, weights, @ple_embedding, streams, temporary, @scratch, position)
              streams, temporary = temporary, streams
            end
            @mixing.encode_pre(encoder, weights, "hc_attn", streams, @mixed, @inject, @scratch)
            case layer
            when RecurrentBlock
              layer.encode(encoder, weights, @mixed, @block, @scratch, @width)
            when AttentionBlock
              layer.encode(encoder, weights, @mixed, @block, @scratch, position)
            end
            @mixing.encode_combine(encoder, streams, @block, @inject, temporary)
            @mixing.encode_pre(encoder, weights, "hc_ffn", temporary, @mixed, @inject, @scratch)
            if staging
              @weights.moe.encode_router(encoder, weights.tensor("ffn_gate_inp.weight"), @mixed, @scratch, staging.route)
            else
              bound = @weights.moe.bind_weights(@weights.gguf, index) { |info| @weights.tensor_view(info) }
              @weights.moe.encode(encoder, bound, @mixed, @block, @scratch, 1)
              @mixing.encode_combine(encoder, temporary, @block, @inject, streams)
            end
          end

          if staging
            bound = staging.pack(index)
            @weights.encode do |encoder|
              @weights.moe.encode(encoder, bound, @mixed, @block, @scratch, 1, compact_route: staging.compact_route)
              @mixing.encode_combine(encoder, temporary, @block, @inject, streams)
            end
          end
        end
        return unless logits

        @weights.encode do |encoder|
          head = LayerWeights.new(@weights, encoder, "")
          @mixing.encode_pre(encoder, head, "output_hc", streams, @mixed, @inject, @scratch, merged: false)
          head.project("output.weight", @mixed, @logits, @width, @vocab)
        end
        @logits.buffer.read(@vocab)
      end

      private def allocate(bytes : Int64, mode : ML::StorageMode) : View
        buffer = ML::MetalBuffer.new(bytes, mode)
        @buffers << buffer
        View.new(buffer)
      end
    end
  end
{% end %}
