require "./mapped_weights"
require "./mhc"
require "./recurrent"
require "./attention"
require "./ple"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Resident advances use one command. Windowed commands finish within a
    # layer so its weights can be released before binding the next layer.
    class Graph
      alias View = ExpertProjection::View
      alias Config = Recurrent::Config | AttentionConfig
      alias Layer = RecurrentBlock | AttentionBlock

      MAX_PREFILL_BATCH = 4

      private record Activation, primary : View, secondary : View, mixed : View, inject : View, ple : View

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
        @arena : ML::MetalBuffer
        @control : ML::MetalBuffer
        @bytes : StaticArray(Int32, 3)
        @slot_bytes : Int64
        @stride : Int64

        def initialize(@weights : MappedWeights, @pread : Bool, slots : Int32)
          @top_k = @weights.moe.top_k
          @experts = @weights.moe.experts
          first = @weights.moe.weight_infos(@weights.gguf, 0)
          @bytes = StaticArray[first[2], first[3], first[4]].map { |info| (info.data_bytes // @experts).to_i32 }
          @slot_bytes = @bytes.sum.to_i64 * @top_k
          @stride = @top_k.to_i64 * sizeof(UInt32)
          @arena = ML::MetalBuffer.new(@slot_bytes * slots)
          @control = begin
            ML::MetalBuffer.new(3 * @stride * slots)
          rescue ex
            @arena.release
            raise ex
          end
          slots.times do |slot|
            offset = (3 * slot + 2) * @stride
            compact_ids = (@control.contents.as(UInt8*) + offset).as(UInt32*)
            @top_k.times { |rank| compact_ids[rank] = rank.to_u32 }
          end
        end

        def route(slot : Int32, *, compact : Bool = false) : Moe::Route
          offset = slot * 3 * @stride
          ids = View.new(@control, compact ? offset + 2 * @stride : offset)
          Moe::Route.new(ids, View.new(@control, offset + @stride))
        end

        def close : Nil
          @control.release
          @arena.release
        end

        def pack(layer : Int32, slots : Int32) : Array(Moe::Weights)
          infos = @weights.moe.weight_infos(@weights.gguf, layer)
          router = @weights.tensor_view(infos[0])
          shared_router = @weights.tensor_view(infos[1])
          shared_gate = @weights.tensor_view(infos[5])
          shared_up = @weights.tensor_view(infos[6])
          shared_down = @weights.tensor_view(infos[7])

          Array(Moe::Weights).new(slots) do |slot|
            gate, up, down = pack_slot(slot, infos[2], infos[3], infos[4])
            Moe::Weights.new(router, shared_router, gate, up, down, shared_gate, shared_up, shared_down)
          end
        end

        private def pack_slot(slot : Int32, gate : TensorInfo, up : TensorInfo, down : TensorInfo)
          ids = Slice.new((@control.contents.as(UInt8*) + 3 * slot * @stride).as(UInt32*), @top_k)
          ids.each_with_index do |id, rank|
            if id >= @experts || ids[0, rank].includes?(id)
              raise IO::Error.new("Invalid Qwen4 expert IDs from the Metal router")
            end
          end

          base = slot * @slot_bytes
          up_offset = base + @bytes[0].to_i64 * @top_k
          down_offset = up_offset + @bytes[1].to_i64 * @top_k
          {pack_tensor(gate, ids, @bytes[0], base), pack_tensor(up, ids, @bytes[1], up_offset),
           pack_tensor(down, ids, @bytes[2], down_offset)}
        end

        private def pack_tensor(info : TensorInfo, ids : Slice(UInt32), bytes : Int32, offset : Int64) : View
          ids.each_with_index do |id, rank|
            destination = Bytes.new(@arena.contents.as(UInt8*) + offset + rank.to_i64 * bytes, bytes)
            @weights.copy_expert(info, id, destination, pread: @pread)
          end
          View.new(@arena, offset, bytes.to_i64 * @top_k)
        end
      end

      @layers = [] of Layer
      @buffers = [] of ML::MetalBuffer
      @staging : ExpertStaging? = nil
      @ple : Ple? = nil
      @closed = false

      @activations : Array(Activation)
      @mixing : Mhc
      @block : View
      @scratch : View
      @logits : View

      def initialize(@weights : MappedWeights, configs : Array(Config), capacity : Int32, @width : Int32,
                     @streams : Int32, rank : Int32, eps : Float32, @vocab : Int32,
                     @ple_layer : Int32, @ple_elements : Int32, ple_taps : Int32, ple_ngram : Int32,
                     *, resident : Bool, staging_pread : Bool, @prefill_batch : Int32)
        unless @prefill_batch.in?(1..MAX_PREFILL_BATCH)
          raise ArgumentError.new("Qwen4 Metal prefill batch must be 1..#{MAX_PREFILL_BATCH}")
        end
        @mixing = Mhc.new(@width, @streams, rank, eps)
        @activations, @block, @logits, @scratch = begin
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
          @staging = ExpertStaging.new(@weights, staging_pread, @prefill_batch) unless resident

          hidden_bytes = @width.to_i64 * sizeof(Float32)
          scratch_bytes = Math.max(@layers.max_of(&.workspace_bytes), @weights.moe.workspace_bytes(1))
          scratch_bytes = Math.max(scratch_bytes, Math.max(@mixing.workspace_bytes, ple.workspace_bytes))
          activations = Array(Activation).new(@prefill_batch) do
            Activation.new(
              allocate(hidden_bytes * @streams, ML::StorageMode::Shared),
              allocate(hidden_bytes * @streams, ML::StorageMode::Private),
              allocate(hidden_bytes, ML::StorageMode::Private),
              allocate(@streams.to_i64 * sizeof(Float32), ML::StorageMode::Private),
              allocate(@ple_elements.to_i64 * sizeof(Float32), ML::StorageMode::Shared),
            )
          end
          {
            activations,
            allocate(hidden_bytes, ML::StorageMode::Private),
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

      def advance(embeddings : Indexable(Array(Float32)), ple_embeddings : Indexable(Array(Float32)),
                  position : Int32, logits : Bool) : Array(Float32)?
        raise IO::Error.new("Qwen4 Metal graph is closed") if @closed
        slots = embeddings.size
        unless slots.in?(1..@prefill_batch) && slots == ple_embeddings.size &&
               embeddings.all? { |embedding| embedding.size == @width } &&
               ple_embeddings.all? { |embedding| embedding.size == @ple_elements }
          raise ArgumentError.new("Invalid Qwen4 Metal graph embedding dimensions")
        end

        slots.times do |slot|
          activation = @activations[slot]
          embedding = embeddings[slot]
          destination = activation.primary.buffer.contents.as(Float32*)
          @streams.times { |stream| (destination + stream * @width).copy_from(embedding.to_unsafe, @width) }
          activation.ple.buffer.write(ple_embeddings[slot])
        end

        if staging = @staging
          @layers.each_with_index do |layer, index|
            @weights.encode { |encoder| encode_layer(encoder, layer, index, position, slots, staging) }
            bound = staging.pack(index, slots)
            @weights.encode do |encoder|
              slots.times do |slot|
                activation = @activations[slot]
                streams, temporary = layer_views(activation, index)
                @weights.moe.encode(encoder, bound[slot], activation.mixed, @block, @scratch, 1,
                  compact_route: staging.route(slot, compact: true))
                @mixing.encode_combine(encoder, temporary, @block, activation.inject, streams)
              end
            end
          end
          @weights.encode { |encoder| encode_head(encoder, slots - 1) } if logits
        else
          @weights.encode do |encoder|
            @layers.each_with_index do |layer, index|
              encode_layer(encoder, layer, index, position, slots, nil)
            end
            encode_head(encoder, slots - 1) if logits
          end
        end
        @logits.buffer.read(@vocab) if logits
      end

      private def encode_layer(encoder : ML::Metal::ComputeEncoder, layer : Layer,
                               index : Int32, position : Int32, slots : Int32,
                               staging : ExpertStaging?) : Nil
        weights = LayerWeights.new(@weights, encoder, "blk.#{index}.")
        bound = @weights.moe.bind_weights(@weights.gguf, index) { |info| @weights.tensor_view(info) } unless staging
        slots.times do |slot|
          activation = @activations[slot]
          streams, temporary = layer_views(activation, index)
          if index == @ple_layer
            @ple.not_nil!.encode(encoder, weights, activation.ple, temporary, streams, @scratch, position + slot)
          end
          mixed, inject = activation.mixed, activation.inject
          @mixing.encode_pre(encoder, weights, "hc_attn", streams, mixed, inject, @scratch)
          case layer
          when RecurrentBlock
            layer.encode(encoder, weights, mixed, @block, @scratch, @width)
          when AttentionBlock
            layer.encode(encoder, weights, mixed, @block, @scratch, position + slot)
          end
          @mixing.encode_combine(encoder, streams, @block, inject, temporary)
          @mixing.encode_pre(encoder, weights, "hc_ffn", temporary, mixed, inject, @scratch)
          if staging
            router = weights.tensor("ffn_gate_inp.weight")
            @weights.moe.encode_router(encoder, router, mixed, @scratch, staging.route(slot))
          else
            @weights.moe.encode(encoder, bound.not_nil!, mixed, @block, @scratch, 1)
            @mixing.encode_combine(encoder, temporary, @block, inject, streams)
          end
        end
      end

      private def encode_head(encoder : ML::Metal::ComputeEncoder, slot : Int32) : Nil
        activation = @activations[slot]
        head = LayerWeights.new(@weights, encoder, "")
        @mixing.encode_pre(encoder, head, "output_hc", activation.secondary, activation.mixed, activation.inject,
          @scratch, merged: false)
        head.project("output.weight", activation.mixed, @logits, @width, @vocab)
      end

      # Before PLE the residual occupies primary. At the PLE layer, write
      # the transformed residual to secondary and keep it there thereafter.
      private def layer_views(activation : Activation, layer : Int32) : {View, View}
        layer < @ple_layer ? {activation.primary, activation.secondary} : {activation.secondary, activation.primary}
      end

      private def allocate(bytes : Int64, mode : ML::StorageMode) : View
        buffer = ML::MetalBuffer.new(bytes, mode)
        @buffers << buffer
        View.new(buffer)
      end
    end
  end
{% end %}
