require "../checkpoint"
require "../cpu/attention"
require "../mixing"
require "../cpu/recurrent"
require "./graph"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # One raw-text sequence with ordered prefill and autoregressive steps.
    class Decoder
      DEFAULT_CONTEXT   =   128
      MAX_CONTEXT       = 2_056
      MAX_PREFILL_BATCH = Graph::MAX_PREFILL_BATCH

      private struct LayerWeights
        def initialize(@weights : MappedWeights, layer : Int32)
          @prefix = "blk.#{layer}."
        end

        def project(name : String, input : Array(Float32)) : Array(Float32)
          @weights.project(@prefix + name, input)
        end

        def vector(name : String) : Array(Float32)
          @weights.vector(tensor_name(name))
        end

        def tensor_name(name : String) : String
          @prefix + name
        end
      end

      private record AttentionLayer, config : AttentionConfig, state : AttentionState

      getter position = 0
      getter vocab_size : Int32

      @failed = false
      @previous : Int32? = nil
      @previous_previous : Int32? = nil
      @hidden : Int32
      @streams : Int32
      @rank : Int32
      @eps : Float32
      @ple_layer : Int32
      @ple_elements : Int32
      @ple_bytes : Bytes
      @ple_token_bytes : Int32
      @weights : MappedWeights
      @layers : Array(Recurrent::Block | AttentionLayer)
      @ple : Mixing::PleTransform? = nil
      @graph : Graph? = nil
      @norms = {} of String => Mixing::Streams

      def initialize(@checkpoint : Checkpoint, @context : Int32, *, resident_weights : Bool = false,
                     metal_graph : Bool = false, staging_pread : Bool = false, @prefill_batch : Int32 = 1)
        raise ArgumentError.new("Qwen4 context must be 1..#{MAX_CONTEXT}") unless @context.in?(1..MAX_CONTEXT)

        if staging_pread && (!metal_graph || resident_weights)
          raise ArgumentError.new("Qwen4 pread staging requires the windowed Metal graph")
        end

        unless @prefill_batch.in?(1..MAX_PREFILL_BATCH) && (@prefill_batch == 1 || metal_graph)
          raise ArgumentError.new("Qwen4 prefill batch must be 1..#{MAX_PREFILL_BATCH}; batching requires the Metal graph")
        end

        gguf = @checkpoint.backbone
        @hidden = positive(gguf, "embedding_length")
        @streams = positive(gguf, "hyper_connection.count")
        @rank = positive(gguf, "hyper_connection.low_rank")
        @eps = (gguf.get_float("qwen4exp.attention.layer_norm_rms_epsilon") || 0.0).to_f32
        unless @hidden == 2048 && @streams == 4 && @rank == 256 && @eps.finite? && @eps > 0_f32
          raise ArgumentError.new("Unsupported Qwen4 text dimensions")
        end

        blocks = positive(gguf, "block_count")
        layer_count = blocks - positive(gguf, "nextn_predict_layers")
        recurrent = gguf.get_bool_array("qwen4exp.attention.recurrent_layers")
        ratios = gguf.get_int_array("qwen4exp.attention.compress_ratios")
        ple_layers = gguf.get_int_array("qwen4exp.ple.layers")
        unless layer_count == 40 && recurrent && recurrent.size == blocks &&
               ratios && ratios.size == blocks &&
               ple_layers && ple_layers.size == 1 && ple_layers.first.in?(0...layer_count)
          raise ArgumentError.new("Unsupported Qwen4 layer layout")
        end
        @ple_layer = ple_layers.first.to_i32
        @ple_elements = @checkpoint.ple_index.head_dim * @checkpoint.ple_index.heads
        @ple_token_bytes = @checkpoint.ple_row_bytes * @checkpoint.ple_index.heads
        @ple_bytes = Bytes.new(@ple_token_bytes * @prefill_batch)

        output = gguf.tensor("output.weight")
        unless output && output.dims.size == 2 && output.dims[0] == @hidden && output.dims[1].in?(1..Int32::MAX)
          raise ArgumentError.new("Invalid Qwen4 output head")
        end
        @vocab_size = output.dims[1].to_i32

        recurrent_config = Recurrent::Config.new(
          state_size: positive(gguf, "ssm.state_size"),
          group_count: positive(gguf, "ssm.group_count"),
          time_step_rank: positive(gguf, "ssm.time_step_rank"),
          inner_size: positive(gguf, "ssm.inner_size"),
          conv_kernel: positive(gguf, "ssm.conv_kernel"),
          rms_eps: @eps,
        )
        configs = Array(Graph::Config).new(layer_count) do |index|
          recurrent[index] ? recurrent_config : attention_config(gguf, ratios[index].to_i32)
        end
        @layers = [] of Recurrent::Block | AttentionLayer
        weights = MappedWeights.new(gguf, @hidden * @streams, @vocab_size,
          resident: resident_weights, staged: metal_graph && !resident_weights)
        begin
          if metal_graph
            @graph = Graph.new(weights, configs, @context, @hidden, @streams, @rank, @eps, @vocab_size,
              @ple_layer, @ple_elements, positive(gguf, "ple.conv_kernel"), positive(gguf, "ple.ngram_size"),
              resident: resident_weights, staging_pread: staging_pread, prefill_batch: @prefill_batch)
          else
            configs.each do |config|
              @layers << case config
              when Recurrent::Config then Recurrent::Block.new(config)
              when AttentionConfig   then AttentionLayer.new(config, AttentionState.new(config, @context))
              else                        raise ArgumentError.new("Invalid Qwen4 CPU layer")
              end
            end
            @ple = build_ple(weights, gguf)
          end
        rescue ex
          weights.close
          raise ex
        end
        @weights = weights
      end

      def close : Nil
        @graph.try &.close
        @weights.close
      end

      def advance(token : Int32, *, logits : Bool = true) : Array(Float32)?
        raise IO::Error.new("Qwen4 session failed during an earlier token") if @failed
        raise ArgumentError.new("Qwen4 context is full") if @position >= @context
        raise ArgumentError.new("Qwen4 token ID is outside the vocabulary") unless token.in?(0...@vocab_size)

        begin
          result = if graph = @graph
                     advance_graph(graph, [token], logits)
                   else
                     evaluate(token, logits)
                   end
          @position += 1
          result
        rescue ex
          @failed = true
          raise ex
        end
      end

      def prefill(tokens : Indexable(Int32)) : Array(Float32)
        raise IO::Error.new("Qwen4 session failed during an earlier token") if @failed
        unless tokens.size.in?(1..(@context - @position)) && tokens.all? { |id| id.in?(0...@vocab_size) }
          raise ArgumentError.new("Qwen4 prompt is empty, exceeds context, or contains an invalid token")
        end
        unless graph = @graph
          (tokens.size - 1).times { |index| advance(tokens[index], logits: false) }
          return advance(tokens.last).not_nil!
        end

        end_position = @position + tokens.size
        result = nil
        begin
          tokens.each_slice(@prefill_batch) do |chunk|
            logits = @position + chunk.size == end_position
            result = advance_graph(graph, chunk, logits)
            @position += chunk.size
          end
          result.not_nil!
        rescue ex
          @failed = true
          raise ex
        end
      end

      private def advance_graph(graph : Graph, tokens : Indexable(Int32), logits : Bool) : Array(Float32)?
        data = @ple_bytes[0, tokens.size * @ple_token_bytes]
        @previous, @previous_previous = @checkpoint.gather_ple(tokens, data, @previous, @previous_previous)
        embeddings = tokens.map { |token| @weights.row("token_embd.weight", token) }
        ple_embeddings = Array(Array(Float32)).new(tokens.size) do |index|
          packed = data[index * @ple_token_bytes, @ple_token_bytes]
          Dequant.dequantize(packed, TensorType::IQ4_NL, @ple_elements)
        end
        graph.advance(embeddings, ple_embeddings, @position, logits)
      end

      private def evaluate(token : Int32, logits : Bool) : Array(Float32)?
        embedding = @weights.row("token_embd.weight", token)
        @previous, @previous_previous = @checkpoint.gather_ple([token], @ple_bytes, @previous, @previous_previous)
        ple_embedding = Dequant.dequantize(@ple_bytes, TensorType::IQ4_NL, @ple_elements)
        streams = Array.new(@streams) { embedding.dup }
        @layers.each_with_index do |layer, index|
          weights = LayerWeights.new(@weights, index)
          streams = @ple.not_nil!.apply(ple_embedding, streams) if index == @ple_layer
          attn = mix(weights, streams, "hc_attn")
          attended = case layer
                     when Recurrent::Block
                       layer.forward(attn.mixed, weights)
                     when AttentionLayer
                       Attention.forward(weights, layer.config, layer.state, attn.mixed, @position)
                     else
                       raise "Invalid Qwen4 layer"
                     end
          streams = Mixing.mhc_combine(streams, attended, attn.inject)

          ffn = mix(weights, streams, "hc_ffn")
          streams = Mixing.mhc_combine(streams, @weights.moe(index, ffn.mixed), ffn.inject)
        end
        return unless logits

        head = Mixing.mhc_pre(streams, rms_streams(@weights, "output_hc_norm.weight"),
          projection(@weights, "output_hc_down.weight"), projection(@weights, "output_hc_up.weight"), nil, @eps)
        @weights.project("output.weight", head.mixed)
      end

      private def mix(weights : LayerWeights, streams : Array(Array(Float32)), name : String) : Mixing::MixResult
        Mixing.mhc_pre_merged(streams, rms_streams(weights, name + "_norm.weight"),
          projection(weights, name + "_down_inject.weight"), projection(weights, name + "_up.weight"), @rank, @eps)
      end

      private def rms_streams(weights : MappedWeights | LayerWeights, name : String) : Mixing::Streams
        key = weights.is_a?(LayerWeights) ? weights.tensor_name(name) : name
        @norms[key] ||= weights.vector(name).each_slice(@hidden).to_a
      end

      private def projection(weights : MappedWeights | LayerWeights, name : String) : Mixing::DenseOp
        ->(input : Array(Float32)) { weights.project(name, input) }
      end

      private def build_ple(weights : MappedWeights, gguf : GGUFFile) : Mixing::PleTransform
        layer = LayerWeights.new(weights, @ple_layer)
        kernel = positive(gguf, "ple.conv_kernel")
        packed = layer.vector("ple_conv1d.weight")
        unless packed.size == kernel * @streams * @hidden
          raise ArgumentError.new("Invalid Qwen4 PLE convolution weights")
        end
        taps = Array.new(kernel) do |tap|
          Array.new(@streams * @hidden) { |channel| packed[channel * kernel + tap] }
        end
        Mixing::PleTransform.new(
          projection(layer, "ple_key.weight"), projection(layer, "ple_value.weight"),
          rms_streams(layer, "ple_norm_key.weight"), rms_streams(layer, "ple_norm_query.weight"),
          rms_streams(layer, "ple_norm_conv.weight"), taps, positive(gguf, "ple.ngram_size"), @eps,
        )
      end

      private def attention_config(gguf : GGUFFile, ratio : Int32) : AttentionConfig
        freq = (gguf.get_float("qwen4exp.rope.freq_base") || 0.0).to_f32
        head_dim = positive(gguf, "attention.key_length")
        top_k = positive(gguf, "attention.indexer.top_k")
        unless freq.finite? && freq > 0_f32 && head_dim == positive(gguf, "attention.value_length") && ratio == 4
          raise ArgumentError.new("Unsupported Qwen4 attention metadata")
        end
        AttentionConfig.new(n_embd: @hidden, n_head: positive(gguf, "attention.head_count"),
          n_head_kv: positive(gguf, "attention.head_count_kv"), head_dim: head_dim,
          index_n_head: positive(gguf, "attention.indexer.head_count"),
          index_head_dim: positive(gguf, "attention.indexer.key_length"),
          indexer_top_k: top_k, compress_ratio: ratio, rope_dim: positive(gguf, "rope.dimension_count"),
          rope_freq_base: freq, rms_eps: @eps)
      end

      private def positive(gguf : GGUFFile, suffix : String) : Int32
        key = "qwen4exp.#{suffix}"
        value = gguf.get_int(key)
        unless value && value.in?(1..Int32::MAX)
          raise ArgumentError.new("Invalid Qwen4 metadata #{key}")
        end
        value.to_i32
      end
    end
  end
{% end %}
