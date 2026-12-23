{% if flag?(:scene_pivot_trace) %}
  require "../../../../../scripts/scene_pivot_tap"
{% end %}
{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "./attention_preprocess"
  require "./block_ops"
  require "./quantized_weights"
  require "../../../video/metal_attention"

  module ML::Ideogram46::Metal
    # One denoiser block for a single unpadded sequence. The caller supplies
    # one AdaLN embedding and [text, image] MRoPE position IDs.
    class TextToImageBlock
      HIDDEN    =  4608
      HEADS     =    18
      HEAD_DIM  =   256
      MLP_DIM   = 12288
      ADALN_DIM =   512

      private QUERY_TILED_ATTENTION_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/attention_query_tiled.metal") }}
      private ORDERED_LONG_ATTENTION_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/attention_querypair16.metal") }}
      private DIRECT_LONG_ATTENTION_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/attention_querypair16_direct.metal") }}

      private alias DType = ML::GGUF::SafeTensorDType
      private alias Checkpoint = ML::Video::CheckpointFile
      private alias View = QuantizedProjection::View
      private alias BF16View = BF16Projection::View
      private alias F32View = AttentionPreprocess::F32View

      # Reuse across layers and denoising steps in one serial command stream.
      # The caller retains this workspace until all commands finish.
      class Workspace
        getter tokens : Int32
        getter? query_tiled_attention : Bool
        getter? ordered_long_attention : Bool
        getter? direct_long_attention : Bool
        getter? fused_gate_up : Bool
        getter? long_projections : Bool
        getter modulation : ML::MetalBuffer
        getter qkv : ML::MetalBuffer
        getter q : ML::MetalBuffer
        getter k : ML::MetalBuffer
        getter v : ML::MetalBuffer
        getter temporary : ML::MetalBuffer
        getter residual : ML::MetalBuffer
        getter gate : ML::MetalBuffer
        getter up : ML::MetalBuffer
        getter activated : ML::MetalBuffer
        @buffers = [] of ML::MetalBuffer

        def self.use_direct_attention?(ordered_long : Bool, setting : String? = ENV["IDEOGRAM46_ATTENTION_LONG_DIRECT"]?) : Bool
          ordered_long && (setting.nil? || setting == "1")
        end

        def initialize(@tokens : Int32, *, long_text_to_image : Bool = false)
          unless tokens > 0 && tokens <= Int32::MAX // (3 * HIDDEN)
            raise ArgumentError.new("Invalid Ideogram block token count")
          end
          @query_tiled_attention = (1024..1536).includes?(tokens) &&
                                   ENV["IDEOGRAM46_ATTENTION_QUERY_TILE"]? == "1" &&
                                   ML::Metal::Device.instance.name == "Apple M2 Max"
          @ordered_long_attention = long_text_to_image && (4097..4608).includes?(tokens) &&
                                    ENV["IDEOGRAM46_ATTENTION_LONG_ORDERED"]? == "1" &&
                                    ML::Metal::Device.instance.name == "Apple M2 Max"
          @direct_long_attention = Workspace.use_direct_attention?(@ordered_long_attention)
          # long_text_to_image is supplied only for 1024x1024 without reference
          # images, so the image portion contains exactly 4096 rows.
          @long_projections = @ordered_long_attention &&
                              ENV["IDEOGRAM46_NF4_LONG_PROJECTIONS"]? == "1" &&
                              ENV["IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS"]? == "1" &&
                              ENV["IDEOGRAM46_NF4_WIDE"]? == "1"
          @fused_gate_up = ((1089..1152).includes?(tokens) || @long_projections) &&
                           ENV["IDEOGRAM46_NF4_FUSED_GATE_UP"]? != "0" &&
                           ENV["IDEOGRAM46_NF4_CONTIGUOUS_FRAGMENTS"]? == "1" &&
                           ENV["IDEOGRAM46_NF4_WIDE"]? == "1" &&
                           ML::Metal::Device.instance.name == "Apple M2 Max"
          hidden_bytes = tokens.to_i64 * HIDDEN * sizeof(Float32)
          mlp_bytes = tokens.to_i64 * MLP_DIM * sizeof(Float32)
          @modulation, @qkv, @q, @k, @v, @temporary, @residual, @gate, @up, @activated = allocate(
            4_i64 * HIDDEN * sizeof(Float32), tokens.to_i64 * 3 * HIDDEN * sizeof(UInt16),
            hidden_bytes, hidden_bytes, hidden_bytes, hidden_bytes, hidden_bytes, mlp_bytes, mlp_bytes, mlp_bytes)
        end

        def release : Nil
          @buffers.each(&.release)
        end

        private def allocate(*sizes : Int64) : Array(ML::MetalBuffer)
          sizes.each { |bytes| @buffers << ML::MetalBuffer.new(bytes) }
          @buffers
        rescue ex
          @buffers.each(&.release)
          raise ex
        end
      end

      private def initialize(@quantized : Array(QuantizedWeights), @dense : Array(ML::MetalBuffer),
                             @packed_modulation : QuantizedWeights?, @dense_modulation : ML::MetalBuffer?)
      end

      def self.load(model_dir : String, layer : Int32) : self
        raise ArgumentError.new("Ideogram 4.6 layer index is outside 0...34") unless (0...34).includes?(layer)
        index = File.join(model_dir, "transformer", "diffusion_pytorch_model.safetensors.index.json")
        weight_map = JSON.parse(File.read(index))["weight_map"].as_h
        shards = {} of String => Checkpoint
        dense = [] of ML::MetalBuffer
        quantized = [] of QuantizedWeights
        prefix = "layers.#{layer}"
        packed_modulation = nil
        dense_modulation = nil
        begin
          { {"attention.qkv", HIDDEN, 3 * HIDDEN}, {"attention.o", HIDDEN, HIDDEN},
           {"feed_forward.w1", HIDDEN, MLP_DIM}, {"feed_forward.w2", MLP_DIM, HIDDEN},
           {"feed_forward.w3", HIDDEN, MLP_DIM} }.each do |name, input_dim, output_dim|
            projection = "#{prefix}.#{name}"
            path = shard_path(index, weight_map, "#{projection}.weight")
            quantized << QuantizedWeights.load(path, projection, input_dim, output_dim)
          end
          modulation_name = "#{prefix}.adaln_modulation"
          path = shard_path(index, weight_map, "#{modulation_name}.weight")
          shard = shards[path] ||= Checkpoint.new(path, allow_packed: true)
          info = shard.tensors["#{modulation_name}.weight"]
          if info.dtype.bf16?
            dense_modulation = load_bf16(shard, info.name, [4_i64 * HIDDEN, ADALN_DIM.to_i64])
          else
            packed_modulation = QuantizedWeights.load(path, modulation_name, ADALN_DIM, 4 * HIDDEN)
          end
          { {"adaln_modulation.bias", [4_i64 * HIDDEN]}, {"attention.norm_q.weight", [HEAD_DIM.to_i64]},
           {"attention.norm_k.weight", [HEAD_DIM.to_i64]}, {"attention_norm1.weight", [HIDDEN.to_i64]},
           {"attention_norm2.weight", [HIDDEN.to_i64]}, {"ffn_norm1.weight", [HIDDEN.to_i64]},
           {"ffn_norm2.weight", [HIDDEN.to_i64]} }.each do |suffix, shape|
            name = "#{prefix}.#{suffix}"
            path = shard_path(index, weight_map, name)
            shard = shards[path] ||= Checkpoint.new(path, allow_packed: true)
            dense << load_bf16(shard, name, shape)
          end
          new(quantized, dense, packed_modulation, dense_modulation)
        rescue ex
          quantized.each(&.release)
          dense.each(&.release)
          packed_modulation.try(&.release)
          dense_modulation.try(&.release)
          raise ex
        ensure
          shards.each_value(&.close)
        end
      end

      def encode(encoder : ML::Metal::ComputeEncoder, input : ML::MetalBuffer,
                 adaln : ML::MetalBuffer, positions : ML::MetalBuffer,
                 output : ML::MetalBuffer, work : Workspace, *, tiled_attention : Bool = false,
                 scene_layer : Int32 = -1) : Nil
        tokens = work.tokens
        {% if flag?(:scene_pivot_trace) %}
          if ScenePivotTap.active && scene_layer == 0
            ScenePivotTap.active.not_nil!.capture(encoder, input, tokens - 1024, 0, HIDDEN)
          end
        {% end %}
        long_projections = work.long_projections? && !tiled_attention
        qkv, out, w1, w2, w3 = @quantized
        mod_bias, norm_q, norm_k, attn_norm1, attn_norm2, ffn_norm1, ffn_norm2 = @dense
        ops = ML::Video::MetalOps
        if packed_modulation = @packed_modulation
          mod_view = View.new(work.modulation)
          packed_modulation.encode(encoder, View.new(adaln), mod_view, 1)
          BlockOps.add_bias(encoder, mod_view, View.new(mod_bias), 1, 4 * HIDDEN)
        else
          ops.linear(encoder, adaln, @dense_modulation.not_nil!, mod_bias, work.modulation, 1, ADALN_DIM, 4 * HIDDEN,
            ML::Video::WeightDType::BF16, ML::Video::WeightDType::BF16)
        end

        scratch = View.new(work.temporary)
        residual = View.new(work.residual)
        BlockOps.normalize_scale(encoder, View.new(input), View.new(attn_norm1), modulation(work, 0), scratch, tokens, HIDDEN)
        qkv.encode(encoder, scratch, View.new(work.qkv), tokens, bf16_output: true, long_projections: long_projections)
        unless AttentionPreprocess.encode(encoder, BF16View.new(work.qkv), BF16View.new(norm_q), BF16View.new(norm_k),
                 positions, F32View.new(work.q), F32View.new(work.k), F32View.new(work.v), tokens)
          raise "Ideogram attention preprocessing requires Apple SIMD groups"
        end
        {% if flag?(:scene_pivot_trace) %}
          ScenePivotTap.active.try(&.qk(encoder, work.q, work.k, tokens - 1024, scene_layer, HIDDEN))
        {% end %}
        # A single unpadded sample has one segment ID, so all keys are visible.
        if tiled_attention
          ops.attention_tiled(encoder, work.q, work.k, work.v, work.temporary, tokens, tokens, HEADS, HEAD_DIM)
        elsif work.ordered_long_attention? || work.query_tiled_attention?
          encode_query_tiled_attention(encoder, work)
        else
          ops.attention(encoder, work.q, work.k, work.v, work.temporary, tokens, tokens, HEADS, HEAD_DIM)
        end
        BlockOps.round_activation(encoder, scratch, tokens * HIDDEN)
        attention_output = View.new(work.q)
        out.encode(encoder, scratch, attention_output, tokens, long_projections: long_projections)
        {% if flag?(:scene_pivot_trace) %}
          if tap = ScenePivotTap.active
            tap.branch(encoder, work.q, tokens - 1024, scene_layer, "attn", HIDDEN)
            tap.capture(encoder, work.q, tokens - 1024, 1 + 4 * scene_layer, HIDDEN)
          end
        {% end %}
        BlockOps.normalize_residual(encoder, attention_output, View.new(attn_norm2), modulation(work, 1),
          View.new(input), residual, tokens, HIDDEN)

        {% if flag?(:scene_pivot_trace) %}
          ScenePivotTap.active.try(&.capture(encoder, work.residual, tokens - 1024, 2 + 4 * scene_layer, HIDDEN))
        {% end %}
        BlockOps.normalize_scale(encoder, residual, View.new(ffn_norm1), modulation(work, 2), scratch, tokens, HIDDEN)
        activated = View.new(work.activated)
        unless work.fused_gate_up? && w1.encode_fused_gate_up(encoder, w3, scratch, activated, tokens,
                 long_projections: long_projections)
          gate, up = View.new(work.gate), View.new(work.up)
          w1.encode(encoder, scratch, gate, tokens, long_projections: long_projections)
          w3.encode(encoder, scratch, up, tokens, long_projections: long_projections)
          BlockOps.swiglu(encoder, gate, up, activated, tokens * MLP_DIM)
        end
        w2.encode(encoder, activated, scratch, tokens, long_projections: long_projections)
        {% if flag?(:scene_pivot_trace) %}
          if tap = ScenePivotTap.active
            tap.branch(encoder, work.temporary, tokens - 1024, scene_layer, "ffn", HIDDEN)
            tap.capture(encoder, work.temporary, tokens - 1024, 3 + 4 * scene_layer, HIDDEN)
          end
        {% end %}
        BlockOps.normalize_residual(encoder, scratch, View.new(ffn_norm2), modulation(work, 3), residual,
          View.new(output), tokens, HIDDEN)
        {% if flag?(:scene_pivot_trace) %}
          ScenePivotTap.active.try(&.capture(encoder, output, tokens - 1024, 4 + 4 * scene_layer, HIDDEN))
        {% end %}
      end

      def release : Nil
        @quantized.each(&.release)
        @dense.each(&.release)
        @packed_modulation.try(&.release)
        @dense_modulation.try(&.release)
      end

      private def modulation(work : Workspace, chunk : Int32) : View
        bytes = HIDDEN.to_i64 * sizeof(Float32)
        View.new(work.modulation, chunk * bytes, bytes)
      end

      private def encode_query_tiled_attention(encoder : ML::Metal::ComputeEncoder, work : Workspace) : Nil
        name, source, rows_per_group = if work.direct_long_attention?
                                         {"ideogram46_attention_querypair16_direct_f32", DIRECT_LONG_ATTENTION_SOURCE, 16}
                                       elsif work.ordered_long_attention?
                                         {"ideogram46_attention_querypair16_f32", ORDERED_LONG_ATTENTION_SOURCE, 16}
                                       elsif ENV["IDEOGRAM46_ATTENTION_QUERY8"]? == "1"
                                         {"ideogram46_attention_query_tiled_query8_f32",
                                          "#define IDEOGRAM_ATTENTION_QUERY8 1\n" + QUERY_TILED_ATTENTION_SOURCE, 8}
                                       else
                                         {"ideogram46_attention_query_tiled_f32", QUERY_TILED_ATTENTION_SOURCE, 4}
                                       end
        kernel = ML::Metal::PipelineCache.get_or_compile(name, source)
        tokens = work.tokens
        encoder.set_pipeline(kernel)
        encoder.set_buffer(work.q, 0).set_buffer(work.k, 1).set_buffer(work.v, 2)
        encoder.set_buffer(work.temporary, 3, ML::Metal::BufferAccess::Write)
        encoder.set_value(tokens.to_u32, 4).set_value(tokens.to_u32, 5)
        encoder.set_value(HEADS.to_u32, 6).set_value(HEAD_DIM.to_u32, 7)
        encoder.set_value(1.0_f32 / Math.sqrt(HEAD_DIM.to_f32), 8)
        groups = ((tokens + rows_per_group - 1) // rows_per_group) * HEADS
        encoder.dispatch_threadgroups({groups, 1, 1}, {Math.min(rows_per_group, 8) * 32, 1, 1})
      end

      private def self.load_bf16(shard : Checkpoint, name : String, shape : Array(Int64)) : ML::MetalBuffer
        info = shard.tensors[name]? || raise ArgumentError.new("Missing Ideogram tensor #{name}")
        unless info.dtype == DType::BF16 && info.shape == shape
          raise ArgumentError.new("Wrong Ideogram tensor shape or dtype for #{name}")
        end
        buffer = ML::MetalBuffer.new(info.data_bytes)
        begin
          shard.copy_raw(info, Bytes.new(buffer.contents.as(UInt8*), info.data_bytes.to_i32))
        rescue ex
          buffer.release
          raise ex
        end
        buffer
      end

      private def self.shard_path(index : String, weights : Hash(String, JSON::Any), name : String) : String
        shard = weights[name]?.try(&.as_s?) || raise ArgumentError.new("Missing Ideogram weight mapping #{name}")
        unless File.basename(shard) == shard && shard.ends_with?(".safetensors")
          raise ArgumentError.new("Invalid Ideogram weight shard for #{name}")
        end
        File.join(File.dirname(index), shard)
      end
    end
  end
{% end %}
