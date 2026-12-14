require "json"
require "../../../metal/dispatch"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "./block_ops"
  require "./quantized_weights"
  require "../../../video/checkpoint"
{% end %}

module ML::Ideogram46::Metal
  class DenoiserBoundary
    HIDDEN     =  4_608
    LLM_DIM    = 53_248
    LATENT_DIM =    128
    ADALN_DIM  =    512
    REF_DIM    =    512

    REFERENCE_TOKENS          =    256
    REFERENCE_GRID            =     16
    MAX_REFERENCE_IMAGES      =      3
    IMAGE_POSITION_OFFSET     = 65_536
    REFERENCE_POSITION_STRIDE = REFERENCE_GRID + 1

    def self.reference_tokens_from_rows(rows : Int64) : Int32
      maximum = MAX_REFERENCE_IMAGES.to_i64 * REFERENCE_TOKENS
      unless rows > 0 && rows <= maximum && rows % REFERENCE_TOKENS == 0
        raise ArgumentError.new("Invalid Ideogram reference feature extent")
      end
      rows.to_i32
    end

    # The packed sequence is [text, zero to three ordered 16x16 references, output image].
    # Keep this layout host-visible so token positions and indicator roles have
    # a CPU regression even when Metal is not dispatched.
    record TokenLayout, text_tokens : Int32, reference_tokens : Int32, image_tokens : Int32 do
      def initialize(@text_tokens : Int32, @reference_tokens : Int32, @image_tokens : Int32)
        unless text_tokens > 0 && image_tokens > 0 &&
               reference_tokens >= 0 && reference_tokens <= MAX_REFERENCE_IMAGES * REFERENCE_TOKENS &&
               reference_tokens % REFERENCE_TOKENS == 0 &&
               text_tokens.to_i64 + reference_tokens + image_tokens <= Int32::MAX
          raise ArgumentError.new("Invalid Ideogram denoiser token layout")
        end
      end

      def reference_start : Int32
        text_tokens
      end

      def output_start : Int32
        text_tokens + reference_tokens
      end

      def total_tokens : Int32
        output_start + image_tokens
      end

      def image_indicator_row(token : Int32) : Int32
        validate_token!(token)
        token >= output_start ? 1 : 0
      end

      def reference_indicator_row(token : Int32) : Int32
        validate_token!(token)
        token >= reference_start && token < output_start ? 1 : 0
      end

      def position_ids(image_grid_width : Int32) : Array(Int32)
        unless image_grid_width > 0 && image_grid_width <= image_tokens && image_tokens % image_grid_width == 0
          raise ArgumentError.new("Invalid Ideogram output image grid")
        end
        unless total_tokens.to_i64 * 3 <= Int32::MAX
          raise ArgumentError.new("Ideogram position extent is too large")
        end

        Array(Int32).new(total_tokens * 3) do |index|
          token, axis = index.divmod(3)
          if token < text_tokens
            token
          elsif token < output_start
            reference_index = token - reference_start
            reference_image, reference_token = reference_index.divmod(REFERENCE_TOKENS)
            row, column = reference_token.divmod(REFERENCE_GRID)
            # The upstream Qwen-VL mRoPE layout reserves one position for each
            # virtual vision_start token, then advances by the reference grid's
            # maximum side. For the native 16x16 donor geometry, each image's
            # position base is therefore 17 positions after the previous one.
            image_offset = reference_image * REFERENCE_POSITION_STRIDE
            {text_tokens + image_offset,
             text_tokens + image_offset + row,
             text_tokens + image_offset + column}[axis]
          else
            row, column = (token - output_start).divmod(image_grid_width)
            IMAGE_POSITION_OFFSET + {0, row, column}[axis]
          end
        end
      end

      private def validate_token!(token : Int32) : Nil
        raise ArgumentError.new("Ideogram token index is outside the sequence") unless token >= 0 && token < total_tokens
      end
    end

    # Token-major Float32 storage. Model-facing values in these buffers are
    # rounded to BF16 at the same boundaries as the upstream transformer.
    record F32View, buffer : ML::MetalBuffer, offset : Int64 = 0_i64, length : Int64? = nil do
      def validate!(bytes : Int64, label : String) : Nil
        unless buffer.valid? && offset >= 0 && offset % sizeof(Float32) == 0 &&
               bytes >= 0 && offset <= buffer.size && bytes <= buffer.size - offset &&
               (!length || (length.not_nil! >= 0 && bytes <= length.not_nil! &&
               length.not_nil! <= buffer.size - offset))
          raise ArgumentError.new("Invalid Ideogram boundary #{label} view")
        end
      end

      # Both views must pass validate! before checking aliasing.
      def overlaps?(bytes : Int64, other : F32View, other_bytes : Int64) : Bool
        buffer == other.buffer && offset < other.offset + other_bytes &&
          other.offset < offset + bytes
      end
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      private alias Checkpoint = ML::Video::CheckpointFile
      private alias Tensor = ML::Video::CheckpointTensor
      private alias DType = ML::GGUF::SafeTensorDType
      private alias View = QuantizedProjection::View

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/denoiser_boundary.metal") }}
      private THREADS = 256

      # Per-request scratch. It is reusable across Euler steps; the caller owns
      # it until every command that references it has completed.
      class Workspace
        getter text_tokens : Int32
        getter reference_tokens : Int32
        getter image_tokens : Int32
        getter token_layout : TokenLayout
        getter llm_normalized : ML::MetalBuffer
        getter latents_bf16 : ML::MetalBuffer
        getter reference_bf16 : ML::MetalBuffer
        getter timestep_embedding : ML::MetalBuffer
        getter timestep_hidden : ML::MetalBuffer
        getter timestep_condition : ML::MetalBuffer
        getter adaln_silu : ML::MetalBuffer
        getter final_modulation : ML::MetalBuffer
        getter final_scale : ML::MetalBuffer
        getter final_input : ML::MetalBuffer

        @buffers = [] of ML::MetalBuffer
        @released = false

        def initialize(text_tokens : Int32, image_tokens : Int32, reference_tokens : Int32 = 0)
          @token_layout = TokenLayout.new(text_tokens, reference_tokens, image_tokens)
          @text_tokens = text_tokens
          @reference_tokens = reference_tokens
          @image_tokens = image_tokens
          total_tokens = token_layout.total_tokens.to_i64
          unless total_tokens * HIDDEN <= Int32::MAX && text_tokens.to_i64 * LLM_DIM <= Int32::MAX &&
                 image_tokens.to_i64 * HIDDEN <= Int32::MAX && reference_tokens.to_i64 * REF_DIM <= Int32::MAX
            raise ArgumentError.new("Invalid Ideogram boundary workspace extent")
          end

          allocated = allocate_f32(
            text_tokens.to_i64 * LLM_DIM, image_tokens.to_i64 * LATENT_DIM,
            Math.max(reference_tokens.to_i64 * REF_DIM, 1_i64),
            HIDDEN, HIDDEN, HIDDEN, ADALN_DIM, HIDDEN, HIDDEN,
            image_tokens.to_i64 * HIDDEN
          )
          @buffers = allocated
          @llm_normalized, @latents_bf16, @reference_bf16, @timestep_embedding, @timestep_hidden,
            @timestep_condition, @adaln_silu, @final_modulation, @final_scale,
            @final_input = allocated
        end

        def release : Nil
          return if @released
          @released = true
          @buffers.each(&.release)
        end

        def released? : Bool
          @released
        end

        private def allocate_f32(*elements : Int64) : Array(ML::MetalBuffer)
          buffers = [] of ML::MetalBuffer
          begin
            elements.each do |count|
              unless count > 0 && count <= Int32::MAX && count <= Int64::MAX // sizeof(Float32)
                raise ArgumentError.new("Ideogram boundary workspace exceeds the supported extent")
              end
              buffers << ML::MetalBuffer.new(count * sizeof(Float32))
            end
          rescue ex
            buffers.each(&.release)
            raise ex
          end
          buffers
        end
      end

      private def initialize(@weights : Hash(String, QuantizedWeights),
                             @dense : Hash(String, ML::MetalBuffer))
        @released = false
      end

      def self.available? : Bool
        true
      end

      def self.load(model_dir : String) : self
        ML::Metal::Device.init!
        index = File.join(model_dir, "transformer", "diffusion_pytorch_model.safetensors.index.json")
        weight_map = JSON.parse(File.read(index))["weight_map"].as_h
        shards = {} of String => Checkpoint
        weights = {} of String => QuantizedWeights
        dense = {} of String => ML::MetalBuffer
        begin
          {
            {"input_proj", LATENT_DIM, HIDDEN},
            {"ref_latent_proj", REF_DIM, HIDDEN},
            {"llm_cond_proj", LLM_DIM, HIDDEN},
            {"t_embedding.mlp_in", HIDDEN, HIDDEN},
            {"t_embedding.mlp_out", HIDDEN, HIDDEN},
            {"adaln_proj", HIDDEN, ADALN_DIM},
            {"final_layer.adaln_modulation", ADALN_DIM, HIDDEN},
            {"final_layer.linear", HIDDEN, LATENT_DIM},
          }.each do |name, in_dim, out_dim|
            path = shard_path(index, weight_map, "#{name}.weight")
            weights[name] = QuantizedWeights.load(path, name, in_dim, out_dim)
          end

          {
            {"input_proj.bias", [HIDDEN.to_i64]},
            {"ref_latent_proj.bias", [HIDDEN.to_i64]},
            {"llm_cond_proj.bias", [HIDDEN.to_i64]},
            {"t_embedding.mlp_in.bias", [HIDDEN.to_i64]},
            {"t_embedding.mlp_out.bias", [HIDDEN.to_i64]},
            {"adaln_proj.bias", [ADALN_DIM.to_i64]},
            {"final_layer.adaln_modulation.bias", [HIDDEN.to_i64]},
            {"final_layer.linear.bias", [LATENT_DIM.to_i64]},
            {"llm_cond_norm.weight", [LLM_DIM.to_i64]},
            {"embed_image_indicator.weight", [2_i64, HIDDEN.to_i64]},
            {"reference_latent_indicator.weight", [2_i64, HIDDEN.to_i64]},
          }.each do |name, shape|
            path = shard_path(index, weight_map, name)
            shard = shards[path] ||= Checkpoint.new(path, allow_packed: true)
            dense[name] = load_bf16(shard, name, shape)
          end

          new(weights, dense)
        rescue ex
          weights.each_value(&.release)
          dense.each_value(&.release)
          raise ex
        ensure
          shards.each_value(&.close)
        end
      end

      def encode_input(encoder : ML::Metal::ComputeEncoder, text_f32 : F32View,
                       latents_f32 : F32View, timestep : Float32, hidden_out_f32 : F32View,
                       adaln_out_f32 : F32View, workspace : Workspace,
                       reference_f32 : F32View? = nil) : Nil
        ensure_live!(workspace)
        raise ArgumentError.new("Ideogram timestep must be finite") unless timestep.finite?

        text_tokens = workspace.text_tokens
        reference_tokens = workspace.reference_tokens
        image_tokens = workspace.image_tokens
        total_tokens = workspace.token_layout.total_tokens
        text_bytes = checked_bytes(text_tokens.to_i64 * LLM_DIM, "text features")
        image_latent_bytes = checked_bytes(image_tokens.to_i64 * LATENT_DIM, "image latents")
        hidden_bytes = checked_bytes(total_tokens.to_i64 * HIDDEN, "hidden states")
        text_hidden_bytes = checked_bytes(text_tokens.to_i64 * HIDDEN, "text hidden states")
        reference_feature_bytes = reference_tokens > 0 ? checked_bytes(reference_tokens.to_i64 * REF_DIM, "reference features") : 0_i64
        reference_hidden_bytes = reference_tokens > 0 ? checked_bytes(reference_tokens.to_i64 * HIDDEN, "reference hidden states") : 0_i64
        image_hidden_bytes = checked_bytes(image_tokens.to_i64 * HIDDEN, "image hidden states")
        adaln_bytes = checked_bytes(ADALN_DIM, "AdaLN output")
        if reference_tokens == 0
          raise ArgumentError.new("Reference features provided without reference tokens") if reference_f32
        else
          raise ArgumentError.new("Missing Ideogram reference features") unless reference_f32
        end
        text_f32.validate!(text_bytes, "text features")
        latents_f32.validate!(image_latent_bytes, "image latents")
        if reference = reference_f32
          reference.validate!(reference_feature_bytes, "reference features")
        end
        hidden_out_f32.validate!(hidden_bytes, "hidden output")
        adaln_out_f32.validate!(adaln_bytes, "AdaLN output")
        ensure_distinct!(hidden_out_f32, hidden_bytes, text_f32, text_bytes, "hidden output and text features")
        ensure_distinct!(hidden_out_f32, hidden_bytes, latents_f32, image_latent_bytes, "hidden output and image latents")
        ensure_distinct!(adaln_out_f32, adaln_bytes, text_f32, text_bytes, "AdaLN output and text features")
        ensure_distinct!(adaln_out_f32, adaln_bytes, latents_f32, image_latent_bytes, "AdaLN output and image latents")
        if reference = reference_f32
          ensure_distinct!(hidden_out_f32, hidden_bytes, reference, reference_feature_bytes, "hidden output and reference features")
          ensure_distinct!(adaln_out_f32, adaln_bytes, reference, reference_feature_bytes, "AdaLN output and reference features")
        end
        ensure_distinct!(adaln_out_f32, adaln_bytes, hidden_out_f32, hidden_bytes, "AdaLN and hidden outputs")

        normalized_text = F32View.new(workspace.llm_normalized)
        encode_llm_rms_norm(encoder, text_f32, normalized_text, View.new(@dense["llm_cond_norm.weight"]), text_tokens)

        text_hidden = F32View.new(hidden_out_f32.buffer, hidden_out_f32.offset, text_hidden_bytes)
        @weights["llm_cond_proj"].encode(encoder, view(normalized_text), view(text_hidden), text_tokens)
        BlockOps.add_bias(encoder, view(text_hidden), View.new(@dense["llm_cond_proj.bias"]), text_tokens, HIDDEN)

        if reference = reference_f32
          reference_hidden = F32View.new(hidden_out_f32.buffer,
            hidden_out_f32.offset + text_hidden_bytes, reference_hidden_bytes)
          reference_bf16 = F32View.new(workspace.reference_bf16)
          encode_copy_bf16(encoder, reference, reference_bf16, reference_tokens * REF_DIM)
          @weights["ref_latent_proj"].encode(encoder, view(reference_bf16), view(reference_hidden),
            reference_tokens)
          BlockOps.add_bias(encoder, view(reference_hidden), View.new(@dense["ref_latent_proj.bias"]),
            reference_tokens, HIDDEN)
        end

        image_offset = text_hidden_bytes + reference_hidden_bytes
        image_hidden = F32View.new(hidden_out_f32.buffer,
          hidden_out_f32.offset + image_offset, image_hidden_bytes)
        latents_bf16 = F32View.new(workspace.latents_bf16)
        encode_copy_bf16(encoder, latents_f32, latents_bf16, image_tokens * LATENT_DIM)
        @weights["input_proj"].encode(encoder, view(latents_bf16), view(image_hidden), image_tokens)
        BlockOps.add_bias(encoder, view(image_hidden), View.new(@dense["input_proj.bias"]), image_tokens, HIDDEN)

        encode_timestep_embedding(encoder, timestep, adaln_out_f32, workspace)
        encode_add_indicators(encoder, hidden_out_f32, text_tokens, reference_tokens, total_tokens, hidden_bytes)
      end

      def encode_output(encoder : ML::Metal::ComputeEncoder, hidden_f32 : F32View,
                        adaln_f32 : F32View, velocity_image_f32 : F32View,
                        workspace : Workspace) : Nil
        ensure_live!(workspace)
        output_start = workspace.token_layout.output_start
        image_tokens = workspace.image_tokens
        total_tokens = workspace.token_layout.total_tokens
        hidden_bytes = checked_bytes(total_tokens.to_i64 * HIDDEN, "hidden states")
        image_hidden_bytes = checked_bytes(image_tokens.to_i64 * HIDDEN, "image hidden states")
        adaln_bytes = checked_bytes(ADALN_DIM, "AdaLN input")
        velocity_bytes = checked_bytes(image_tokens.to_i64 * LATENT_DIM, "velocity output")
        hidden_f32.validate!(hidden_bytes, "hidden input")
        adaln_f32.validate!(adaln_bytes, "AdaLN input")
        velocity_image_f32.validate!(velocity_bytes, "velocity output")
        ensure_distinct!(velocity_image_f32, velocity_bytes, hidden_f32, hidden_bytes, "velocity output and hidden input")
        ensure_distinct!(velocity_image_f32, velocity_bytes, adaln_f32, adaln_bytes, "velocity output and AdaLN input")

        adaln_silu = F32View.new(workspace.adaln_silu)
        encode_silu(encoder, adaln_f32, adaln_silu, ADALN_DIM)
        modulation = F32View.new(workspace.final_modulation)
        @weights["final_layer.adaln_modulation"].encode(encoder, view(adaln_silu), view(modulation), 1)
        BlockOps.add_bias(encoder, view(modulation), View.new(@dense["final_layer.adaln_modulation.bias"]), 1, HIDDEN)
        scale = F32View.new(workspace.final_scale)
        encode_final_scale(encoder, modulation, scale)

        final_input = F32View.new(workspace.final_input)
        image_offset = output_start.to_i64 * HIDDEN * sizeof(Float32)
        image_hidden = F32View.new(hidden_f32.buffer, hidden_f32.offset + image_offset, image_hidden_bytes)
        encode_final_norm_scale(encoder, image_hidden, scale, final_input, image_tokens)

        @weights["final_layer.linear"].encode(encoder, view(final_input), view(velocity_image_f32), image_tokens)
        BlockOps.add_bias(encoder, view(velocity_image_f32), View.new(@dense["final_layer.linear.bias"]), image_tokens, LATENT_DIM)
      end

      def release : Nil
        return if @released
        @released = true
        @weights.each_value(&.release)
        @dense.each_value(&.release)
      end

      private def ensure_live!(workspace : Workspace) : Nil
        raise ArgumentError.new("Ideogram boundary has been released") if @released
        raise ArgumentError.new("Ideogram boundary workspace has been released") if workspace.released?
      end

      private def encode_timestep_embedding(encoder : ML::Metal::ComputeEncoder, timestep : Float32,
                                            adaln_out_f32 : F32View, workspace : Workspace) : Nil
        embedding = F32View.new(workspace.timestep_embedding)
        embedding_bytes = checked_bytes(HIDDEN, "timestep embedding")
        embedding.validate!(embedding_bytes, "timestep embedding")
        pipeline = boundary_pipeline("ideogram46_boundary_timestep_embedding")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(embedding.buffer, 0, ML::Metal::BufferAccess::Write, length: embedding_bytes)
        encoder.set_value(timestep, 1)
        encoder.dispatch_1d(HIDDEN, THREADS)

        hidden = F32View.new(workspace.timestep_hidden)
        condition = F32View.new(workspace.timestep_condition)
        hidden.validate!(embedding_bytes, "timestep hidden")
        condition.validate!(embedding_bytes, "timestep condition")
        @weights["t_embedding.mlp_in"].encode(encoder, view(embedding), view(hidden), 1)
        BlockOps.add_bias(encoder, view(hidden), View.new(@dense["t_embedding.mlp_in.bias"]), 1, HIDDEN)
        encode_silu(encoder, hidden, hidden, HIDDEN)

        @weights["t_embedding.mlp_out"].encode(encoder, view(hidden), view(condition), 1)
        BlockOps.add_bias(encoder, view(condition), View.new(@dense["t_embedding.mlp_out.bias"]), 1, HIDDEN)

        adaln_out_f32.validate!(checked_bytes(ADALN_DIM, "AdaLN output"), "AdaLN output")
        @weights["adaln_proj"].encode(encoder, view(condition), view(adaln_out_f32), 1)
        BlockOps.add_bias(encoder, view(adaln_out_f32), View.new(@dense["adaln_proj.bias"]), 1, ADALN_DIM)
        encode_silu(encoder, adaln_out_f32, adaln_out_f32, ADALN_DIM)
      end

      private def encode_llm_rms_norm(encoder : ML::Metal::ComputeEncoder, input : F32View,
                                      output : F32View, gamma : View, tokens : Int32) : Nil
        bytes = checked_bytes(tokens.to_i64 * LLM_DIM, "LLM RMSNorm")
        input.validate!(bytes, "LLM RMSNorm input")
        output.validate!(bytes, "LLM RMSNorm output")
        pipeline = boundary_pipeline("ideogram46_boundary_llm_rms_norm")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(input.buffer, 0, offset: input.offset, length: bytes)
        encoder.set_buffer(gamma.buffer, 1, length: LLM_DIM.to_i64 * sizeof(UInt16))
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset, length: bytes)
        encoder.set_value(tokens.to_u32, 3)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {THREADS, 1, 1})
      end

      private def encode_add_indicators(encoder : ML::Metal::ComputeEncoder, hidden : F32View,
                                        text_tokens : Int32, reference_tokens : Int32,
                                        total_tokens : Int32, bytes : Int64) : Nil
        pipeline = boundary_pipeline("ideogram46_boundary_add_indicators")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(hidden.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: hidden.offset, length: bytes)
        encoder.set_buffer(@dense["embed_image_indicator.weight"], 1,
          length: 2_i64 * HIDDEN * sizeof(UInt16))
        encoder.set_buffer(@dense["reference_latent_indicator.weight"], 2,
          length: 2_i64 * HIDDEN * sizeof(UInt16))
        encoder.set_value(text_tokens.to_u32, 3)
        encoder.set_value(reference_tokens.to_u32, 4)
        encoder.set_value(total_tokens.to_u32, 5)
        encoder.dispatch_1d(total_tokens * HIDDEN, THREADS)
      end

      private def encode_silu(encoder : ML::Metal::ComputeEncoder, input : F32View,
                              output : F32View, count : Int32) : Nil
        bytes = checked_bytes(count.to_i64, "SiLU")
        input.validate!(bytes, "SiLU input")
        output.validate!(bytes, "SiLU output")
        pipeline = boundary_pipeline("ideogram46_boundary_silu")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(input.buffer, 0, offset: input.offset, length: bytes)
        overlapping = input.overlaps?(bytes, output, bytes)
        if overlapping && (input.buffer != output.buffer || input.offset != output.offset)
          raise ArgumentError.new("Ideogram SiLU views must be identical or disjoint")
        end
        access = overlapping ? ML::Metal::BufferAccess::ReadWrite : ML::Metal::BufferAccess::Write
        encoder.set_buffer(output.buffer, 1, access, offset: output.offset, length: bytes)
        encoder.set_value(count.to_u32, 2)
        encoder.dispatch_1d(count, THREADS)
      end

      private def encode_copy_bf16(encoder : ML::Metal::ComputeEncoder, input : F32View,
                                   output : F32View, count : Int32) : Nil
        bytes = checked_bytes(count.to_i64, "BF16 activation copy")
        input.validate!(bytes, "BF16 activation copy input")
        output.validate!(bytes, "BF16 activation copy output")
        ensure_distinct!(output, bytes, input, bytes, "BF16 activation copy")
        pipeline = boundary_pipeline("ideogram46_boundary_copy_bf16")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(input.buffer, 0, offset: input.offset, length: bytes)
        encoder.set_buffer(output.buffer, 1, ML::Metal::BufferAccess::Write, offset: output.offset, length: bytes)
        encoder.set_value(count.to_u32, 2)
        encoder.dispatch_1d(count, THREADS)
      end

      private def encode_final_scale(encoder : ML::Metal::ComputeEncoder, modulation : F32View,
                                     scale : F32View) : Nil
        bytes = checked_bytes(HIDDEN, "final modulation")
        modulation.validate!(bytes, "final modulation")
        scale.validate!(bytes, "final scale")
        pipeline = boundary_pipeline("ideogram46_boundary_scale_from_modulation")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(modulation.buffer, 0, offset: modulation.offset, length: bytes)
        encoder.set_buffer(scale.buffer, 1, ML::Metal::BufferAccess::Write, offset: scale.offset, length: bytes)
        encoder.dispatch_1d(HIDDEN, THREADS)
      end

      private def encode_final_norm_scale(encoder : ML::Metal::ComputeEncoder, input : F32View,
                                          scale : F32View, output : F32View, tokens : Int32) : Nil
        bytes = checked_bytes(tokens.to_i64 * HIDDEN, "final LayerNorm")
        vector_bytes = checked_bytes(HIDDEN, "final scale")
        input.validate!(bytes, "final LayerNorm input")
        scale.validate!(vector_bytes, "final LayerNorm scale")
        output.validate!(bytes, "final LayerNorm output")
        pipeline = boundary_pipeline("ideogram46_boundary_final_norm_scale")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(input.buffer, 0, offset: input.offset, length: bytes)
        encoder.set_buffer(scale.buffer, 1, offset: scale.offset, length: vector_bytes)
        encoder.set_buffer(output.buffer, 2, ML::Metal::BufferAccess::Write, offset: output.offset, length: bytes)
        encoder.set_value(tokens.to_u32, 3)
        encoder.dispatch_threadgroups({tokens, 1, 1}, {THREADS, 1, 1})
      end

      private def boundary_pipeline(name : String) : ML::Metal::ComputePipeline
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= THREADS
          raise "Unsupported Metal SIMD layout for Ideogram boundary operations"
        end
        pipeline
      end

      private def self.load_bf16(shard : Checkpoint, name : String,
                                 shape : Array(Int64)) : ML::MetalBuffer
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

      private def view(view : F32View) : View
        View.new(view.buffer, view.offset, view.length)
      end

      private def checked_bytes(elements : Int64, label : String) : Int64
        unless elements > 0 && elements <= Int32::MAX && elements <= Int64::MAX // sizeof(Float32)
          raise ArgumentError.new("Invalid Ideogram #{label} extent")
        end
        elements * sizeof(Float32)
      end

      private def ensure_distinct!(output : F32View, output_bytes : Int64, input : F32View,
                                   input_bytes : Int64, label : String) : Nil
        if output.overlaps?(output_bytes, input, input_bytes)
          raise ArgumentError.new("Ideogram #{label} must not overlap")
        end
      end
    {% else %}
      class Workspace
        def initialize(text_tokens : Int32, image_tokens : Int32, reference_tokens : Int32 = 0)
          raise "Metal disabled (cpu_only)"
        end

        def release : Nil
        end
      end

      def self.available? : Bool
        false
      end

      def self.load(model_dir : String) : self
        raise "Metal disabled (cpu_only)"
      end

      def release : Nil
      end
    {% end %}
  end
end
