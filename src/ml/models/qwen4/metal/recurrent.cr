require "../cpu/recurrent"
require "./moe"
require "./batch_projection"
require "./session_snapshot"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::GGUF::Qwen4::Metal
    # Encode-only Qwen4 Gated Delta Net. Each block owns its
    # persistent convolution and recurrent state on Metal; callers provide one
    # reusable scratch arena shared by the layer stack.
    class RecurrentBlock
      alias View = ExpertProjection::View

      private PREPARED_DECAY_MIN_TOKENS = 512
      private WIDE_DELTA_TOKENS = 2048

      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen4/recurrent.metal") }}

      getter config : ML::GGUF::Qwen4::Recurrent::Config

      @state : ML::MetalBuffer?
      @verification_state : ML::MetalBuffer? = nil
      @verification_pending = false
      @initialized = false

      def initialize(@config : ML::GGUF::Qwen4::Recurrent::Config)
        ML::Metal::Device.init!
        @state = ML::MetalBuffer.new(state_bytes, ML::StorageMode::Private)
      end

      # Bytes of temporary FP32 storage required by one encode. The persistent
      # per-layer convolution and recurrent state is allocated by this block.
      def workspace_bytes(tokens : Int32 = 1) : Int64
        projected_elements = @config.qkv_gate_dim.to_i64 + 2_i64 * @config.time_step_rank + @config.value_dim
        projected_elements * tokens * sizeof(Float32) + qkv_workspace_bytes(tokens)
      end

      def close : Nil
        if state = @state
          state.release
          @state = nil
        end
        @verification_state.try &.release
        @verification_state = nil
      end

      def resolve_verification(accepted : Bool) : Nil
        raise IO::Error.new("No pending Qwen4 recurrent verification") unless @verification_pending
        @state, @verification_state = @verification_state, @state if accepted
        @verification_pending = false
      end

      def transfer_session(snapshot : SessionSnapshot, restore_state : Bool) : Nil
        if @verification_pending || @initialized == snapshot.restoring?
          raise IO::Error.new("Qwen4 recurrent state is outside the session boundary")
        end
        snapshot.transfer(ensure_open!, 0_i64, state_bytes, restore_buffer: restore_state)
        @initialized = true if snapshot.restoring? && restore_state
      end

      # Appends one token's Qwen4 recurrent-attention work to the caller's
      # encoder. The caller must serialize calls per block, retain all views
      # through GPU completion, and complete pending work before close. The
      # first call clears this block's private GPU state on the same encoder.
      # Discard and close the block after an encode error or an abandoned
      # command chain because this API cannot observe command submission.
      def encode(encoder : ML::Metal::ComputeEncoder, weights,
                 input : View, output : View, workspace : View,
                 hidden : Int32) : Nil
        encode_rows(encoder, weights, input, output, workspace, hidden, 1, false) do |suffix, from, to, in_dim, out_dim|
          weights.project(suffix, from, to, in_dim, out_dim)
        end
      end

      def encode_batch(encoder : ML::Metal::ComputeEncoder, weights, input : View, output : View,
                       workspace : View, hidden : Int32, tokens : Int32, *, verify : Bool = false) : Nil
        encode_rows(encoder, weights, input, output, workspace, hidden, tokens, verify) do |suffix, from, to, in_dim, out_dim|
          weights.project(suffix, from, to, in_dim, out_dim, tokens)
        end
      end

      private def encode_rows(encoder : ML::Metal::ComputeEncoder, weights, input : View, output : View,
                              workspace : View, hidden : Int32, tokens : Int32, verify : Bool, &) : Nil
        state = ensure_open!
        raise IO::Error.new("Resolve Qwen4 recurrent verification before encoding again") if @verification_pending
        unless hidden > 0 && tokens > 0
          raise ArgumentError.new("Qwen4 recurrent hidden size and token count must be positive")
        end

        input_bytes = tokens.to_i64 * hidden * sizeof(Float32)
        required_workspace = workspace_bytes(tokens)
        output_bytes = input_bytes
        input.validate!(input_bytes, "recurrent input")
        output.validate!(output_bytes, "recurrent output")
        workspace.validate!(required_workspace, "recurrent workspace")
        if input.overlaps?(input_bytes, output, output_bytes) ||
           workspace.overlaps?(required_workspace, input, input_bytes) ||
           workspace.overlaps?(required_workspace, output, output_bytes)
          raise ArgumentError.new("Qwen4 recurrent input, output and workspace must be disjoint")
        end

        qkv_dim = @config.qkv_dim
        qkv_gate_dim = @config.qkv_gate_dim
        beta_alpha_dim = 2 * @config.time_step_rank
        value_dim = @config.value_dim
        qkvz_bytes = qkv_gate_dim.to_i64 * sizeof(Float32)
        beta_alpha_bytes = beta_alpha_dim.to_i64 * sizeof(Float32)
        value_bytes = value_dim.to_i64 * sizeof(Float32)

        qkvz = workspace_part(workspace, 0_i64, qkvz_bytes * tokens)
        beta_alpha = workspace_part(workspace, qkvz_bytes * tokens, beta_alpha_bytes * tokens)
        chunk = register_chunk?(tokens)
        if verify && !(tokens == 2 && chunk)
          raise ArgumentError.new("Qwen4 recurrent verification requires two register-chunk rows")
        end
        alternate = if verify
                      @verification_state ||= ML::MetalBuffer.new(state_bytes, ML::StorageMode::Private)
                    end
        qkv_storage = qkv_workspace_bytes(tokens)
        qkv_offset = (qkvz_bytes + beta_alpha_bytes) * tokens
        qkv = workspace_part(workspace, qkv_offset, qkv_storage)
        core = workspace_part(workspace, qkv_offset + qkv_storage, value_bytes * tokens)

        conv_weights = weights.vector("ssm_conv1d.weight")
        dt_bias = weights.vector("ssm_dt.bias")
        ssm_a = weights.vector("ssm_a")
        norm = weights.vector("ssm_norm.weight")
        conv_weights.validate!(qkv_dim.to_i64 * @config.conv_kernel * sizeof(Float32), "recurrent convolution weights")
        dt_bias.validate!(@config.time_step_rank.to_i64 * sizeof(Float32), "recurrent time-step bias")
        ssm_a.validate!(@config.time_step_rank.to_i64 * sizeof(Float32), "recurrent A vector")
        norm.validate!(@config.state_size.to_i64 * sizeof(Float32), "recurrent norm weights")

        { {conv_weights, qkv_dim.to_i64 * @config.conv_kernel * sizeof(Float32)},
          {dt_bias, @config.time_step_rank.to_i64 * sizeof(Float32)},
          {ssm_a, @config.time_step_rank.to_i64 * sizeof(Float32)},
          {norm, @config.state_size.to_i64 * sizeof(Float32)} }.each do |weight, bytes|
          if output.overlaps?(output_bytes, weight, bytes) || workspace.overlaps?(required_workspace, weight, bytes)
            raise ArgumentError.new("Qwen4 recurrent writable views must not overlap weights")
          end
        end

        # Compile our kernels before appending work, so a Metal compiler failure
        # cannot leave a partially advanced recurrent state.
        zero_pipeline = @initialized ? nil : recurrent_pipeline("qwen4_recurrent_zero")
        conv_pipeline = recurrent_pipeline(chunk ? conv_chunk_kernel(verify) : "qwen4_recurrent_conv")
        recurrent_pipeline("qwen4_recurrent_norm_qk")
        decay_pipeline = recurrent_pipeline("qwen4_recurrent_prepare_decay") if chunk && !verify && tokens >= PREPARED_DECAY_MIN_TOKENS
        wide_delta = recurrent_wide_delta_pipeline if decay_pipeline && tokens == WIDE_DELTA_TOKENS
        delta_pipeline = wide_delta || recurrent_pipeline(chunk ? delta_chunk_kernel(verify, !decay_pipeline.nil?) : "qwen4_recurrent_delta_step")
        recurrent_pipeline("qwen4_recurrent_post_norm_gate")

        yield "attn_qkv_gate.weight", input, qkvz, hidden, qkv_gate_dim
        yield "ssm_beta_alpha.weight", input, beta_alpha, hidden, beta_alpha_dim

        unless @initialized
          encoder.set_pipeline(zero_pipeline.not_nil!)
          encoder.set_buffer(state, 0, ML::Metal::BufferAccess::Write)
          encoder.set_value(@config.state_elements.to_u32, 1)
          encoder.dispatch_1d(@config.state_elements, 256)
          @initialized = true
        end

        if chunk
          recurrent_conv_chunk(encoder, conv_pipeline, state, qkvz, conv_weights, qkv, tokens, alternate)
          recurrent_norm_qk(encoder, qkv, tokens)
          if decay_pipeline
            recurrent_prepare_decay(encoder, decay_pipeline, beta_alpha, dt_bias, ssm_a, tokens)
          end
          recurrent_delta_chunk(encoder, delta_pipeline, state, qkv, beta_alpha, dt_bias, ssm_a, core, tokens, alternate, wide: !wide_delta.nil?)
          recurrent_post_norm_gate(encoder, qkvz, core, norm, tokens)
        else
          tokens.times do |row|
            token_qkvz = workspace_part(qkvz, qkvz_bytes * row, qkvz_bytes)
            token_beta_alpha = workspace_part(beta_alpha, beta_alpha_bytes * row, beta_alpha_bytes)
            token_core = workspace_part(core, value_bytes * row, value_bytes)
            recurrent_conv(encoder, state, token_qkvz, conv_weights, qkv)
            recurrent_norm_qk(encoder, qkv, 1)
            recurrent_delta_step(encoder, state, qkv, token_beta_alpha, dt_bias, ssm_a, token_core)
            recurrent_post_norm_gate(encoder, token_qkvz, token_core, norm, 1)
          end
        end
        yield "ssm_out.weight", core, output, value_dim, hidden
        @verification_pending = verify
      end

      private def conv_chunk_kernel(verify : Bool) : String
        verify ? "qwen4_recurrent_conv_chunk4_verify" : "qwen4_recurrent_conv_chunk4"
      end

      private def recurrent_wide_delta_pipeline : ML::Metal::ComputePipeline?
        pipeline = recurrent_pipeline("qwen4_recurrent_delta_chunk128_prepared_wide")
        return pipeline if pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= 64
        nil
      end

      private def delta_chunk_kernel(verify : Bool, prepared : Bool) : String
        return "qwen4_recurrent_delta_chunk128_verify" if verify
        return "qwen4_recurrent_delta_chunk128_prepared" if prepared

        "qwen4_recurrent_delta_chunk128"
      end

      private def register_chunk?(tokens : Int32) : Bool
        register_shape? && tokens.in?(1..BatchProjection::MAX_TOKENS)
      end

      private def register_shape? : Bool
        @config.state_size == 128 && @config.conv_kernel == 4
      end

      private def qkv_workspace_bytes(tokens : Int32) : Int64
        rows = register_shape? ? tokens.clamp(1, BatchProjection::MAX_TOKENS) : 1
        @config.qkv_dim.to_i64 * rows * sizeof(Float32)
      end

      private def state_bytes : Int64
        @config.state_elements.to_i64 * sizeof(Float32)
      end

      private def ensure_open! : ML::MetalBuffer
        @state || raise ArgumentError.new("Qwen4 recurrent block is closed")
      end

      private def workspace_part(workspace : View, byte_offset : Int64, bytes : Int64) : View
        view = View.new(workspace.buffer, workspace.offset + byte_offset, bytes)
        view.validate!(bytes, "recurrent workspace region")
        view
      end

      private def recurrent_conv(encoder : ML::Metal::ComputeEncoder, state : ML::MetalBuffer,
                                 qkvz : View, weights : View, qkv : View) : Nil
        pipeline = recurrent_pipeline("qwen4_recurrent_conv")
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(state, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(qkvz.buffer, 1, offset: qkvz.offset)
        encoder.set_buffer(weights.buffer, 2, offset: weights.offset)
        encoder.set_buffer(qkv.buffer, 3, ML::Metal::BufferAccess::Write, offset: qkv.offset)
        encoder.set_value(@config.qkv_dim.to_u32, 4)
        encoder.set_value(@config.conv_kernel.to_u32, 5)
        encoder.dispatch_1d(@config.qkv_dim, 256)
      end

      private def recurrent_conv_chunk(encoder : ML::Metal::ComputeEncoder, pipeline : ML::Metal::ComputePipeline,
                                       state : ML::MetalBuffer, qkvz : View, weights : View, qkv : View,
                                       tokens : Int32, alternate : ML::MetalBuffer?) : Nil
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(state, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(qkvz.buffer, 1, offset: qkvz.offset)
        encoder.set_buffer(weights.buffer, 2, offset: weights.offset)
        encoder.set_buffer(qkv.buffer, 3, ML::Metal::BufferAccess::Write, offset: qkv.offset)
        encoder.set_value(@config.qkv_dim.to_u32, 4)
        encoder.set_value(@config.qkv_gate_dim.to_u32, 5)
        encoder.set_value(tokens.to_u32, 6)
        encoder.set_buffer(alternate, 7, ML::Metal::BufferAccess::Write) if alternate
        encoder.dispatch_1d(@config.qkv_dim, 256)
      end

      private def recurrent_norm_qk(encoder : ML::Metal::ComputeEncoder, qkv : View, tokens : Int32) : Nil
        encoder.set_pipeline(recurrent_pipeline("qwen4_recurrent_norm_qk"))
        encoder.set_buffer(qkv.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: qkv.offset)
        encoder.set_value(@config.state_size.to_u32, 1)
        encoder.set_value(@config.rms_eps, 2)
        encoder.set_value(@config.qkv_dim.to_u32, 3)
        encoder.dispatch_threadgroups({2 * @config.group_count, tokens, 1}, {32, 1, 1})
      end

      private def recurrent_prepare_decay(encoder : ML::Metal::ComputeEncoder, pipeline : ML::Metal::ComputePipeline,
                                          beta_alpha : View, dt_bias : View, ssm_a : View, tokens : Int32) : Nil
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(beta_alpha.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: beta_alpha.offset)
        encoder.set_buffer(dt_bias.buffer, 1, offset: dt_bias.offset)
        encoder.set_buffer(ssm_a.buffer, 2, offset: ssm_a.offset)
        encoder.set_value(@config.time_step_rank.to_u32, 3)
        encoder.set_value(tokens.to_u32, 4)
        encoder.dispatch_1d(tokens * @config.time_step_rank, 256)
      end

      private def recurrent_delta_step(encoder : ML::Metal::ComputeEncoder, state : ML::MetalBuffer,
                                      qkv : View, beta_alpha : View, dt_bias : View, ssm_a : View,
                                      core : View) : Nil
        encoder.set_pipeline(recurrent_pipeline("qwen4_recurrent_delta_step"))
        bind_delta(encoder, state, qkv, beta_alpha, dt_bias, ssm_a, core)
        encoder.set_value(@config.state_size.to_u32, 9)
        encoder.dispatch_1d(@config.value_dim, 256)
      end

      private def recurrent_delta_chunk(encoder : ML::Metal::ComputeEncoder, pipeline : ML::Metal::ComputePipeline,
                                       state : ML::MetalBuffer, qkv : View, beta_alpha : View, dt_bias : View,
                                       ssm_a : View, core : View, tokens : Int32, alternate : ML::MetalBuffer?,
                                       *, wide : Bool) : Nil
        encoder.set_pipeline(pipeline)
        bind_delta(encoder, state, qkv, beta_alpha, dt_bias, ssm_a, core)
        encoder.set_value(@config.qkv_dim.to_u32, 9)
        encoder.set_value(tokens.to_u32, 11)
        encoder.set_buffer(alternate, 12, ML::Metal::BufferAccess::Write) if alternate
        if wide
          encoder.dispatch_threadgroups({16, @config.time_step_rank, 1}, {64, 1, 1})
        else
          encoder.dispatch_threadgroups({32, @config.time_step_rank, 1}, {128, 1, 1})
        end
      end

      private def bind_delta(encoder : ML::Metal::ComputeEncoder, state : ML::MetalBuffer,
                             qkv : View, beta_alpha : View, dt_bias : View, ssm_a : View,
                             core : View) : Nil
        conv_elements = (@config.conv_kernel - 1).to_i64 * @config.qkv_dim
        encoder.set_buffer(state, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(qkv.buffer, 1, offset: qkv.offset)
        encoder.set_buffer(beta_alpha.buffer, 2, offset: beta_alpha.offset)
        encoder.set_buffer(dt_bias.buffer, 3, offset: dt_bias.offset)
        encoder.set_buffer(ssm_a.buffer, 4, offset: ssm_a.offset)
        encoder.set_buffer(core.buffer, 5, ML::Metal::BufferAccess::Write, offset: core.offset)
        encoder.set_value(conv_elements.to_u32, 6)
        encoder.set_value(@config.group_count.to_u32, 7)
        encoder.set_value(@config.time_step_rank.to_u32, 8)
        encoder.set_value((1.0 / Math.sqrt(@config.state_size.to_f64)).to_f32, 10)
      end

      private def recurrent_post_norm_gate(encoder : ML::Metal::ComputeEncoder,
                                           qkvz : View, core : View, norm : View, tokens : Int32) : Nil
        z_offset = @config.qkv_dim.to_i64 * sizeof(Float32)
        encoder.set_pipeline(recurrent_pipeline("qwen4_recurrent_post_norm_gate"))
        encoder.set_buffer(core.buffer, 0, ML::Metal::BufferAccess::ReadWrite, offset: core.offset)
        encoder.set_buffer(qkvz.buffer, 1, offset: qkvz.offset + z_offset)
        encoder.set_buffer(norm.buffer, 2, offset: norm.offset)
        encoder.set_value(@config.state_size.to_u32, 3)
        encoder.set_value(@config.time_step_rank.to_u32, 4)
        encoder.set_value(@config.rms_eps, 5)
        encoder.set_value(@config.qkv_gate_dim.to_u32, 6)
        encoder.dispatch_threadgroups({@config.time_step_rank, tokens, 1}, {32, 1, 1})
      end

      private def recurrent_pipeline(name : String) : ML::Metal::ComputePipeline
        ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      end
    end
  end
{% end %}
