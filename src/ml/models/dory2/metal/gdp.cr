require "../gdp"
require "../view"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::Dory2::Metal
    # One persistent state/history pair per logical GDP layer and sequence.
    # The caller must serialize encodes, keep views alive through GPU completion,
    # and discard the block if its command chain is abandoned after an encode.
    class GDPBlock
      private SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/gdp.metal") }}

      getter config : GDP::Config
      getter? fused : Bool
      @state : ::ML::MetalBuffer?
      @history : ::ML::MetalBuffer?
      getter? initialized = false

      # The SIMD variant supports three updates and at most 64 key elements.
      # The default remains the baseline GPU implementation.
      def initialize(@config : GDP::Config = GDP::Config.new, @fused : Bool = false)
        if @fused && (@config.steps != 3 || @config.key_size > 64)
          raise ArgumentError.new("Fused Dory2 GDP requires three steps and key_size <= 64")
        end
        ::ML::Metal::Device.init!
        @state = ::ML::MetalBuffer.new(state_bytes, ::ML::StorageMode::Private)
        @history = ::ML::MetalBuffer.new(history_bytes, ::ML::StorageMode::Private)
      end

      def state : ::ML::MetalBuffer
        @state || raise ArgumentError.new("Dory2 GDP block is closed")
      end

      def history : ::ML::MetalBuffer
        @history || raise ArgumentError.new("Dory2 GDP block is closed")
      end

      def state_bytes : Int64
        @config.state_elements.to_i64 * sizeof(Float32)
      end

      def history_bytes : Int64
        @config.history_elements.to_i64 * sizeof(Float32)
      end

      def workspace_bytes : Int64
        @config.workspace_elements.to_i64 * sizeof(Float32)
      end

      # Trace layout is states[step, value_head, value, key], followed by
      # raw_outputs[step, value_head, value]. The normal path needs no trace.
      def trace_bytes : Int64
        @config.steps.to_i64 * (@config.state_elements.to_i64 + @config.value_dim) * sizeof(Float32)
      end

      # Optional trace layout is raw convolution followed by SiLU output.
      def convolution_trace_bytes : Int64
        @config.mixed_dim.to_i64 * 2 * sizeof(Float32)
      end

      def close : Nil
        @state.try &.release
        @history.try &.release
        @state = nil
        @history = nil
        @initialized = false
      end

      # Queue a reset on the same encoder as any subsequent GDP work.
      def reset(encoder : ::ML::Metal::ComputeEncoder) : Nil
        zero = pipeline("dory2_gdp_zero")
        state_buffer = state
        history_buffer = history
        encoder.set_pipeline(zero)
        encoder.set_buffer(state_buffer, 0, ::ML::Metal::BufferAccess::Write)
        encoder.set_value(@config.state_elements.to_u32, 1)
        encoder.dispatch_1d(@config.state_elements, 256)
        encoder.set_buffer(history_buffer, 0, ::ML::Metal::BufferAccess::Write)
        encoder.set_value(@config.history_elements.to_u32, 1)
        encoder.dispatch_1d(@config.history_elements, 256)
        encoder.memory_barrier
        @initialized = true
      end

      # Call only after the caller has queued copies of both persistent buffers
      # on the same ordered command stream. The caller owns synchronization.
      def mark_restored! : Nil
        state
        history
        @initialized = true
      end

      # Inputs and output are FP32. mixed is [V(step,head,value),
      # K(step,key_head,key), Q(key_head,key)]. alpha is [value_head], beta is
      # [step,value_head]; convolution weights are [channel,time]. The returned
      # output is gated and group-normalized, ready for the output projection.
      def encode_core(encoder : ::ML::Metal::ComputeEncoder,
                      mixed : View, z : View, alpha : View, beta : View,
                      conv_weights : View, dt_bias : View, ssm_a : View, norm : View,
                      output : View, workspace : View, trace : View? = nil,
                      convolution_trace : View? = nil, *, source : GDPBlock? = nil) : Nil
        c = @config
        state_buffer = state
        history_buffer = history
        if source && (!@fused || source.same?(self) || !source.initialized? ||
                      source.config != c || trace || convolution_trace)
          raise ArgumentError.new("Invalid Dory2 GDP source bank")
        end
        reads = [
          {mixed, c.mixed_dim.to_i64 * 4, "mixed"},
          {z, c.value_dim.to_i64 * 4, "z"},
          {alpha, c.value_heads.to_i64 * 4, "alpha"},
          {beta, c.steps.to_i64 * c.value_heads * 4, "beta"},
          {conv_weights, c.mixed_dim.to_i64 * c.conv_width * 4, "convolution weights"},
          {dt_bias, c.value_heads.to_i64 * 4, "time bias"},
          {ssm_a, c.value_heads.to_i64 * 4, "decay weights"},
          {norm, c.value_dim.to_i64 * 4, "normalization weights"},
        ]
        writes = [{output, c.value_dim.to_i64 * 4, "output"}, {workspace, workspace_bytes, "workspace"}]
        writes << {trace, trace_bytes, "trace"} if trace
        writes << {convolution_trace, convolution_trace_bytes, "convolution trace"} if convolution_trace
        (reads + writes).each do |view, bytes, name|
          unless view.offset % 4 == 0 && view.size >= bytes
            raise ArgumentError.new("Dory2 GDP #{name} requires #{bytes} aligned bytes")
          end
          if view.buffer.same?(state_buffer) || view.buffer.same?(history_buffer) ||
             (source && (view.buffer.same?(source.state) || view.buffer.same?(source.history)))
            raise ArgumentError.new("Dory2 GDP #{name} aliases persistent state")
          end
        end
        writes.each_with_index do |(write, write_bytes, write_name), i|
          (reads + writes[0, i]).each do |other, other_bytes, other_name|
            if overlaps?(write, write_bytes, other, other_bytes)
              raise ArgumentError.new("Dory2 GDP #{write_name} overlaps #{other_name}")
            end
          end
        end

        # Compile every pipeline before mutating the persistent buffers.
        conv_pipeline = pipeline("dory2_gdp_conv")
        # The barrier in the convolution must see either a full Q/K head
        # or no Q/K lanes at all. Keep the separate pass for other layouts.
        key_start = c.steps * c.value_dim
        fused_norm = @fused && c.key_size == 64 && key_start % 64 == 0 && conv_pipeline.max_total_threads_per_threadgroup >= 64
        norm_pipeline = pipeline("dory2_gdp_norm_qk") unless fused_norm
        # A source bank already implies fused mode and no trace. The
        # specialized kernel processes four independent state rows.
        if source && c.key_size == 64 && c.key_heads == 8 && c.value_size == 32 &&
           c.value_heads == 96 && c.steps == 3
          candidate = pipeline("dory2_gdp_delta_previous_64x8x32x96")
          if candidate.thread_execution_width == 32 && candidate.max_total_threads_per_threadgroup >= 128
            previous_pipeline = candidate
          end
        end
        delta_pipeline = previous_pipeline || pipeline(@fused ? "dory2_gdp_delta_simd" : "dory2_gdp_delta")
        if @fused && (delta_pipeline.thread_execution_width != 32 || delta_pipeline.max_total_threads_per_threadgroup < 32)
          raise "Fused Dory2 GDP requires 32-lane SIMD groups"
        end
        fast_post = @fused && c.value_dim // c.key_heads == 384
        if previous_pipeline
          parallel = pipeline("dory2_gdp_post_384_parallel")
          if parallel.thread_execution_width == 32 && parallel.max_total_threads_per_threadgroup >= 384
            parallel_post = parallel
          end
        end
        post_pipeline = parallel_post || pipeline(fast_post ? "dory2_gdp_post_384" : "dory2_gdp_post")
        if fast_post && (post_pipeline.thread_execution_width != 32 || post_pipeline.max_total_threads_per_threadgroup < 32)
          raise "Fused Dory2 GDP post requires a 32-lane SIMD group"
        end
        reset(encoder) unless @initialized || source

        conv = workspace.slice(0, c.mixed_dim)
        core = workspace.slice(c.mixed_dim, c.value_dim)
        encoder.set_pipeline(conv_pipeline)
        encoder.set_buffer(history_buffer, 0, ::ML::Metal::BufferAccess::ReadWrite)
        mixed.bind(encoder, 1)
        conv_weights.bind(encoder, 2)
        conv.bind(encoder, 3, ::ML::Metal::BufferAccess::Write)
        encoder.set_value(c.mixed_dim.to_u32, 4)
        encoder.set_value(c.conv_width.to_u32, 5)
        # The auxiliary binding is either unused, a trace output (1), or
        # the previous token's read-only state (2). Never use both modes.
        if source
          encoder.set_buffer(source.history, 6)
          encoder.set_value(2_u32, 7)
        else
          (convolution_trace || conv).bind(encoder, 6, ::ML::Metal::BufferAccess::Write)
          encoder.set_value(convolution_trace ? 1_u32 : 0_u32, 7)
        end
        encoder.set_value((fused_norm ? key_start : c.mixed_dim).to_u32, 8)
        encoder.dispatch_1d(c.mixed_dim, fused_norm ? 64 : 256)
        encoder.memory_barrier

        if norm_pipeline
          encoder.set_pipeline(norm_pipeline)
          conv.bind(encoder, 0, ::ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(c.value_dim.to_u32, 1)
          encoder.set_value(c.key_dim.to_u32, 2)
          encoder.set_value(c.key_size.to_u32, 3)
          encoder.set_value(c.key_heads.to_u32, 4)
          encoder.set_value(c.steps.to_u32, 5)
          encoder.dispatch_1d((c.steps + 1) * c.key_heads, 256)
          encoder.memory_barrier
        end

        (@fused ? 1 : c.steps).times do |step|
          encoder.set_pipeline(delta_pipeline)
          encoder.set_buffer(state_buffer, 0, ::ML::Metal::BufferAccess::ReadWrite)
          conv.bind(encoder, 1)
          alpha.bind(encoder, 2)
          beta.bind(encoder, 3)
          dt_bias.bind(encoder, 4)
          ssm_a.bind(encoder, 5)
          core.bind(encoder, 6, ::ML::Metal::BufferAccess::Write)
          # A valid buffer is required even when tracing is disabled.
          if source
            encoder.set_buffer(source.state, 7)
          else
            encoder.set_buffer(trace ? trace.buffer : state_buffer, 7, ::ML::Metal::BufferAccess::Write,
              offset: trace ? trace.offset : 0_i64)
          end
          if previous_pipeline
            encoder.dispatch_threadgroups({c.value_dim // 4, 1, 1}, {128, 1, 1})
          else
            encoder.set_value(c.key_size.to_u32, 8)
            encoder.set_value(c.key_heads.to_u32, 9)
            encoder.set_value(c.value_size.to_u32, 10)
            encoder.set_value(c.value_heads.to_u32, 11)
            encoder.set_value(c.steps.to_u32, 12)
            if @fused
              encoder.set_value(source ? 2_u32 : (trace ? 1_u32 : 0_u32), 13)
              encoder.dispatch_threadgroups({c.value_dim, 1, 1}, {32, 1, 1})
            else
              encoder.set_value(step.to_u32, 13)
              encoder.set_value(trace ? 1_u32 : 0_u32, 14)
              encoder.dispatch_1d(c.value_dim, 256)
            end
          end
          encoder.memory_barrier
        end

        encoder.set_pipeline(post_pipeline)
        core.bind(encoder, 0)
        z.bind(encoder, 1)
        norm.bind(encoder, 2)
        output.bind(encoder, 3, ::ML::Metal::BufferAccess::Write)
        encoder.set_value((c.value_dim // c.key_heads).to_u32, 4)
        encoder.set_value(c.norm_eps, 5)
        encoder.dispatch_threadgroups({c.key_heads, 1, 1}, {parallel_post ? 384 : 32, 1, 1})
        encoder.memory_barrier
        @initialized = true
      end

      private def overlaps?(a : View, a_bytes : Int64, b : View, b_bytes : Int64) : Bool
        a.buffer.same?(b.buffer) && a.offset < b.offset + b_bytes && b.offset < a.offset + a_bytes
      end

      private def pipeline(name : String) : ::ML::Metal::ComputePipeline
        ::ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
      end
    end
  end
{% end %}
