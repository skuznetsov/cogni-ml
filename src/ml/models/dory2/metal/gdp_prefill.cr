require "./gdp"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::Dory2::Metal
    class GDPBlock
      # Bound the token-major scratch independently of inline embedding IDs.
      MAX_PREFILL = 2048
      private PREFILL_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/dory2/gdp_prefill.metal") }}

      # Scratch contains all token-major convolution rows followed by all
      # token-major core rows. It may be reused once this command chain completes.
      def prefill_workspace_bytes(count : Int32) : Int64
        unless count.in?(2..MAX_PREFILL)
          raise ArgumentError.new("Dory2 GDP prefill requires 2..#{MAX_PREFILL} tokens")
        end
        elements = @config.workspace_elements.to_i64 * count
        if elements > Int32::MAX
          raise ArgumentError.new("Dory2 GDP prefill workspace exceeds the indexing limit")
        end
        elements * sizeof(Float32)
      end

      # Inputs and output are contiguous, token-major FP32 matrices. Each token
      # has the same layout as encode_core; weights are shared across tokens.
      # The recurrent update uses the same three-step SIMD arithmetic as the
      # fused single-token path. The caller serializes encodes and retains all
      # views until GPU completion, as for encode_core.
      def encode_prefill(encoder : ::ML::Metal::ComputeEncoder,
                          mixed : View, z : View, alpha : View, beta : View,
                          conv_weights : View, dt_bias : View, ssm_a : View,
                          norm : View, output : View, workspace : View,
                          count : Int32) : Nil
        c = @config
        workspace_size = prefill_workspace_bytes(count)
        unless c.steps == 3 && c.key_size <= 64
          raise ArgumentError.new("Dory2 GDP prefill requires three steps and key_size <= 64")
        end
        state_buffer = state
        history_buffer = history
        reads = [
          {mixed, count.to_i64 * c.mixed_dim * 4, "mixed"},
          {z, count.to_i64 * c.value_dim * 4, "z"},
          {alpha, count.to_i64 * c.value_heads * 4, "alpha"},
          {beta, count.to_i64 * c.steps * c.value_heads * 4, "beta"},
          {conv_weights, c.mixed_dim.to_i64 * c.conv_width * 4, "convolution weights"},
          {dt_bias, c.value_heads.to_i64 * 4, "time bias"},
          {ssm_a, c.value_heads.to_i64 * 4, "decay weights"},
          {norm, c.value_dim.to_i64 * 4, "normalization weights"},
        ]
        writes = [
          {output, count.to_i64 * c.value_dim * 4, "output"},
          {workspace, workspace_size, "workspace"},
        ]
        (reads + writes).each do |view, bytes, name|
          unless view.offset % 4 == 0 && view.size >= bytes
            raise ArgumentError.new("Dory2 GDP prefill #{name} requires #{bytes} aligned bytes")
          end
          if view.buffer.same?(state_buffer) || view.buffer.same?(history_buffer)
            raise ArgumentError.new("Dory2 GDP prefill #{name} aliases persistent state")
          end
        end
        writes.each_with_index do |(write, write_bytes, write_name), i|
          (reads + writes[0, i]).each do |other, other_bytes, other_name|
            if overlaps?(write, write_bytes, other, other_bytes)
              raise ArgumentError.new("Dory2 GDP prefill #{write_name} overlaps #{other_name}")
            end
          end
        end

        # Compile and validate every pipeline before queuing state mutations.
        slide = c.conv_width == 4 && c.mixed_dim == 11264 && count >= 64
        conv_pipeline = prefill_pipeline(slide ? "dory2_gdp_prefill_conv_slide16" : "dory2_gdp_prefill_conv")
        history_pipeline = prefill_pipeline("dory2_gdp_prefill_history")
        norm_pipeline = prefill_pipeline("dory2_gdp_prefill_norm_qk")
        # Each group shares gates within one value head.
        wide = c.key_size == 64 && c.value_size % 8 == 0
        rows_per_simd = wide ? 8 : 1
        delta_pipeline = prefill_pipeline(wide ? "dory2_gdp_prefill_delta_simd8" : "dory2_gdp_prefill_delta_simd")
        post_384 = c.value_dim // c.key_heads == 384
        post_pipeline = prefill_pipeline(post_384 ? "dory2_gdp_prefill_post_384" : "dory2_gdp_prefill_post")
        if post_384 && (post_pipeline.thread_execution_width != 32 || post_pipeline.max_total_threads_per_threadgroup < 32)
          raise "Dory2 GDP post requires a 32-lane SIMD group"
        end
        if delta_pipeline.thread_execution_width != 32 || delta_pipeline.max_total_threads_per_threadgroup < 32
          raise "Dory2 GDP prefill requires 32-lane SIMD groups"
        end
        reset(encoder) unless @initialized

        conv = workspace.slice(0, count * c.mixed_dim)
        core = workspace.slice(count * c.mixed_dim, count * c.value_dim)

        encoder.set_pipeline(conv_pipeline)
        encoder.set_buffer(history_buffer, 0, ::ML::Metal::BufferAccess::Read)
        mixed.bind(encoder, 1)
        conv_weights.bind(encoder, 2)
        conv.bind(encoder, 3, ::ML::Metal::BufferAccess::Write)
        encoder.set_value(c.mixed_dim.to_u32, 4)
        encoder.set_value(c.conv_width.to_u32, 5)
        encoder.set_value(count.to_u32, 6)
        if slide
          encoder.dispatch_threadgroups({c.mixed_dim // 256, (count + 15) // 16, 1}, {256, 1, 1})
        else
          encoder.dispatch_1d(count * c.mixed_dim, 256)
        end
        encoder.memory_barrier

        # All convolution threads have finished reading the old history.
        encoder.set_pipeline(history_pipeline)
        encoder.set_buffer(history_buffer, 0, ::ML::Metal::BufferAccess::ReadWrite)
        mixed.bind(encoder, 1)
        encoder.set_value(c.mixed_dim.to_u32, 2)
        encoder.set_value(c.conv_width.to_u32, 3)
        encoder.set_value(count.to_u32, 4)
        encoder.dispatch_1d(c.mixed_dim, 256)
        encoder.memory_barrier

        encoder.set_pipeline(norm_pipeline)
        conv.bind(encoder, 0, ::ML::Metal::BufferAccess::ReadWrite)
        encoder.set_value(c.mixed_dim.to_u32, 1)
        encoder.set_value(c.value_dim.to_u32, 2)
        encoder.set_value(c.key_size.to_u32, 3)
        encoder.set_value(c.key_heads.to_u32, 4)
        encoder.set_value(c.steps.to_u32, 5)
        encoder.set_value(count.to_u32, 6)
        encoder.dispatch_1d(count * (c.steps + 1) * c.key_heads, 256)
        encoder.memory_barrier

        encoder.set_pipeline(delta_pipeline)
        encoder.set_buffer(state_buffer, 0, ::ML::Metal::BufferAccess::ReadWrite)
        conv.bind(encoder, 1)
        alpha.bind(encoder, 2)
        beta.bind(encoder, 3)
        dt_bias.bind(encoder, 4)
        ssm_a.bind(encoder, 5)
        core.bind(encoder, 6, ::ML::Metal::BufferAccess::Write)
        encoder.set_value(c.mixed_dim.to_u32, 7)
        encoder.set_value(c.key_size.to_u32, 8)
        encoder.set_value(c.key_heads.to_u32, 9)
        encoder.set_value(c.value_size.to_u32, 10)
        encoder.set_value(c.value_heads.to_u32, 11)
        encoder.set_value(count.to_u32, 12)
        encoder.dispatch_threadgroups({c.value_dim // rows_per_simd, 1, 1}, {32, 1, 1})
        encoder.memory_barrier

        encoder.set_pipeline(post_pipeline)
        core.bind(encoder, 0)
        z.bind(encoder, 1)
        norm.bind(encoder, 2)
        output.bind(encoder, 3, ::ML::Metal::BufferAccess::Write)
        encoder.set_value((c.value_dim // c.key_heads).to_u32, 4)
        encoder.set_value(c.key_heads.to_u32, 5)
        encoder.set_value(c.norm_eps, 6)
        encoder.dispatch_threadgroups({count * c.key_heads, 1, 1}, {32, 1, 1})
        encoder.memory_barrier
      end

      private def prefill_pipeline(name : String) : ::ML::Metal::ComputePipeline
        ::ML::Metal::PipelineCache.get_or_compile(name, PREFILL_SOURCE)
      end
    end
  end
{% end %}
