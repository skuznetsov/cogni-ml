# GPU operations for neural network layers
# Uses Metal kernels from nn.metal for acceleration

require "../metal/device"
require "../metal/dispatch"
require "../core/tensor"

module ML
  module NN
    # Load nn.metal kernel source at compile time
    NN_KERNEL_SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/nn/nn.metal") }}
    VAE_IMPLICIT_MMA_SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/nn/vae_implicit_mma.metal") }}
    VAE_MMA_32X32_SOURCE = {{ read_file("#{__DIR__}/../metal/kernels/nn/vae_implicit_mma_32x32.metal") }}

    # GPU operations module
    module GPUOps
      extend self

      TILE_SIZE = 16

      @@pipelines = Hash(String, Metal::ComputePipeline).new
      @@initialized = false

      # Initialize GPU pipelines (lazy)
      def ensure_initialized
        return if @@initialized
        return unless Metal::Device.available?
        @@initialized = true
      end

      # Get or create pipeline for a kernel
      def get_pipeline(name : String) : Metal::ComputePipeline
        @@pipelines[name] ||= Metal::ComputePipeline.new(name, NN_KERNEL_SOURCE, name)
      end

      # Linear forward: output = input @ weight^T + bias
      # input: [batch, in_features]
      # weight: [out_features, in_features]
      # bias: [out_features] or nil
      # output: [batch, out_features]
      def linear_forward(
        input : Tensor,
        weight : Tensor,
        bias : Tensor?,
        output : Tensor
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        in_features = input.shape[1]
        out_features = weight.shape[0]
        use_bias = bias ? 1_u32 : 0_u32

        # Use simple kernel for small matrices, tiled for large
        kernel_name = (in_features >= 64 && out_features >= 64) ? "linear_forward_tiled" : "linear_forward_simple"
        pipeline = get_pipeline(kernel_name)

        # Create dummy bias buffer if not provided
        bias_buf = bias.try(&.buffer) || input.buffer.not_nil!

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(weight.buffer.not_nil!, 1)
          encoder.set_buffer(bias_buf, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(batch.to_u32, 4)
          encoder.set_value(in_features.to_u32, 5)
          encoder.set_value(out_features.to_u32, 6)
          encoder.set_value(use_bias, 7)

          if kernel_name == "linear_forward_tiled"
            # Set threadgroup memory for tiles
            tile_mem_size = TILE_SIZE * TILE_SIZE * sizeof(Float32)
            encoder.set_threadgroup_memory(tile_mem_size, 0)
            encoder.set_threadgroup_memory(tile_mem_size, 1)
          end

          encoder.dispatch_2d(out_features, batch, {TILE_SIZE, TILE_SIZE})
        end
      end

      # Linear forward with fused GELU activation
      def linear_gelu_forward(
        input : Tensor,
        weight : Tensor,
        bias : Tensor?,
        output : Tensor
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        in_features = input.shape[1]
        out_features = weight.shape[0]
        use_bias = bias ? 1_u32 : 0_u32

        pipeline = get_pipeline("linear_gelu_forward")
        bias_buf = bias.try(&.buffer) || input.buffer.not_nil!

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(weight.buffer.not_nil!, 1)
          encoder.set_buffer(bias_buf, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(batch.to_u32, 4)
          encoder.set_value(in_features.to_u32, 5)
          encoder.set_value(out_features.to_u32, 6)
          encoder.set_value(use_bias, 7)
          encoder.dispatch_2d(out_features, batch, {TILE_SIZE, TILE_SIZE})
        end
      end

      # LayerNorm forward
      # input: [batch, features]
      # gamma, beta: [features]
      # output: [batch, features]
      def layernorm_forward(
        input : Tensor,
        gamma : Tensor,
        beta : Tensor,
        output : Tensor,
        eps : Float32 = 1e-5_f32
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        features = input.shape[input.shape.ndim - 1]

        pipeline = get_pipeline("layernorm_forward")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(gamma.buffer.not_nil!, 1)
          encoder.set_buffer(beta.buffer.not_nil!, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(batch.to_u32, 4)
          encoder.set_value(features.to_u32, 5)
          encoder.set_value(eps, 6)
          encoder.dispatch_1d(batch)
        end
      end

      # Elementwise add: out = a + b
      def add(a : Tensor, b : Tensor, output : Tensor) : Nil
        ensure_initialized

        count = a.numel
        raise "Add size mismatch" if b.numel != count || output.numel != count

        pipeline = get_pipeline("add_tensors")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(a.buffer.not_nil!, 0)
          encoder.set_buffer(b.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(count.to_u32, 3)
          encoder.dispatch_1d(count, 256)
        end
      end

      # RMSNorm forward
      def rmsnorm_forward(
        input : Tensor,
        gamma : Tensor,
        output : Tensor,
        eps : Float32 = 1e-5_f32
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        features = input.shape[input.shape.ndim - 1]

        pipeline = get_pipeline("rmsnorm_forward")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(gamma.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(batch.to_u32, 3)
          encoder.set_value(features.to_u32, 4)
          encoder.set_value(eps, 5)
          encoder.dispatch_1d(batch)
        end
      end

      # Add bias: output = input + bias (broadcast over batch)
      def add_bias(
        input : Tensor,
        bias : Tensor,
        output : Tensor
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        features = input.shape[input.shape.ndim - 1]

        pipeline = get_pipeline("add_bias")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(bias.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(batch.to_u32, 3)
          encoder.set_value(features.to_u32, 4)
          encoder.dispatch_2d(features, batch)
        end
      end

      # Check if GPU is available for NN ops
      def available? : Bool
        Metal::Device.available?
      end

      # ============================================================================
      # Fused Attention Operations
      # ============================================================================

      # Fused scaled dot-product attention: output = softmax(Q @ K^T / sqrt(d)) @ V
      # Q, K, V: [batch_heads, seq_len, head_dim]
      # Output: [batch_heads, seq_len, head_dim]
      def fused_attention(
        q : Tensor,
        k : Tensor,
        v : Tensor,
        output : Tensor,
        scale : Float32
      ) : Nil
        ensure_initialized

        batch_heads = q.shape[0]
        seq_len = q.shape[1]
        head_dim = q.shape[2]

        # Use flash_attention for memory efficiency
        pipeline = get_pipeline("flash_attention")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(q.buffer.not_nil!, 0)
          encoder.set_buffer(k.buffer.not_nil!, 1)
          encoder.set_buffer(v.buffer.not_nil!, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(batch_heads.to_u32, 4)
          encoder.set_value(seq_len.to_u32, 5)
          encoder.set_value(head_dim.to_u32, 6)
          encoder.set_value(scale, 7)
          encoder.dispatch_2d(head_dim, batch_heads * seq_len, {TILE_SIZE, TILE_SIZE})
        end
      end

      # Fused attention with tiled optimization (for larger sequences)
      def fused_attention_tiled(
        q : Tensor,
        k : Tensor,
        v : Tensor,
        output : Tensor,
        scale : Float32
      ) : Nil
        ensure_initialized

        batch_heads = q.shape[0]
        seq_len = q.shape[1]
        head_dim = q.shape[2]

        pipeline = get_pipeline("fused_attention_tiled")

        # Each query gets one group, with one reduction slot per thread.
        threadgroup_size = 256
        scores_mem_size = seq_len * sizeof(Float32)
        reduction_mem_size = threadgroup_size * sizeof(Float32)

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(q.buffer.not_nil!, 0)
          encoder.set_buffer(k.buffer.not_nil!, 1)
          encoder.set_buffer(v.buffer.not_nil!, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(batch_heads.to_u32, 4)
          encoder.set_value(seq_len.to_u32, 5)
          encoder.set_value(head_dim.to_u32, 6)
          encoder.set_value(scale, 7)
          encoder.set_threadgroup_memory(scores_mem_size, 0)
          encoder.set_threadgroup_memory(reduction_mem_size, 1)
          encoder.dispatch_threadgroups({batch_heads * seq_len, 1, 1}, {threadgroup_size, 1, 1})
        end
      end

      # Softmax over last dimension
      # input/output: [rows, cols]
      def softmax(
        input : Tensor,
        output : Tensor
      ) : Nil
        ensure_initialized

        rows = input.shape[0]
        cols = input.shape[input.shape.ndim - 1]

        pipeline = get_pipeline("softmax_forward")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(rows.to_u32, 2)
          encoder.set_value(cols.to_u32, 3)
          encoder.dispatch_1d(rows)
        end
      end

      # Batched matrix multiply: C[b] = A[b] @ B[b]
      # A: [batch, M, K], B: [batch, K, N], C: [batch, M, N]
      def batched_matmul(
        a : Tensor,
        b : Tensor,
        c : Tensor
      ) : Nil
        ensure_initialized

        batch = a.shape[0]
        m = a.shape[1]
        k = a.shape[2]
        n = b.shape[2]

        pipeline = get_pipeline("batched_matmul")
        tile_mem_size = TILE_SIZE * TILE_SIZE * sizeof(Float32)

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(a.buffer.not_nil!, 0)
          encoder.set_buffer(b.buffer.not_nil!, 1)
          encoder.set_buffer(c.buffer.not_nil!, 2)
          encoder.set_value(batch.to_u32, 3)
          encoder.set_value(m.to_u32, 4)
          encoder.set_value(n.to_u32, 5)
          encoder.set_value(k.to_u32, 6)
          encoder.set_threadgroup_memory(tile_mem_size, 0)
          encoder.set_threadgroup_memory(tile_mem_size, 1)
          encoder.dispatch_3d(n, m, batch, {TILE_SIZE, TILE_SIZE, 1})
        end
      end

      # Batched matmul with transpose: C[b] = A[b] @ B[b]^T
      # A: [batch, M, K], B: [batch, N, K], C: [batch, M, N]
      def batched_matmul_tn(
        a : Tensor,
        b : Tensor,
        c : Tensor,
        scale : Float32 = 1.0_f32
      ) : Nil
        ensure_initialized

        batch = a.shape[0]
        m = a.shape[1]
        k = a.shape[2]
        n = b.shape[1]  # B is [batch, N, K], so N is shape[1]

        pipeline = get_pipeline("batched_matmul_tn")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(a.buffer.not_nil!, 0)
          encoder.set_buffer(b.buffer.not_nil!, 1)
          encoder.set_buffer(c.buffer.not_nil!, 2)
          encoder.set_value(batch.to_u32, 3)
          encoder.set_value(m.to_u32, 4)
          encoder.set_value(n.to_u32, 5)
          encoder.set_value(k.to_u32, 6)
          encoder.set_value(scale, 7)
          encoder.dispatch_3d(n, m, batch, {TILE_SIZE, TILE_SIZE, 1})
        end
      end

      # Reshape [batch, seq, embed] -> [batch * heads, seq, head_dim]
      def reshape_for_heads(
        input : Tensor,
        output : Tensor,
        batch : Int32,
        seq_len : Int32,
        num_heads : Int32,
        head_dim : Int32
      ) : Nil
        ensure_initialized

        pipeline = get_pipeline("reshape_for_heads")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(batch.to_u32, 2)
          encoder.set_value(seq_len.to_u32, 3)
          encoder.set_value(num_heads.to_u32, 4)
          encoder.set_value(head_dim.to_u32, 5)
          encoder.dispatch_3d(head_dim, seq_len, batch * num_heads, {TILE_SIZE, TILE_SIZE, 1})
        end
      end

      # Reshape [batch * heads, seq, head_dim] -> [batch, seq, embed]
      def reshape_from_heads(
        input : Tensor,
        output : Tensor,
        batch : Int32,
        seq_len : Int32,
        num_heads : Int32,
        head_dim : Int32
      ) : Nil
        ensure_initialized

        embed_dim = num_heads * head_dim
        pipeline = get_pipeline("reshape_from_heads")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(batch.to_u32, 2)
          encoder.set_value(seq_len.to_u32, 3)
          encoder.set_value(num_heads.to_u32, 4)
          encoder.set_value(head_dim.to_u32, 5)
          encoder.dispatch_3d(embed_dim, seq_len, batch, {TILE_SIZE, TILE_SIZE, 1})
        end
      end

      # Convert NCHW -> NHWC
      def nchw_to_nhwc(input : Tensor, output : Tensor) : Nil
        ensure_initialized

        batch = input.shape[0]
        channels = input.shape[1]
        height = input.shape[2]
        width = input.shape[3]

        pipeline = get_pipeline("nchw_to_nhwc")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(batch.to_u32, 2)
          encoder.set_value(channels.to_u32, 3)
          encoder.set_value(height.to_u32, 4)
          encoder.set_value(width.to_u32, 5)
          encoder.dispatch_3d(width, height, batch * channels, {8, 8, 4})
        end
      end

      # Apply RoPE to [batch, seq, embed]
      def rope_apply(
        input : Tensor,
        freqs : Tensor,
        output : Tensor,
        batch : Int32,
        seq_len : Int32,
        embed_dim : Int32,
        num_heads : Int32,
        head_dim : Int32,
        width : Int32
      ) : Nil
        ensure_initialized

        pipeline = get_pipeline("rope_apply")
        freqs_len = freqs.numel

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(freqs.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(batch.to_u32, 3)
          encoder.set_value(seq_len.to_u32, 4)
          encoder.set_value(embed_dim.to_u32, 5)
          encoder.set_value(num_heads.to_u32, 6)
          encoder.set_value(head_dim.to_u32, 7)
          encoder.set_value(width.to_u32, 8)
          encoder.set_value(freqs_len.to_u32, 9)
          encoder.dispatch_3d(embed_dim, seq_len, batch, {TILE_SIZE, TILE_SIZE, 1})
        end
      end

      # ============================================================================
      # Fused LayerNorm + Linear
      # ============================================================================

      # Fused LayerNorm + Linear: output = Linear(LayerNorm(input))
      def fused_layernorm_linear(
        input : Tensor,
        ln_gamma : Tensor,
        ln_beta : Tensor,
        weight : Tensor,
        bias : Tensor?,
        output : Tensor,
        eps : Float32 = 1e-5_f32
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        in_features = input.shape[input.shape.ndim - 1]
        out_features = weight.shape[0]
        use_bias = bias ? 1_u32 : 0_u32

        pipeline = get_pipeline("fused_layernorm_linear")
        bias_buf = bias.try(&.buffer) || input.buffer.not_nil!

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(ln_gamma.buffer.not_nil!, 1)
          encoder.set_buffer(ln_beta.buffer.not_nil!, 2)
          encoder.set_buffer(weight.buffer.not_nil!, 3)
          encoder.set_buffer(bias_buf, 4)
          encoder.set_buffer(output.buffer.not_nil!, 5)
          encoder.set_value(batch.to_u32, 6)
          encoder.set_value(in_features.to_u32, 7)
          encoder.set_value(out_features.to_u32, 8)
          encoder.set_value(eps, 9)
          encoder.set_value(use_bias, 10)
          encoder.dispatch_2d(out_features, batch, {TILE_SIZE, TILE_SIZE})
        end
      end

      # Fused LayerNorm + Linear + GELU
      def fused_layernorm_linear_gelu(
        input : Tensor,
        ln_gamma : Tensor,
        ln_beta : Tensor,
        weight : Tensor,
        bias : Tensor?,
        output : Tensor,
        eps : Float32 = 1e-5_f32
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        in_features = input.shape[input.shape.ndim - 1]
        out_features = weight.shape[0]
        use_bias = bias ? 1_u32 : 0_u32

        pipeline = get_pipeline("fused_layernorm_linear_gelu")
        bias_buf = bias.try(&.buffer) || input.buffer.not_nil!

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(ln_gamma.buffer.not_nil!, 1)
          encoder.set_buffer(ln_beta.buffer.not_nil!, 2)
          encoder.set_buffer(weight.buffer.not_nil!, 3)
          encoder.set_buffer(bias_buf, 4)
          encoder.set_buffer(output.buffer.not_nil!, 5)
          encoder.set_value(batch.to_u32, 6)
          encoder.set_value(in_features.to_u32, 7)
          encoder.set_value(out_features.to_u32, 8)
          encoder.set_value(eps, 9)
          encoder.set_value(use_bias, 10)
          encoder.dispatch_2d(out_features, batch, {TILE_SIZE, TILE_SIZE})
        end
      end

      # Keep VAE checkpoint weights in OIHW unless the exact HWIO Metal path is enabled.
      def image_vae_conv2d_weights(values : Array(Float32), shape : Shape, *, wide_vae_by_default : Bool = false) : {Tensor, Bool}
        out_channels, in_channels, kernel_h, kernel_w = shape.to_a
        default_flag = wide_vae_by_default ? "1" : "0"
        unless ENV.fetch("COGNI_IMAGE_VAE_CONV_CONTIGUOUS", default_flag) == "1" &&
               Metal::Device.instance.name == "Apple M2 Max" &&
               kernel_h == kernel_w && kernel_h.in?({1, 3}) && out_channels >= 64 &&
               (out_channels % 32 == 0 || out_channels == 144)
          return {Tensor.from_array(values, shape).to_gpu, false}
        end

        kernel_elements = kernel_h * kernel_w
        packed = Array(Float32).new(values.size, 0_f32)
        out_channels.times do |oc|
          in_channels.times do |ic|
            kernel_elements.times do |k|
              packed[(k * in_channels + ic) * out_channels + oc] = values[(oc * in_channels + ic) * kernel_elements + k]
            end
          end
        end
        {Tensor.from_array(packed, Shape.new(kernel_h, kernel_w, in_channels, out_channels)).to_gpu, true}
      end

      # The caller already checks M2 Max, HWIO layout, batch one and a 3x3 kernel.
      def image_vae_mma_32x32?(stride : Int32, padding : Int32, cin : Int32, cout : Int32) : Bool
        stride == 1 && padding == 1 && cin > 0 && cout > 0 &&
          cin % 16 == 0 && cout % 16 == 0 && ENV["COGNI_IMAGE_VAE_IMPLICIT_MMA_32X32"]? == "1"
      end

      # Conv2D forward: output = conv2d(input, weight) + bias
      # input: [batch, H, W, in_channels] (NHWC format)
      # weight: [out_channels, in_channels, kH, kW], or [kH, kW, in_channels, out_channels] with channel_contiguous
      # bias: [out_channels] or nil
      # output: [batch, H_out, W_out, out_channels]
      def conv2d_forward(
        input : Tensor,
        weight : Tensor,
        bias : Tensor?,
        output : Tensor,
        stride : Int32 = 1,
        padding : Int32 = 1,
        fuse_relu : Bool = false,
        rows_per_command : Int32? = nil,
        channel_contiguous : Bool = false,
        wide_vae_by_default : Bool = false,
      ) : Nil
        ensure_initialized

        batch = input.shape[0]
        in_h = input.shape[1]
        in_w = input.shape[2]
        in_channels = input.shape[3]

        if channel_contiguous
          unless batch == 1 && !fuse_relu && weight.shape[2] == in_channels
            raise ArgumentError.new("HWIO convolution requires one batch, matching input channels, and no fused ReLU")
          end
          kernel_h, kernel_w, out_channels = weight.shape[0], weight.shape[1], weight.shape[3]
        else
          out_channels, kernel_h, kernel_w = weight.shape[0], weight.shape[2], weight.shape[3]
        end

        out_h = (in_h + 2 * padding - kernel_h) // stride + 1
        out_w = (in_w + 2 * padding - kernel_w) // stride + 1

        use_bias = bias ? 1_u32 : 0_u32
        default_flag = wide_vae_by_default ? "1" : "0"
        implicit_mma = channel_contiguous && kernel_h == 3 && kernel_w == 3 &&
                       ENV.fetch("COGNI_IMAGE_VAE_IMPLICIT_MMA", default_flag) == "1" &&
                       Metal::Device.instance.name == "Apple M2 Max"
        # Aligned K32 panels execute the same K8 fragments as the K16 path.
        wide_implicit_mma = implicit_mma && stride == 1 && padding == 1 &&
                            in_channels % 32 == 0 && out_channels >= 128 &&
                            ENV.fetch("COGNI_IMAGE_VAE_IMPLICIT_MMA_WIDE", default_flag) == "1"
        kernel_name = if channel_contiguous
                        "conv2d_channel_contiguous"
                      elsif fuse_relu
                        "conv2d_forward_relu"
                      else
                        "conv2d_forward"
                      end
        tile32 = implicit_mma && image_vae_mma_32x32?(stride, padding, in_channels, out_channels)
        pipeline = if tile32
                     name = "conv2d_channel_contiguous_implicit_mma_32x32"
                     @@pipelines[name] ||= Metal::ComputePipeline.new(name, VAE_MMA_32X32_SOURCE, name)
                   elsif wide_implicit_mma
                     name = "conv2d_channel_contiguous_implicit_mma_wide"
                     @@pipelines[name] ||= Metal::ComputePipeline.new(
                       name, "#define COGNI_VAE_IMPLICIT_MMA_WIDE 1\n" + VAE_IMPLICIT_MMA_SOURCE, name)
                   elsif implicit_mma
                     name = "conv2d_channel_contiguous_implicit_mma"
                     @@pipelines[name] ||= Metal::ComputePipeline.new(name, VAE_IMPLICIT_MMA_SOURCE, name)
                   else
                     get_pipeline(kernel_name)
                   end

        # Create dummy bias buffer if not provided
        bias_buf = bias.try(&.buffer) || input.buffer.not_nil!

        rows_per_command = rows_per_command || out_h
        raise ArgumentError.new("convolution rows per command must be positive") unless rows_per_command > 0

        (0...out_h).step(rows_per_command) do |first_row|
          row_count = Math.min(rows_per_command, out_h - first_row)
          Metal::Dispatch.execute(pipeline) do |encoder|
            encoder.set_buffer(input.buffer.not_nil!, 0)
            encoder.set_buffer(weight.buffer.not_nil!, 1)
            encoder.set_buffer(bias_buf, 2)
            encoder.set_buffer(output.buffer.not_nil!, 3)
            encoder.set_value(batch.to_u32, 4)
            encoder.set_value(in_h.to_u32, 5)
            encoder.set_value(in_w.to_u32, 6)
            encoder.set_value(in_channels.to_u32, 7)
            encoder.set_value(out_channels.to_u32, 8)
            encoder.set_value(kernel_h.to_u32, 9)
            encoder.set_value(kernel_w.to_u32, 10)
            encoder.set_value(stride.to_u32, 11)
            encoder.set_value(padding.to_u32, 12)
            encoder.set_value(use_bias, 13)
            encoder.set_value(first_row.to_u32, 14)
            if implicit_mma
              encoder.set_value(row_count.to_u32, 15)
              channels_per_group = (tile32 || wide_implicit_mma) ? 32 : 16
              pixels_per_group = tile32 ? 32 : 16
              encoder.dispatch_threadgroups({(out_channels + channels_per_group - 1) // channels_per_group,
                                             (row_count * out_w + pixels_per_group - 1) // pixels_per_group, 1}, {128, 1, 1})
            elsif channel_contiguous
              encoder.dispatch_3d(out_channels, out_w, row_count, {32, 4, 1})
            else
              encoder.dispatch_3d(out_w, row_count, batch * out_channels, {8, 8, 4})
            end
          end
        end
      end

      # ============================================================
      # Upsampling Operations
      # ============================================================

      # Nearest neighbor 2x upsampling (GPU)
      # input: [batch, h, w, channels] NHWC
      # output: [batch, h*2, w*2, channels]
      def upsample_nearest_2x(input : Tensor, output : Tensor)
        ensure_initialized

        batch = input.shape[0]
        in_h = input.shape[1]
        in_w = input.shape[2]
        channels = input.shape[3]
        out_h = in_h * 2
        out_w = in_w * 2

        pipeline = get_pipeline("upsample_nearest_2x")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(batch.to_u32, 2)
          encoder.set_value(in_h.to_u32, 3)
          encoder.set_value(in_w.to_u32, 4)
          encoder.set_value(channels.to_u32, 5)

          encoder.dispatch_3d(out_w, out_h, batch * channels, {16, 16, 1})
        end
      end

      # Bilinear 2x upsampling (GPU, higher quality)
      def upsample_bilinear_2x(input : Tensor, output : Tensor)
        ensure_initialized

        batch = input.shape[0]
        in_h = input.shape[1]
        in_w = input.shape[2]
        channels = input.shape[3]
        out_h = in_h * 2
        out_w = in_w * 2

        pipeline = get_pipeline("upsample_bilinear_2x")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(batch.to_u32, 2)
          encoder.set_value(in_h.to_u32, 3)
          encoder.set_value(in_w.to_u32, 4)
          encoder.set_value(channels.to_u32, 5)

          encoder.dispatch_3d(out_w, out_h, batch * channels, {16, 16, 1})
        end
      end

      # Fused resize + normalize for image preprocessing
      # input: [h, w, 3] HWC in [0,1]
      # output: [3, out_h, out_w] CHW normalized
      def resize_normalize(input : Tensor, output : Tensor, out_h : Int32, out_w : Int32)
        ensure_initialized

        in_h = input.shape[0]
        in_w = input.shape[1]

        pipeline = get_pipeline("resize_normalize_nchw")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(in_h.to_u32, 2)
          encoder.set_value(in_w.to_u32, 3)
          encoder.set_value(out_h.to_u32, 4)
          encoder.set_value(out_w.to_u32, 5)

          encoder.dispatch_3d(out_w, out_h, 3, {16, 16, 1})
        end
      end

      # ReLU forward (standalone)
      def relu_forward(input : Tensor, output : Tensor)
        ensure_initialized

        numel = input.numel

        pipeline = get_pipeline("relu_forward")

        Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)

          encoder.dispatch_1d(numel, 256)
        end
      end
    end
  end
end
