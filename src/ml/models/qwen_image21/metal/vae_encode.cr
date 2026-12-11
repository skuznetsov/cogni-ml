require "json"
require "../../../core/tensor"
require "../../../metal/dispatch"
require "../../../nn/gpu_ops"
require "./vae_decode"

module ML::QwenImage21::Metal::VaeEncode
  CHANNELS      = VaeDecode::CHANNELS
  SPATIAL_SCALE = VaeDecode::SPATIAL_SCALE

  module Input
    extend self

    # Match Diffusers VaeImageProcessor.pil_to_numpy + normalize for the pinned
    # pipeline: retain RGBA, convert byte samples to float32 [0,1], then 2*x-1.
    def normalized_rgba8(rgba_hwc : Array(UInt8), height : Int32, width : Int32) : Array(Float32)
      expected = height.to_i64 * width * VaeDecode::OUTPUT_CHANNELS
      unless height > 0 && width > 0 && rgba_hwc.size.to_i64 == expected
        raise ArgumentError.new("Qwen-Image 2.1 VAE RGBA input has #{rgba_hwc.size} bytes; expected #{expected} for HWC shape (#{height},#{width},4)")
      end

      Array(Float32).new(rgba_hwc.size) do |index|
        unit = rgba_hwc[index].to_f32 / 255.0_f32
        2.0_f32 * unit - 1.0_f32
      end
    end
  end

  alias AvgDown3D = ML::QwenImage21::Metal::VaeDecode::AvgDown3D

  {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
    class DownBlock
      @resnets : Array(VaeDecode::ResidualBlock)
      @downsample_conv : VaeDecode::ConvLayer?
      @input_channels : Int32
      @output_channels : Int32
      @temporal_factor : Int32
      @spatial_factor : Int32

      getter output_channels : Int32

      def initialize(checkpoint : VaeDecode::DecoderCheckpoint, index : Int32,
                     @input_channels : Int32, @output_channels : Int32,
                     downsample : Bool, @temporal_factor : Int32)
        @spatial_factor = downsample ? 2 : 1
        @resnets = Array(VaeDecode::ResidualBlock).new(2) do |block|
          prefix = "encoder.down_blocks.#{index}.resnets.#{block}"
          incoming = block == 0 ? @input_channels : @output_channels
          VaeDecode::ResidualBlock.new(checkpoint, prefix, incoming, @output_channels)
        end
        @downsample_conv = if downsample
                             VaeDecode::ConvLayer.new(checkpoint, "encoder.down_blocks.#{index}.downsampler.resample.1")
                           else
                             nil
                           end
        if conv = @downsample_conv
          unless conv.input_channels == @output_channels && conv.output_channels == @output_channels &&
                 conv.kernel_height == 3 && conv.kernel_width == 3
            raise ArgumentError.new("invalid Qwen-Image 2.1 VAE encoder downsample convolution at block #{index}")
          end
        end
      end

      def forward(input : ML::Tensor) : ML::Tensor
        unless input.shape[0] == 1 && input.shape[3] == @input_channels
          raise ArgumentError.new("Qwen-Image 2.1 VAE encoder down block expected #{@input_channels} input channels")
        end
        residual = VaeDecode::Kernels.avg_down3d_shortcut(
          input, @input_channels, @output_channels, @temporal_factor, @spatial_factor
        )
        activation = @resnets.reduce(input) { |current, block| block.forward(current) }
        if conv = @downsample_conv
          # Diffusers' downsample2d/3d path pads one zero row and column only on
          # the right/bottom before a valid stride-2 convolution.
          activation = VaeDecode::Kernels.pad_right_bottom(activation)
          activation = conv.forward(activation, 2, 0)
        end
        output = ML::Tensor.new(residual.shape, device: ML::Tensor::Device::GPU)
        ML::NN::GPUOps.add(residual, activation, output)
        output
      end
    end

    class MidBlock
      @first : VaeDecode::ResidualBlock
      @attention : VaeDecode::AttentionBlock
      @second : VaeDecode::ResidualBlock

      def initialize(checkpoint : VaeDecode::DecoderCheckpoint, channels : Int32)
        @first = VaeDecode::ResidualBlock.new(checkpoint, "encoder.mid_block.resnets.0", channels, channels)
        @attention = VaeDecode::AttentionBlock.new(checkpoint, "encoder.mid_block.attentions.0", channels)
        @second = VaeDecode::ResidualBlock.new(checkpoint, "encoder.mid_block.resnets.1", channels, channels)
      end

      def forward(input : ML::Tensor) : ML::Tensor
        @second.forward(@attention.forward(@first.forward(input)))
      end
    end

    class Encoder
      @conv_in : VaeDecode::ConvLayer
      @down_blocks : Array(DownBlock)
      @mid_block : MidBlock
      @norm_out : VaeDecode::RMSNorm
      @conv_out : VaeDecode::ConvLayer
      @quant_conv : VaeDecode::ConvLayer
      @latent_means : ML::Tensor
      @latent_stds : ML::Tensor

      def self.available? : Bool
        ML::Metal::Device.available?
      end

      def initialize(model_dir : String)
        raise "Qwen-Image 2.1 VAE encoder requires Apple Silicon Metal" unless self.class.available?
        vae_dir = File.join(model_dir, "vae")
        config_path = File.join(vae_dir, "config.json")
        checkpoint_path = File.join(vae_dir, "diffusion_pytorch_model.safetensors")
        raise ArgumentError.new("missing Qwen-Image 2.1 VAE config #{config_path}") unless File.file?(config_path)
        raise ArgumentError.new("missing Qwen-Image 2.1 VAE checkpoint #{checkpoint_path}") unless File.file?(checkpoint_path)
        config = JSON.parse(File.read(config_path))
        validate_config!(config)
        means = float_array(config, "latents_mean")
        stds = float_array(config, "latents_std")
        unless means.size == CHANNELS && stds.size == CHANNELS && means.all?(&.finite?) &&
               stds.all? { |value| value.finite? && value > 0.0_f32 }
          raise ArgumentError.new("Qwen-Image 2.1 VAE config must provide 64 finite means and positive standard deviations")
        end
        @latent_means = ML::Tensor.from_array(means, ML::Shape.new([CHANNELS])).to_gpu
        @latent_stds = ML::Tensor.from_array(stds, ML::Shape.new([CHANNELS])).to_gpu

        checkpoint = VaeDecode::DecoderCheckpoint.new(checkpoint_path)
        begin
          @conv_in = VaeDecode::ConvLayer.new(checkpoint, "encoder.conv_in")
          channels = [96, 96, 192, 384, 768, 768]
          temporal_factors = [1, 2, 2, 2, 1]
          @down_blocks = Array(DownBlock).new(5) do |index|
            DownBlock.new(checkpoint, index, channels[index], channels[index + 1], index < 4, temporal_factors[index])
          end
          @mid_block = MidBlock.new(checkpoint, 768)
          @norm_out = VaeDecode::RMSNorm.new(checkpoint, "encoder.norm_out", 768)
          @conv_out = VaeDecode::ConvLayer.new(checkpoint, "encoder.conv_out")
          @quant_conv = VaeDecode::ConvLayer.new(checkpoint, "quant_conv")
        ensure
          checkpoint.close
        end

        unless @conv_in.input_channels == VaeDecode::OUTPUT_CHANNELS && @conv_in.output_channels == 96 &&
               @conv_out.input_channels == 768 && @conv_out.output_channels == CHANNELS * 2 &&
               @quant_conv.input_channels == CHANNELS * 2 && @quant_conv.output_channels == CHANNELS * 2
          raise ArgumentError.new("Qwen-Image 2.1 VAE encoder tensors do not match the pinned architecture")
        end
      end

      # Encode one already-sized RGBA frame. The result uses the same
      # normalized tokens-HWC contract consumed by the Qwen-Image transformer.
      def encode_rgba8(rgba_hwc : Array(UInt8), height : Int32, width : Int32) : VaeDecode::LatentBundle
        unless height > 0 && width > 0 && height % (SPATIAL_SCALE * 2) == 0 && width % (SPATIAL_SCALE * 2) == 0
          raise ArgumentError.new("Qwen-Image 2.1 VAE encoder dimensions must be positive multiples of 32")
        end
        latent_height = height // SPATIAL_SCALE
        latent_width = width // SPATIAL_SCALE
        if latent_height > VaeDecode::MAX_LATENT_SIDE || latent_width > VaeDecode::MAX_LATENT_SIDE
          raise ArgumentError.new("Qwen-Image 2.1 VAE encoder latent side exceeds #{VaeDecode::MAX_LATENT_SIDE}")
        end
        VaeDecode::AttentionMemory.ensure_supported!(latent_height * latent_width)
        normalized = Input.normalized_rgba8(rgba_hwc, height, width)
        activation = ML::Tensor.from_array(normalized, ML::Shape.new(1, height, width, VaeDecode::OUTPUT_CHANNELS)).to_gpu
        activation = @conv_in.forward(activation)
        assert_shape!(activation, height, width, 96, "conv_in")

        @down_blocks.each_with_index do |block, index|
          activation = block.forward(activation)
          divisor = index < 4 ? (1 << (index + 1)) : 16
          assert_shape!(activation, height // divisor, width // divisor, block.output_channels, "down block #{index}")
        end

        activation = @mid_block.forward(activation)
        activation = @norm_out.forward(activation)
        VaeDecode::Kernels.silu(activation)
        activation = @conv_out.forward(activation)
        activation = @quant_conv.forward(activation)
        assert_shape!(activation, latent_height, latent_width, CHANNELS * 2, "quant_conv")

        normalized_latents = VaeDecode::Kernels.posterior_mode_normalize(activation, @latent_means, @latent_stds)
        normalized_latents.to_cpu!
        values = normalized_latents.cpu_data.not_nil!.dup
        values.each_with_index do |value, index|
          raise "Qwen-Image 2.1 VAE encoder returned NaN or infinity at #{index}" unless value.finite?
        end
        VaeDecode::LatentBundle.new(latent_height, latent_width, values)
      end

      private def validate_config!(config : JSON::Any) : Nil
        unless config["_class_name"]?.try(&.as_s?) == "AutoencoderKLQwenImage21" &&
               config["z_dim"]?.try(&.as_i?) == CHANNELS &&
               config["in_channels"]?.try(&.as_i?) == VaeDecode::OUTPUT_CHANNELS &&
               config["scale_factor_spatial"]?.try(&.as_i?) == SPATIAL_SCALE &&
               config["base_dim"]?.try(&.as_i?) == 96 &&
               config["is_residual"]?.try(&.as_bool?) == true &&
               config["num_res_blocks"]?.try(&.as_i?) == 2
          raise ArgumentError.new("Qwen-Image 2.1 VAE config does not match the pinned encoder architecture")
        end
        dim_mult = config["dim_mult"]?.try(&.as_a?.try(&.map(&.as_i)))
        unless dim_mult == [1_i64, 2_i64, 4_i64, 8_i64, 8_i64]
          raise ArgumentError.new("Qwen-Image 2.1 VAE dim_mult must equal [1,2,4,8,8]")
        end
        temporal = config["temperal_downsample"]?.try(&.as_a?.try(&.map(&.as_bool)))
        unless temporal == [false, true, true, true]
          raise ArgumentError.new("Qwen-Image 2.1 VAE temporal downsample config is unsupported")
        end
      end

      private def float_array(config : JSON::Any, key : String) : Array(Float32)
        values = config[key]?.try(&.as_a?) || raise ArgumentError.new("Qwen-Image 2.1 VAE config is missing #{key}")
        values.map do |entry|
          value = entry.as_f?.try(&.to_f32) || entry.as_i?.try(&.to_f32)
          value || raise ArgumentError.new("Qwen-Image 2.1 VAE config #{key} must contain numbers")
        end
      end

      private def assert_shape!(tensor : ML::Tensor, height : Int32, width : Int32,
                                channels : Int32, stage : String) : Nil
        unless tensor.shape[0] == 1 && tensor.shape[1] == height && tensor.shape[2] == width && tensor.shape[3] == channels
          raise "Qwen-Image 2.1 VAE encoder #{stage} produced unexpected geometry #{tensor.shape}; expected [1,#{height},#{width},#{channels}]"
        end
      end
    end
  {% end %}
end
