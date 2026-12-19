require "./vae_decode"

{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  module ML::Ideogram46::Metal::VaeDecode
    # The reference branch consumes the mean of the native Flux2 VAE posterior.
    class Encoder
      private ROWS_PER_COMMAND = 16

      @conv_in : ConvLayer
      @down : Array(Array(ResidualBlock))
      @downsample : Array(ConvLayer)
      @mid_first : ResidualBlock
      @mid_attention : AttentionBlock
      @mid_second : ResidualBlock
      @norm_out : GroupNorm
      @conv_out : ConvLayer
      @quant : ConvLayer

      def initialize(model_dir : String)
        raise "Ideogram VAE encoder requires Apple Silicon Metal" unless ::ML::Metal::Device.available?
        checkpoint = DecoderCheckpoint.new(File.join(model_dir, "vae", "diffusion_pytorch_model.safetensors"))
        begin
          @conv_in = ConvLayer.new(checkpoint, "encoder.conv_in")
          @down = Array(Array(ResidualBlock)).new(4) do |level|
            Array(ResidualBlock).new(2) do |block|
              ResidualBlock.new(checkpoint, "encoder.down_blocks.#{level}.resnets.#{block}")
            end
          end
          @downsample = Array(ConvLayer).new(3) do |level|
            ConvLayer.new(checkpoint, "encoder.down_blocks.#{level}.downsamplers.0.conv")
          end
          @mid_first = ResidualBlock.new(checkpoint, "encoder.mid_block.resnets.0")
          @mid_attention = AttentionBlock.new(checkpoint, "encoder.mid_block.attentions.0")
          @mid_second = ResidualBlock.new(checkpoint, "encoder.mid_block.resnets.1")
          @norm_out = GroupNorm.new(checkpoint, "encoder.conv_norm_out")
          @conv_out = ConvLayer.new(checkpoint, "encoder.conv_out")
          @quant = ConvLayer.new(checkpoint, "quant_conv")
        ensure
          checkpoint.close
        end
        unless @conv_in.input_channels == OUTPUT_CHANNELS && @mid_attention.channels == 512 &&
               @conv_out.output_channels == 2 * LATENT_CHANNELS && @quant.output_channels == 2 * LATENT_CHANNELS
          raise ArgumentError.new("Ideogram VAE encoder weights differ from the pinned geometry")
        end
      end

      def encode_reference(rgba : Bytes, width : Int32, height : Int32) : Array(Float32)
        unless width == OUTPUT_WIDTH && height == OUTPUT_HEIGHT && rgba.size == width * height * 4
          raise ArgumentError.new("Native Ideogram reference crop must be 512×512 RGBA8")
        end

        reference = Latent.pack_reference(encode_moments(rgba, width, height))
        raise "Ideogram VAE returned non-finite reference latents" unless reference.all?(&.finite?)
        reference
      end

      # Image reconstruction uses decoder packing, not the 512px reference layout.
      def encode_for_decode(rgba : Bytes, width : Int32, height : Int32) : Array(Float32)
        gh, gw = Geometry.grid_for_size(width, height)
        raise ArgumentError.new("Expected RGBA8 pixels") unless rgba.size == width * height * 4
        values = Latent.pack_decoder(encode_moments(rgba, width, height), gh, gw)
        raise "Ideogram VAE returned non-finite latents" unless values.all?(&.finite?)
        values
      end

      private def encode_moments(rgba : Bytes, width : Int32, height : Int32) : Array(Float32)
        rgb = Array(Float32).new(width * height * OUTPUT_CHANNELS) do |index|
          pixel, channel = index.divmod(OUTPUT_CHANNELS)
          Latent.bf16(rgba[pixel * 4 + channel].to_f32 / 127.5_f32 - 1.0_f32)
        end
        rgb_tensor = ML::Tensor.from_array(rgb, ML::Shape.new(1, height, width, OUTPUT_CHANNELS)).to_gpu
        activation = @conv_in.forward(rgb_tensor, rows_per_command: ROWS_PER_COMMAND)
        @down.each_with_index do |blocks, level|
          blocks.each { |block| activation = block.forward(activation, rows_per_command: ROWS_PER_COMMAND) }
          if layer = @downsample[level]?
            padded = Kernels.pad_bottom_right(activation)
            activation = layer.forward(padded, stride: 2, padding: 0, rows_per_command: ROWS_PER_COMMAND)
          end
        end

        activation = @mid_first.forward(activation, rows_per_command: ROWS_PER_COMMAND)
        activation = @mid_attention.forward(activation)
        activation = @mid_second.forward(activation, rows_per_command: ROWS_PER_COMMAND)
        activation = @norm_out.forward(activation)
        Kernels.silu(activation)
        activation = @conv_out.forward(activation, rows_per_command: ROWS_PER_COMMAND)
        moments = @quant.forward(activation).to_cpu!
        moments.cpu_data.not_nil!
      end
    end
  end
{% end %}
