require "json"
require "../../../core/tensor"
require "../../../formats/safetensors/reader"
require "../../../metal/dispatch"
require "../../../nn/gpu_ops"
{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "fiber/execution_context/isolated"
{% end %}

module ML::QwenImage21::Metal::VaeDecode
  FORMAT          = "qwen-image21-latents-v1"
  MODEL_ID        = "Qwen/Qwen-Image-2.1"
  CHANNELS        =  64
  SPATIAL_SCALE   =  16
  OUTPUT_CHANNELS =   4
  MAX_LATENT_SIDE = 256

  def self.reclaim_cached_scratch?(cached : Bool, device : String, height : Int32, width : Int32,
                                   setting : String? = ENV["COGNI_IMAGE_VAE_RECLAIM"]?) : Bool
    cached && (setting.nil? || setting == "1") && device == "Apple M2 Max" && height == 64 && width == 64
  end

  struct LatentBundle
    getter latent_height : Int32
    getter latent_width : Int32
    getter values : Array(Float32)

    def initialize(@latent_height, @latent_width, @values)
    end

    def self.load(manifest_path : String) : self
      manifest = begin
        JSON.parse(File.read(manifest_path))
      rescue ex : JSON::ParseException
        raise ArgumentError.new("cannot read latent manifest: #{ex.message}")
      rescue ex : File::Error
        raise ArgumentError.new("cannot read latent manifest: #{ex.message}")
      end

      raise ArgumentError.new("latent manifest must be a JSON object") unless manifest.as_h?
      expected = {
        "format"   => FORMAT,
        "model_id" => MODEL_ID,
        "layout"   => "tokens_hwc",
        "channels" => CHANNELS,
        "dtype"    => "float32-le",
        "scaling"  => "diffusers_normalized",
      }
      expected.each do |key, value|
        unless manifest[key]?.try(&.raw) == value
          raise ArgumentError.new("manifest #{key.inspect} must equal #{value.inspect}")
        end
      end

      height = positive_int(manifest, "latent_height")
      width = positive_int(manifest, "latent_width")
      if height > MAX_LATENT_SIDE || width > MAX_LATENT_SIDE
        raise ArgumentError.new("latent side exceeds #{MAX_LATENT_SIDE}; refusing an unexpectedly large VAE decode")
      end
      if height.odd? || width.odd?
        raise ArgumentError.new("latent height and width must both be even for the Qwen-Image 2.1 pipeline")
      end

      expected_height = height * SPATIAL_SCALE
      expected_width = width * SPATIAL_SCALE
      unless integer_value(manifest, "image_height") == expected_height
        raise ArgumentError.new("manifest image_height must equal #{expected_height}")
      end
      unless integer_value(manifest, "image_width") == expected_width
        raise ArgumentError.new("manifest image_width must equal #{expected_width}")
      end

      payload_name = manifest["payload"]?.try(&.as_s?)
      raise ArgumentError.new("manifest payload must name a raw latent file") unless payload_name && !payload_name.empty?
      unless File.basename(payload_name) == payload_name && payload_name != "." && payload_name != ".."
        raise ArgumentError.new("manifest payload must be a filename in the manifest directory")
      end

      value_count = height * width * CHANNELS
      expected_bytes = value_count.to_i64 * sizeof(Float32)
      unless integer_value(manifest, "payload_bytes") == expected_bytes
        raise ArgumentError.new("manifest payload_bytes must equal #{expected_bytes}")
      end

      payload_path = File.join(File.dirname(manifest_path), payload_name)
      bytes = begin
        payload = File.read(payload_path)
        payload.to_slice
      rescue ex : File::Error
        raise ArgumentError.new("cannot read latent payload: #{ex.message}")
      end
      unless bytes.size.to_i64 == expected_bytes
        raise ArgumentError.new("latent payload has #{bytes.size} bytes; expected exactly #{expected_bytes} for HWC shape (#{height}, #{width}, #{CHANNELS})")
      end

      values = Array(Float32).new(value_count) do |index|
        value = IO::ByteFormat::LittleEndian.decode(Float32, bytes[index * sizeof(Float32), sizeof(Float32)])
        raise ArgumentError.new("latent payload contains NaN or infinity") unless value.finite?
        value
      end

      new(height.to_i32, width.to_i32, values)
    end

    private def self.positive_int(manifest : JSON::Any, key : String) : Int64
      value = integer_value(manifest, key)
      raise ArgumentError.new("manifest #{key} must be a positive integer") unless value > 0
      value
    end

    private def self.integer_value(manifest : JSON::Any, key : String) : Int64
      value = manifest[key]?.try(&.as_i?)
      raise ArgumentError.new("manifest #{key} must be an integer") unless value
      value.to_i64
    end
  end

  module Latent
    extend self

    # Convert plain spatial token-major HWC values to NHWC and restore the
    # channel statistics expected by the pinned Diffusers VAE.
    def prepare(values : Array(Float32), height : Int32, width : Int32,
                means : Array(Float32), stds : Array(Float32)) : Array(Float32)
      expected = height.to_i64 * width * CHANNELS
      unless height > 0 && width > 0 && values.size.to_i64 == expected
        raise ArgumentError.new("Qwen-Image 2.1 VAE expects plain tokens_hwc [#{height},#{width},#{CHANNELS}]")
      end
      unless means.size == CHANNELS && stds.size == CHANNELS
        raise ArgumentError.new("Qwen-Image 2.1 VAE requires 64 latent means and standard deviations")
      end

      Array(Float32).new(values.size) do |index|
        value = values[index]
        raise ArgumentError.new("latent payload contains NaN or infinity") unless value.finite?
        channel = index % CHANNELS
        normalized = value * stds[channel] + means[channel]
        raise ArgumentError.new("denormalized latent contains NaN or infinity") unless normalized.finite?
        normalized
      end
    end
  end

  module Pixels
    extend self

    # Match the pinned script's F32 arithmetic and torch.round ties-to-even:
    # [-1,1] -> ([0,1] * 255). Keep the fourth VAE channel as alpha.
    def rgba8(values : Array(Float32), height : Int32, width : Int32) : Array(UInt8)
      expected = height.to_i64 * width * OUTPUT_CHANNELS
      unless height > 0 && width > 0 && values.size.to_i64 == expected
        raise ArgumentError.new("Qwen-Image 2.1 VAE RGBA tensor has #{values.size} values; expected #{expected}")
      end

      Array(UInt8).new(values.size) do |index|
        value = values[index]
        raise ArgumentError.new("VAE returned NaN or infinity") unless value.finite?
        unit = (value / 2.0_f32 + 0.5_f32).clamp(0.0_f32, 1.0_f32)
        round_ties_even(unit * 255.0_f32).to_u8
      end
    end

    # The residual upsample path is QwenImage21DupUp3D(..., first_chunk=True).
    # It repeats each input channel, reshapes [out, temporal, y, x], then keeps
    # the last temporal replica. Expose its mapping for focused contract tests.
    def duplicate_upsample_source_channel(input_channels : Int32, output_channels : Int32,
                                          output_channel : Int32,
                                          sub_y : Int32, sub_x : Int32,
                                          temporal_factor : Int32) : Int32
      unless input_channels > 0 && output_channels > 0 && output_channel >= 0 && output_channel < output_channels &&
             sub_y.in?(0..1) && sub_x.in?(0..1) && temporal_factor.in?({1, 2})
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE duplicate-upsample coordinates")
      end
      repeats = duplicate_upsample_repeats(input_channels, output_channels, temporal_factor)
      factor = temporal_factor * 4
      expanded = output_channel.to_i64 * factor + (temporal_factor - 1) * 4 + sub_y * 2 + sub_x
      source_channel = expanded // repeats
      unless source_channel < input_channels
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE duplicate-upsample channel mapping")
      end
      source_channel.to_i32
    end

    # Shared by the host contract and Metal dispatch so the CPU regression
    # checks the exact repeat count consumed by the shader.
    def duplicate_upsample_repeats(input_channels : Int32, output_channels : Int32,
                                   temporal_factor : Int32) : Int32
      unless input_channels > 0 && output_channels > 0 && temporal_factor.in?({1, 2})
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE duplicate-upsample channel geometry")
      end
      factor = temporal_factor * 4
      numerator = output_channels.to_i64 * factor
      unless numerator % input_channels == 0
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE duplicate-upsample channel geometry")
      end
      repeats = numerator // input_channels
      unless repeats > 0 && repeats <= Int32::MAX
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE duplicate-upsample repeat count")
      end
      repeats.to_i32
    end

    private def self.round_ties_even(value : Float32) : Int32
      lower = value.floor.to_i32
      fraction = value - lower.to_f32
      if fraction > 0.5_f32
        lower + 1
      elsif fraction < 0.5_f32 || lower.even?
        lower
      else
        lower + 1
      end
    end

    def write_rgba_f32(path : String, values : Array(Float32), height : Int32, width : Int32) : Nil
      expected = height.to_i64 * width * OUTPUT_CHANNELS
      unless height > 0 && width > 0 && values.size.to_i64 == expected
        raise ArgumentError.new("Qwen-Image 2.1 VAE RGBA tensor has #{values.size} values; expected #{expected}")
      end
      bytes = Bytes.new(values.size * sizeof(Float32))
      values.each_with_index do |value, index|
        bits = value.unsafe_as(UInt32)
        offset = index * sizeof(Float32)
        bytes[offset] = (bits & 0xff_u32).to_u8
        bytes[offset + 1] = ((bits >> 8) & 0xff_u32).to_u8
        bytes[offset + 2] = ((bits >> 16) & 0xff_u32).to_u8
        bytes[offset + 3] = ((bits >> 24) & 0xff_u32).to_u8
      end
      File.open(path, "wb") { |file| file.write(bytes) }
    end
  end

  module WeightLayout
    extend self

    def convolution_shape(shape : Array(Int64)) : Array(Int32)
      unless shape.size == 4 && shape.all? { |dimension| dimension > 0 && dimension <= Int32::MAX }
        raise ArgumentError.new("Qwen-Image 2.1 VAE convolution weight must be a positive OIHW F32 tensor")
      end
      shape.map(&.to_i32)
    end
  end

  # CPU contract for QwenImage21AvgDown3D's channel/spatial reshape. The Metal
  # shortcut kernel uses the same group geometry; keeping this host reference
  # available lets focused tests validate the non-obvious temporal/channel map.
  module AvgDown3D
    extend self

    def group_size(input_channels : Int32, output_channels : Int32,
                   temporal_factor : Int32, spatial_factor : Int32) : Int32
      unless input_channels > 0 && output_channels > 0 &&
             temporal_factor.in?({1, 2}) && spatial_factor.in?({1, 2})
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE average-down channel geometry")
      end
      factor = temporal_factor * spatial_factor * spatial_factor
      numerator = input_channels.to_i64 * factor
      unless numerator % output_channels == 0
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE average-down channel geometry")
      end
      value = numerator // output_channels
      unless value > 0 && value <= Int32::MAX
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE average-down group size")
      end
      value.to_i32
    end

    def reduce(values : Array(Float32), height : Int32, width : Int32,
               input_channels : Int32, output_channels : Int32,
               temporal_factor : Int32, spatial_factor : Int32) : Array(Float32)
      groups = group_size(input_channels, output_channels, temporal_factor, spatial_factor)
      expected = height.to_i64 * width * input_channels
      unless height > 0 && width > 0 && values.size.to_i64 == expected &&
             height % spatial_factor == 0 && width % spatial_factor == 0
        raise ArgumentError.new("invalid Qwen-Image 2.1 VAE average-down input geometry")
      end
      factor = temporal_factor * spatial_factor * spatial_factor
      output_height = height // spatial_factor
      output_width = width // spatial_factor
      Array(Float32).new(output_height * output_width * output_channels) do |index|
        output_channel = index % output_channels
        pixel = index // output_channels
        output_y = pixel // output_width
        output_x = pixel % output_width
        sum = 0.0_f32
        groups.times do |group|
          expanded = output_channel * groups + group
          source_channel = expanded // factor
          within = expanded % factor
          temporal_slot = within // (spatial_factor * spatial_factor)
          within_spatial = within % (spatial_factor * spatial_factor)
          sub_y = within_spatial // spatial_factor
          sub_x = within_spatial % spatial_factor
          # AvgDown3D pads a missing frame on the left, so temporal slot zero
          # is zero and slot one is the single source frame.
          next if temporal_factor == 2 && temporal_slot == 0
          source_y = output_y * spatial_factor + sub_y
          source_x = output_x * spatial_factor + sub_x
          source_index = (source_y * width + source_x) * input_channels + source_channel
          sum += values[source_index]
        end
        sum / groups.to_f32
      end
    end
  end

  module AttentionMemory
    extend self

    # GPUOps.fused_attention_tiled requests seq_len*4 bytes for scores and
    # 256*4 bytes for reduction. Keep within the conservative 32 KiB Apple
    # threadgroup budget so a large latent fails before Metal dispatch.
    THREADGROUP_BUDGET_BYTES = 32 * 1024
    REDUCTION_BYTES          = 256 * sizeof(Float32)

    def threadgroup_bytes(sequence : Int32) : Int64
      return Int64::MAX if sequence < 0
      sequence.to_i64 * sizeof(Float32) + REDUCTION_BYTES
    end

    def supported?(sequence : Int32) : Bool
      sequence > 0 && threadgroup_bytes(sequence) <= THREADGROUP_BUDGET_BYTES
    end

    def ensure_supported!(sequence : Int32) : Nil
      bytes = threadgroup_bytes(sequence)
      unless supported?(sequence)
        raise ArgumentError.new("Qwen-Image 2.1 VAE attention needs #{bytes} bytes of threadgroup memory for sequence #{sequence}; supported maximum is #{THREADGROUP_BUDGET_BYTES} bytes")
      end
    end
  end

  {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
    # Shared checkpoint and layer primitives also back the native encoder.
    class DecoderCheckpoint
      @reader : ML::GGUF::SafetensorsFile
      @file_size : Int64

      def initialize(path : String)
        reader = ML::GGUF::SafetensorsFile.new(path)
        begin
          file_size = File.size(path)
          reader.tensors.each do |info|
            unless info.data_start >= 0 && info.data_end >= info.data_start &&
                   reader.data_offset + info.data_end <= file_size
              raise ArgumentError.new("invalid Qwen-Image 2.1 VAE Safetensors extent for #{info.name}")
            end
          end
        rescue ex
          reader.close
          raise ex
        end
        @reader = reader
        @file_size = file_size
      end

      def close : Nil
        @reader.close
      end

      # Read the still-image decoder in file order. The normal mmap reader
      # remains authoritative and builds all Metal weights on the owner thread.
      def prefetch_decoder : Int64
        ranges = [] of Tuple(Int64, Int64)
        @reader.tensors.sort_by(&.data_start).each do |info|
          next unless info.name.starts_with?("decoder.") || info.name.starts_with?("post_quant_conv.")
          next if info.name.includes?(".upsampler.time_conv.")
          if (last = ranges.last?) && last[1] == info.data_start
            ranges[-1] = {last[0], info.data_end}
          else
            ranges << {info.data_start, info.data_end}
          end
        end

        buffer = Bytes.new(1024 * 1024)
        total = 0_i64
        File.open(@reader.path, "rb") do |io|
          ranges.each do |first, limit|
            io.seek(@reader.data_offset + first)
            remaining = limit - first
            while remaining > 0
              size = Math.min(remaining, buffer.size).to_i
              io.read_fully(buffer[0, size])
              remaining -= size
              total += size
            end
          end
        end
        total
      end

      def has?(name : String) : Bool
        !@reader.tensor(name).nil?
      end

      def shape(name : String) : Array(Int64)
        info = @reader.tensor(name) || raise ArgumentError.new("missing Qwen-Image 2.1 VAE tensor #{name}")
        info.shape
      end

      def read_f32(name : String) : Array(Float32)
        info = @reader.tensor(name) || raise ArgumentError.new("missing Qwen-Image 2.1 VAE tensor #{name}")
        unless info.dtype.f32?
          raise ArgumentError.new("Qwen-Image 2.1 VAE expects F32 weights; #{name} is #{info.dtype}")
        end
        expected_bytes = info.n_elements * sizeof(Float32)
        unless info.n_elements > 0 && info.n_elements <= Int32::MAX && expected_bytes == info.data_bytes &&
               @reader.data_offset + info.data_end <= @file_size
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE tensor extent for #{name}")
        end
        @reader.read_tensor_f32(info)
      end
    end

    # A hint only. Always join on exit, including denoise failure. Keep the
    # decoder and its Metal allocation lifetime outside the DiT lifetime.
    class DecoderPreload
      @context : Fiber::ExecutionContext::Isolated?
      @failure : Exception?
      @started : Time::Instant?
      @finished : Time::Instant?
      @bytes = 0_i64

      def self.enabled?(cached : Bool, device : String, height : Int32, width : Int32,
                        setting : String? = ENV["QWEN_IMAGE21_VAE_OVERLAP"]?) : Bool
        setting == "1" && !cached && device == "Apple M2 Max" && height == 64 && width == 64
      end

      def initialize(@model_dir : String)
      end

      def start : Nil
        raise "VAE preload already started" if @context || @failure
        begin
          @context = Fiber::ExecutionContext::Isolated.new("qwen-vae-prefetch") do
            begin
              @started = Time.instant
              checkpoint = DecoderCheckpoint.new(File.join(@model_dir, "vae", "diffusion_pytorch_model.safetensors"))
              begin
                @bytes = checkpoint.prefetch_decoder
              ensure
                checkpoint.close
              end
              @finished = Time.instant
            rescue ex
              @failure = ex
            end
          end
        rescue ex
          @failure = ex
        end
      end

      def finish(denoised_at : Time::Instant, timing : Bool = false) : Int64?
        wait_started = Time.instant
        @context.try(&.wait)
        waited = Time.instant - wait_started
        if error = @failure
          puts "vae_overlap_skipped reason=#{error.class}" if timing
          return nil
        end
        return nil if @bytes == 0
        if timing
          started = @started.not_nil!
          finished = @finished.not_nil!
          hidden = ({finished, denoised_at}.min - started).clamp(Time::Span.zero, finished - started)
          puts "vae_overlap_bytes=#{@bytes}"
          puts "vae_overlap_done load_ms=#{(finished - started).total_milliseconds.round(3)} " \
               "hidden_ms=#{hidden.total_milliseconds.round(3)} wait_ms=#{waited.total_milliseconds.round(3)}"
        end
        @bytes
      end

      def close : Nil
        @context.try(&.wait)
      end
    end

    module Kernels
      extend self

      SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/qwen_image21/vae.metal") }}
      THREADS = 256

      def silu(tensor : ML::Tensor) : Nil
        pipeline = get_pipeline("qwen_image21_vae_silu")
        count = tensor.numel
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(tensor.buffer.not_nil!, 0, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(count.to_u32, 1)
          encoder.dispatch_1d(count, THREADS)
        end
      end

      def rms_norm(input : ML::Tensor, gamma : ML::Tensor, channels : Int32) : ML::Tensor
        unless input.shape[0] == 1 && input.shape[3] == channels
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE RMSNorm geometry")
        end
        height = input.shape[1]
        width = input.shape[2]
        output = ML::Tensor.new(1, height, width, channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_rms_norm")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(gamma.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(height.to_u32, 3)
          encoder.set_value(width.to_u32, 4)
          encoder.set_value(channels.to_u32, 5)
          encoder.set_value(Math.sqrt(channels.to_f32).to_f32, 6)
          encoder.dispatch_1d(height * width, THREADS)
        end
        output
      end

      def split_qkv(input : ML::Tensor, sequence : Int32, channels : Int32) : {ML::Tensor, ML::Tensor, ML::Tensor}
        query = ML::Tensor.new(1, sequence, channels, device: ML::Tensor::Device::GPU)
        key = ML::Tensor.new(1, sequence, channels, device: ML::Tensor::Device::GPU)
        value = ML::Tensor.new(1, sequence, channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_split_qkv")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(query.buffer.not_nil!, 1)
          encoder.set_buffer(key.buffer.not_nil!, 2)
          encoder.set_buffer(value.buffer.not_nil!, 3)
          encoder.set_value(sequence.to_u32, 4)
          encoder.set_value(channels.to_u32, 5)
          encoder.dispatch_1d(sequence * channels, THREADS)
        end
        {query, key, value}
      end

      def duplicate_upsample_add(input : ML::Tensor, learned : ML::Tensor,
                                 input_channels : Int32, output_channels : Int32,
                                 temporal_factor : Int32) : ML::Tensor
        height = input.shape[1]
        width = input.shape[2]
        output_height = height * 2
        output_width = width * 2
        unless learned.shape[0] == 1 && learned.shape[1] == output_height &&
               learned.shape[2] == output_width && learned.shape[3] == output_channels
          raise ArgumentError.new("Qwen-Image 2.1 VAE upsample residual shape mismatch")
        end
        repeats = Pixels.duplicate_upsample_repeats(input_channels, output_channels, temporal_factor)
        output = ML::Tensor.new(1, output_height, output_width, output_channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_dup_upsample_add")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(learned.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(height.to_u32, 3)
          encoder.set_value(width.to_u32, 4)
          encoder.set_value(input_channels.to_u32, 5)
          encoder.set_value(output_channels.to_u32, 6)
          encoder.set_value(temporal_factor.to_u32, 7)
          encoder.set_value(repeats.to_u32, 8)
          encoder.dispatch_3d(output_width, output_height, output_channels, {8, 8, 4})
        end
        output
      end

      def pad_right_bottom(input : ML::Tensor) : ML::Tensor
        height = input.shape[1]
        width = input.shape[2]
        channels = input.shape[3]
        output = ML::Tensor.new(1, height + 1, width + 1, channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_pad_right_bottom")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(height.to_u32, 2)
          encoder.set_value(width.to_u32, 3)
          encoder.set_value(channels.to_u32, 4)
          encoder.dispatch_1d((height + 1) * (width + 1) * channels, THREADS)
        end
        output
      end

      def avg_down3d_shortcut(input : ML::Tensor, input_channels : Int32,
                              output_channels : Int32, temporal_factor : Int32,
                              spatial_factor : Int32) : ML::Tensor
        height = input.shape[1]
        width = input.shape[2]
        group_size = AvgDown3D.group_size(input_channels, output_channels, temporal_factor, spatial_factor)
        unless input.shape[0] == 1 && input.shape[3] == input_channels &&
               height % spatial_factor == 0 && width % spatial_factor == 0
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE average-down input geometry")
        end
        output_height = height // spatial_factor
        output_width = width // spatial_factor
        output = ML::Tensor.new(1, output_height, output_width, output_channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_avg_down3d_shortcut")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(height.to_u32, 2)
          encoder.set_value(width.to_u32, 3)
          encoder.set_value(input_channels.to_u32, 4)
          encoder.set_value(output_channels.to_u32, 5)
          encoder.set_value(temporal_factor.to_u32, 6)
          encoder.set_value(spatial_factor.to_u32, 7)
          encoder.set_value(group_size.to_u32, 8)
          encoder.dispatch_3d(output_width, output_height, output_channels, {8, 8, 4})
        end
        output
      end

      def denormalize_latents(input : ML::MetalBuffer, height : Int32, width : Int32,
                              means : Array(Float32), stds : Array(Float32)) : ML::Tensor
        unless height.in?(1..MAX_LATENT_SIDE) && width.in?(1..MAX_LATENT_SIDE) &&
               input.valid? && input.size == height * width * CHANNELS * sizeof(Float32) &&
               means.size == CHANNELS && stds.size == CHANNELS
          raise ArgumentError.new("invalid Qwen-Image 2.1 resident VAE latent geometry")
        end

        output = ML::Tensor.new(1, height, width, CHANNELS, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_denormalize_latents")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input, 0)
          encoder.set_bytes(means.to_unsafe.as(Void*), CHANNELS * sizeof(Float32), 1)
          encoder.set_bytes(stds.to_unsafe.as(Void*), CHANNELS * sizeof(Float32), 2)
          encoder.set_buffer(output.buffer.not_nil!, 3, ML::Metal::BufferAccess::Write)
          encoder.set_value(output.numel.to_u32, 4)
          encoder.set_value(CHANNELS.to_u32, 5)
          encoder.dispatch_1d(output.numel, THREADS)
        end
        output
      end

      def posterior_mode_normalize(input : ML::Tensor, means : ML::Tensor,
                                   stds : ML::Tensor) : ML::Tensor
        unless input.shape[0] == 1 && input.shape[3] == CHANNELS * 2 &&
               means.shape == ML::Shape.new([CHANNELS]) && stds.shape == ML::Shape.new([CHANNELS])
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE posterior geometry")
        end
        height = input.shape[1]
        width = input.shape[2]
        output = ML::Tensor.new(1, height, width, CHANNELS, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("qwen_image21_vae_posterior_mode_normalize")
        count = height * width * CHANNELS
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(means.buffer.not_nil!, 1)
          encoder.set_buffer(stds.buffer.not_nil!, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(count.to_u32, 4)
          encoder.set_value(CHANNELS.to_u32, 5)
          encoder.dispatch_1d(count, THREADS)
        end
        output
      end

      private def get_pipeline(name : String) : ML::Metal::ComputePipeline
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= THREADS
          raise "Unsupported Metal SIMD layout for Qwen-Image 2.1 VAE decoder"
        end
        pipeline
      end
    end

    class ConvLayer
      # Large spatial stages can exceed the macOS GPU interactivity limit.
      # Partition output rows while keeping each pixel's accumulation order.
      MAX_MACS_PER_COMMAND = 4_000_000_000_i64

      getter input_channels : Int32
      getter output_channels : Int32
      getter kernel_height : Int32
      getter kernel_width : Int32

      @weight : ML::Tensor
      @bias : ML::Tensor
      @channel_contiguous : Bool

      def initialize(checkpoint : DecoderCheckpoint, prefix : String)
        weight_name = "#{prefix}.weight"
        shape = WeightLayout.convolution_shape(checkpoint.shape(weight_name))
        @output_channels, @input_channels, @kernel_height, @kernel_width = shape
        unless @kernel_height == @kernel_width && {@kernel_height, @kernel_width}.all? { |size| size.in?({1, 3}) }
          raise ArgumentError.new("unsupported Qwen-Image 2.1 VAE spatial convolution shape for #{weight_name}")
        end
        weights = checkpoint.read_f32(weight_name)
        biases = checkpoint.read_f32("#{prefix}.bias")
        unless biases.size == @output_channels
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE bias shape for #{prefix}")
        end
        @weight, @channel_contiguous = ML::NN::GPUOps.image_vae_conv2d_weights(weights, ML::Shape.new(shape),
          wide_vae_by_default: true)
        @bias = ML::Tensor.from_array(biases, ML::Shape.new([@output_channels])).to_gpu
      end

      def preview_parameters : {Array(Float32), Array(Float32)}
        unless !@channel_contiguous && @kernel_height == 3 && @kernel_width == 3
          raise ArgumentError.new("expected OIHW preview projection")
        end
        {@weight.buffer.not_nil!.read(@weight.numel), @bias.buffer.not_nil!.read(@bias.numel)}
      end

      def forward(input : ML::Tensor) : ML::Tensor
        forward(input, 1, @kernel_height // 2)
      end

      def forward(input : ML::Tensor, stride : Int32, padding : Int32) : ML::Tensor
        unless input.shape[0] == 1 && input.shape[3] == @input_channels
          raise ArgumentError.new("Qwen-Image 2.1 VAE convolution expected #{@input_channels} input channels")
        end
        height = input.shape[1]
        width = input.shape[2]
        unless stride > 0 && padding >= 0
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE convolution stride or padding")
        end
        output_height = (height + 2 * padding - @kernel_height) // stride + 1
        output_width = (width + 2 * padding - @kernel_width) // stride + 1
        unless output_height > 0 && output_width > 0
          raise ArgumentError.new("Qwen-Image 2.1 VAE convolution output geometry is empty")
        end
        output = ML::Tensor.new(1, output_height, output_width, @output_channels, device: ML::Tensor::Device::GPU)
        # QwenImage21CausalConv3d is an nn.Conv2d image specialization in the
        # pinned source: it squeezes the one frame, pads only H/W, then calls
        # Conv2d. The checkpoint weight is therefore used as its OIHW slice.
        macs_per_row = output_width.to_i64 * @output_channels * @input_channels * @kernel_height * @kernel_width
        rows_per_command = (MAX_MACS_PER_COMMAND // macs_per_row).clamp(1_i64, output_height.to_i64).to_i32
        ML::NN::GPUOps.conv2d_forward(input, @weight, @bias, output,
          stride: stride, padding: padding, rows_per_command: rows_per_command,
          channel_contiguous: @channel_contiguous, wide_vae_by_default: true)
        output
      end
    end

    class RMSNorm
      getter channels : Int32
      @gamma : ML::Tensor

      def initialize(checkpoint : DecoderCheckpoint, prefix : String,
                     @channels : Int32, spatial_rank : Int32 = 3)
        gamma_name = "#{prefix}.gamma"
        shape = checkpoint.shape(gamma_name)
        expected_shape = [@channels.to_i64] + Array.new(spatial_rank) { 1_i64 }
        unless {2, 3}.includes?(spatial_rank) && shape == expected_shape
          raise ArgumentError.new("invalid Qwen-Image 2.1 VAE RMSNorm scale shape for #{prefix}")
        end
        values = checkpoint.read_f32(gamma_name)
        @gamma = ML::Tensor.from_array(values, ML::Shape.new([@channels])).to_gpu
      end

      def forward(input : ML::Tensor) : ML::Tensor
        Kernels.rms_norm(input, @gamma, @channels)
      end
    end

    class ResidualBlock
      @norm1 : RMSNorm
      @conv1 : ConvLayer
      @norm2 : RMSNorm
      @conv2 : ConvLayer
      @shortcut : ConvLayer?
      getter input_channels : Int32
      getter output_channels : Int32

      def initialize(checkpoint : DecoderCheckpoint, prefix : String,
                     @input_channels : Int32, @output_channels : Int32)
        @norm1 = RMSNorm.new(checkpoint, "#{prefix}.norm1", @input_channels)
        @conv1 = ConvLayer.new(checkpoint, "#{prefix}.conv1")
        @norm2 = RMSNorm.new(checkpoint, "#{prefix}.norm2", @output_channels)
        @conv2 = ConvLayer.new(checkpoint, "#{prefix}.conv2")
        shortcut_name = "#{prefix}.conv_shortcut.weight"
        @shortcut = if checkpoint.has?(shortcut_name)
                      ConvLayer.new(checkpoint, "#{prefix}.conv_shortcut")
                    else
                      nil
                    end
        unless @conv1.input_channels == @input_channels && @conv1.output_channels == @output_channels &&
               @conv2.input_channels == @output_channels && @conv2.output_channels == @output_channels
          raise ArgumentError.new("inconsistent Qwen-Image 2.1 VAE residual convolution shapes for #{prefix}")
        end
        if shortcut = @shortcut
          unless shortcut.input_channels == @input_channels && shortcut.output_channels == @output_channels
            raise ArgumentError.new("inconsistent Qwen-Image 2.1 VAE residual shortcut shape for #{prefix}")
          end
        elsif @input_channels != @output_channels
          raise ArgumentError.new("missing Qwen-Image 2.1 VAE residual shortcut for #{prefix}")
        end
      end

      def forward(input : ML::Tensor) : ML::Tensor
        residual = @shortcut.try(&.forward(input)) || input
        hidden = @norm1.forward(input)
        Kernels.silu(hidden)
        hidden = @conv1.forward(hidden)
        hidden = @norm2.forward(hidden)
        Kernels.silu(hidden)
        hidden = @conv2.forward(hidden)
        output = ML::Tensor.new(residual.shape, device: ML::Tensor::Device::GPU)
        ML::NN::GPUOps.add(residual, hidden, output)
        output
      end
    end

    class AttentionBlock
      @norm : RMSNorm
      @qkv : ConvLayer
      @projection : ConvLayer
      getter channels : Int32

      def initialize(checkpoint : DecoderCheckpoint, prefix : String, @channels : Int32)
        @norm = RMSNorm.new(checkpoint, "#{prefix}.norm", @channels, spatial_rank: 2)
        @qkv = ConvLayer.new(checkpoint, "#{prefix}.to_qkv")
        @projection = ConvLayer.new(checkpoint, "#{prefix}.proj")
        unless @qkv.input_channels == @channels && @qkv.output_channels == 3 * @channels &&
               @projection.input_channels == @channels && @projection.output_channels == @channels
          raise ArgumentError.new("inconsistent Qwen-Image 2.1 VAE attention shapes for #{prefix}")
        end
      end

      def forward(input : ML::Tensor) : ML::Tensor
        height = input.shape[1]
        width = input.shape[2]
        sequence = height * width
        AttentionMemory.ensure_supported!(sequence)
        normalized = @norm.forward(input)
        qkv = @qkv.forward(normalized)
        query, key, value = Kernels.split_qkv(qkv, sequence, @channels)
        attended = ML::Tensor.new(1, sequence, @channels, device: ML::Tensor::Device::GPU)
        scale = (1.0_f32 / Math.sqrt(@channels.to_f32)).to_f32
        ML::NN::GPUOps.fused_attention_tiled(query, key, value, attended, scale)
        projected = @projection.forward(attended.reshape(1, height, width, @channels))
        output = ML::Tensor.new(input.shape, device: ML::Tensor::Device::GPU)
        ML::NN::GPUOps.add(input, projected, output)
        output
      end
    end

    private class MidBlock
      @first : ResidualBlock
      @attention : AttentionBlock
      @second : ResidualBlock

      def initialize(checkpoint : DecoderCheckpoint, channels : Int32)
        @first = ResidualBlock.new(checkpoint, "decoder.mid_block.resnets.0", channels, channels)
        @attention = AttentionBlock.new(checkpoint, "decoder.mid_block.attentions.0", channels)
        @second = ResidualBlock.new(checkpoint, "decoder.mid_block.resnets.1", channels, channels)
      end

      def forward(input : ML::Tensor) : ML::Tensor
        @second.forward(@attention.forward(@first.forward(input)))
      end
    end

    private class UpBlock
      @resnets : Array(ResidualBlock)
      @upsample_conv : ConvLayer?
      @input_channels : Int32
      @output_channels : Int32
      @temporal_factor : Int32

      getter output_channels : Int32

      def initialize(checkpoint : DecoderCheckpoint, index : Int32,
                     @input_channels : Int32, @output_channels : Int32,
                     upsample : Bool, @temporal_factor : Int32)
        @resnets = Array(ResidualBlock).new(3) do |block|
          prefix = "decoder.up_blocks.#{index}.resnets.#{block}"
          incoming = block == 0 ? @input_channels : @output_channels
          ResidualBlock.new(checkpoint, prefix, incoming, @output_channels)
        end
        @upsample_conv = upsample ? ConvLayer.new(checkpoint, "decoder.up_blocks.#{index}.upsampler.resample.1") : nil
        if conv = @upsample_conv
          unless conv.input_channels == @output_channels && conv.output_channels == @output_channels
            raise ArgumentError.new("invalid Qwen-Image 2.1 VAE upsample convolution at block #{index}")
          end
        end
      end

      def forward(input : ML::Tensor) : ML::Tensor
        activation = @resnets.reduce(input) { |current, block| block.forward(current) }
        return activation unless @upsample_conv

        height = activation.shape[1]
        width = activation.shape[2]
        upsampled = ML::Tensor.new(1, height * 2, width * 2, @output_channels, device: ML::Tensor::Device::GPU)
        ML::NN::GPUOps.upsample_nearest_2x(activation, upsampled)
        learned = @upsample_conv.not_nil!.forward(upsampled)
        Kernels.duplicate_upsample_add(input, learned, @input_channels, @output_channels, @temporal_factor)
      end
    end

    class Decoder
      @post_quant : ConvLayer
      @conv_in : ConvLayer
      @mid_block : MidBlock
      @up_blocks : Array(UpBlock)
      @norm_out : RMSNorm
      @conv_out : ConvLayer
      @latent_means : Array(Float32)
      @latent_stds : Array(Float32)

      def self.available? : Bool
        ML::Metal::Device.available?
      end

      def initialize(model_dir : String)
        raise "Qwen-Image 2.1 VAE decoder requires Apple Silicon Metal" unless self.class.available?
        vae_dir = File.join(model_dir, "vae")
        config_path = File.join(vae_dir, "config.json")
        checkpoint_path = File.join(vae_dir, "diffusion_pytorch_model.safetensors")
        raise ArgumentError.new("missing Qwen-Image 2.1 VAE config #{config_path}") unless File.file?(config_path)
        raise ArgumentError.new("missing Qwen-Image 2.1 VAE checkpoint #{checkpoint_path}") unless File.file?(checkpoint_path)
        config = JSON.parse(File.read(config_path))
        validate_config!(config)
        @latent_means = float_array(config, "latents_mean")
        @latent_stds = float_array(config, "latents_std")
        unless @latent_means.size == CHANNELS && @latent_stds.size == CHANNELS &&
               @latent_means.all?(&.finite?) && @latent_stds.all? { |value| value.finite? && value > 0.0_f32 }
          raise ArgumentError.new("Qwen-Image 2.1 VAE config must provide 64 finite means and positive standard deviations")
        end

        checkpoint = DecoderCheckpoint.new(checkpoint_path)
        begin
          @post_quant = ConvLayer.new(checkpoint, "post_quant_conv")
          @conv_in = ConvLayer.new(checkpoint, "decoder.conv_in")
          @mid_block = MidBlock.new(checkpoint, 1152)
          channels = [1152, 1152, 1152, 576, 288, 144]
          @up_blocks = Array(UpBlock).new(5) do |index|
            upsample = index < 4
            temporal_factor = index < 3 ? 2 : 1
            UpBlock.new(checkpoint, index, channels[index], channels[index + 1], upsample, temporal_factor)
          end
          @norm_out = RMSNorm.new(checkpoint, "decoder.norm_out", 144)
          @conv_out = ConvLayer.new(checkpoint, "decoder.conv_out")
        ensure
          checkpoint.close
        end

        unless @post_quant.input_channels == CHANNELS && @post_quant.output_channels == CHANNELS &&
               @conv_in.input_channels == CHANNELS && @conv_in.output_channels == 1152 &&
               @conv_out.input_channels == 144 && @conv_out.output_channels == OUTPUT_CHANNELS
          raise ArgumentError.new("Qwen-Image 2.1 VAE decoder tensors do not match the pinned architecture")
        end
      end

      def decode_rgba_f32(bundle : LatentBundle) : Array(Float32)
        height = bundle.latent_height
        width = bundle.latent_width
        normalized = Latent.prepare(bundle.values, height, width, @latent_means, @latent_stds)
        activation = ML::Tensor.from_array(normalized, ML::Shape.new(1, height, width, CHANNELS)).to_gpu
        decode_activation(activation, height, width)
      end

      # The caller owns the normalized DiT output through this synchronous decode.
      def decode_rgba_f32(latents : ML::MetalBuffer, height : Int32, width : Int32, *, reclaim_scratch : Bool = false) : Array(Float32)
        activation = Kernels.denormalize_latents(latents, height, width, @latent_means, @latent_stds)
        decode_activation(activation, height, width, reclaim_scratch: reclaim_scratch)
      end

      # Normalized pre-SiLU features are reusable only for this decoder and scene.
      def scene_features(values : Array(Float32), grid : Int32) : ML::Tensor
        raise ArgumentError.new("invalid scene grid") unless grid.in?({12, 32})
        normalized = Latent.prepare(values, grid, grid, @latent_means, @latent_stds)
        input = ML::Tensor.from_array(normalized, ML::Shape.new(1, grid, grid, CHANNELS)).to_gpu
        normalized_features(input, grid, grid)
      end

      # Compatibility entry point for callers holding normalized scratch.
      def project_scene!(features : ML::Tensor) : Array(Float32)
        validate_scene_features(features)
        Kernels.silu(features)
        project_scene_activations(features)
      end

      # Activate once in object coordinates. The scene renderer never mutates
      # this cache after publication, including during subpixel resampling.
      def scene_activations(values : Array(Float32), grid : Int32) : ML::Tensor
        features = scene_features(values, grid)
        Kernels.silu(features)
        features
      end

      private def validate_scene_features(features : ML::Tensor) : Nil
        unless features.on_gpu? && features.dtype.f32? && features.shape == ML::Shape.new(1, 512, 512, 144)
          raise ArgumentError.new("invalid scene feature grid")
        end
      end

      def project_scene_activations(features : ML::Tensor) : Array(Float32)
        validate_scene_features(features)
        project_activated(features, 32, 32)
      end

      def preview_anchor(values : Array(Float32)) : {ML::Tensor, Array(Float32)}
        features = scene_features(values, 32)
        # The exact tail applies SiLU in place. Keep the unmodified features
        # on the GPU for later previews and finish the anchor exactly once.
        frozen = ML::Tensor.new(features.shape, device: ML::Tensor::Device::GPU)
        ML::Metal::Dispatch.execute_blit do |blit|
          blit.copy_buffer(features.buffer.not_nil!, 0, frozen.buffer.not_nil!, 0, features.numel * sizeof(Float32))
        end
        {frozen, project!(features, 32, 32)}
      end

      def preview_parameters : {Array(Float32), Array(Float32)}
        @conv_out.preview_parameters
      end

      private def decode_activation(activation : ML::Tensor, height : Int32, width : Int32, *, reclaim_scratch : Bool = false) : Array(Float32)
        features = normalized_features(activation, height, width, reclaim_scratch: reclaim_scratch)
        project!(features, height, width)
      end

      private def normalized_features(activation : ML::Tensor, height : Int32, width : Int32, *, reclaim_scratch : Bool = false) : ML::Tensor
        activation = @post_quant.forward(activation)
        activation = @conv_in.forward(activation)
        assert_shape!(activation, height, width, 1152, "conv_in")
        activation = @mid_block.forward(activation)

        @up_blocks.each_with_index do |block, index|
          activation = block.forward(activation)
          # After the last spatial upsample only its output is needed by the
          # full-resolution residual block. Retire dead Metal temporaries now.
          GC.collect if reclaim_scratch && index == 3
          # The first four blocks double spatial dimensions; the fifth keeps
          # them fixed while reducing the decoder width to 144 channels.
          scale_shift = index < 4 ? index + 1 : 4
          expected_height = height << scale_shift
          assert_shape!(activation, expected_height, expected_height_for(width, index), block.output_channels, "up block #{index}")
        end

        @norm_out.forward(activation)
      end

      private def project!(activation : ML::Tensor, height : Int32, width : Int32) : Array(Float32)
        Kernels.silu(activation)
        project_activated(activation, height, width)
      end

      private def project_activated(activation : ML::Tensor, height : Int32, width : Int32) : Array(Float32)
        activation = @conv_out.forward(activation)
        output_height = height * SPATIAL_SCALE
        output_width = width * SPATIAL_SCALE
        assert_shape!(activation, output_height, output_width, OUTPUT_CHANNELS, "output")
        activation.to_cpu!
        output = activation.cpu_data.not_nil!.dup
        output.each_with_index do |value, index|
          raise "Qwen-Image 2.1 VAE returned NaN or infinity at #{index}" unless value.finite?
          # Diffusers AutoencoderKLQwenImage21._decode clamps the decoder
          # output to the model range before returning it to decode().
          output[index] = value.clamp(-1.0_f32, 1.0_f32)
        end
        output
      end

      private def validate_config!(config : JSON::Any) : Nil
        unless config["_class_name"]?.try(&.as_s?) == "AutoencoderKLQwenImage21" &&
               config["z_dim"]?.try(&.as_i?) == CHANNELS &&
               config["out_channels"]?.try(&.as_i?) == OUTPUT_CHANNELS &&
               config["scale_factor_spatial"]?.try(&.as_i?) == SPATIAL_SCALE &&
               config["decoder_base_dim"]?.try(&.as_i?) == 144 &&
               config["is_residual"]?.try(&.as_bool?) == true &&
               config["num_res_blocks"]?.try(&.as_i?) == 2
          raise ArgumentError.new("Qwen-Image 2.1 VAE config does not match the pinned decoder architecture")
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

      private def expected_height_for(width : Int32, up_index : Int32) : Int32
        width << (up_index < 4 ? up_index + 1 : 4)
      end

      private def assert_shape!(tensor : ML::Tensor, height : Int32, width : Int32,
                                channels : Int32, stage : String) : Nil
        unless tensor.shape[0] == 1 && tensor.shape[1] == height && tensor.shape[2] == width && tensor.shape[3] == channels
          raise "Qwen-Image 2.1 VAE #{stage} produced unexpected geometry #{tensor.shape}; expected [1,#{height},#{width},#{channels}]"
        end
      end
    end
  {% end %}
end
