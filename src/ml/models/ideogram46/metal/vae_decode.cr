require "json"
require "../../../core/png"
require "../../../core/tensor"
require "../../../metal/dispatch"
require "../../../nn/gpu_ops"

module ML::Ideogram46::Metal::VaeDecode
  TOKEN_GRID      = 32
  TOKEN_COUNT     = TOKEN_GRID * TOKEN_GRID
  PATCH_SIZE      =  2
  LATENT_CHANNELS = 32
  LATENT_FEATURES = PATCH_SIZE * PATCH_SIZE * LATENT_CHANNELS
  LATENT_SIZE     = TOKEN_COUNT * LATENT_FEATURES
  OUTPUT_HEIGHT   = TOKEN_GRID * PATCH_SIZE * 8
  OUTPUT_WIDTH    = OUTPUT_HEIGHT
  OUTPUT_CHANNELS = 3
  REF_PATCH_SIZE  = 4
  REF_GRID        = OUTPUT_WIDTH // (8 * REF_PATCH_SIZE)
  REF_FEATURES    = REF_PATCH_SIZE * REF_PATCH_SIZE * LATENT_CHANNELS

  def self.reclaim_scratch?(masked : Bool, device : String, height : Int32, width : Int32,
                            setting : String? = ENV["COGNI_IMAGE_VAE_RECLAIM"]?) : Bool
    !masked && (setting.nil? || setting == "1") && device == "Apple M2 Max" && height == 1024 && width == 1024
  end

  # Pinned from ideogram4.latent_norm.get_latent_norm() at upstream 8d4685de.
  private LATENT_SHIFT = [
    0.01984364_f32, 0.10149707_f32, 0.29689495_f32, 0.27188619_f32,
    -0.21445648_f32, -0.15979549_f32, 0.05021099_f32, -0.15083604_f32,
    -0.15360136_f32, -0.20131799_f32, 0.01922352_f32, 0.0622626_f32,
    0.10140969_f32, -0.06739428_f32, 0.3758261_f32, -0.233712_f32,
    0.35164491_f32, -0.02590912_f32, -0.0271935_f32, -0.10833897_f32,
    -0.1476848_f32, -0.01130957_f32, -0.2298372_f32, 0.23526423_f32,
    -0.10893522_f32, 0.11957631_f32, 0.04047799_f32, 0.3134589_f32,
    -0.17225064_f32, -0.18646109_f32, -0.34691978_f32, -0.03571246_f32,
    0.02583857_f32, 0.10190072_f32, 0.28402294_f32, 0.26952152_f32,
    -0.21634675_f32, -0.17938656_f32, 0.04358909_f32, -0.15007621_f32,
    -0.1548502_f32, -0.18971131_f32, 0.02710861_f32, 0.05609494_f32,
    0.10697846_f32, -0.06854968_f32, 0.38167698_f32, -0.24269937_f32,
    0.35705471_f32, -0.03063305_f32, -0.02946109_f32, -0.11244286_f32,
    -0.14336038_f32, -0.01362137_f32, -0.21863696_f32, 0.23228983_f32,
    -0.11739769_f32, 0.11693044_f32, 0.02563311_f32, 0.31356594_f32,
    -0.17420591_f32, -0.19006285_f32, -0.34905377_f32, -0.04025005_f32,
    0.01924137_f32, 0.07652984_f32, 0.2995608_f32, 0.2628057_f32,
    -0.22011674_f32, -0.12715361_f32, 0.04879879_f32, -0.14075719_f32,
    -0.15935895_f32, -0.2123584_f32, 0.01974813_f32, 0.05523547_f32,
    0.10011992_f32, -0.06428964_f32, 0.37781868_f32, -0.21491644_f32,
    0.34254215_f32, -0.03153528_f32, -0.0310082_f32, -0.10761415_f32,
    -0.14730405_f32, -0.02475182_f32, -0.2285588_f32, 0.2515081_f32,
    -0.10445128_f32, 0.12446_f32, 0.07062869_f32, 0.30880162_f32,
    -0.18016875_f32, -0.18869164_f32, -0.34533499_f32, -0.0129177_f32,
    0.02578168_f32, 0.07993659_f32, 0.28642181_f32, 0.26038408_f32,
    -0.22459419_f32, -0.14820155_f32, 0.04059549_f32, -0.14043529_f32,
    -0.16111187_f32, -0.2020305_f32, 0.02602069_f32, 0.04852717_f32,
    0.10432153_f32, -0.06309942_f32, 0.38402443_f32, -0.22397003_f32,
    0.34814481_f32, -0.03774432_f32, -0.03381438_f32, -0.11245691_f32,
    -0.14128767_f32, -0.02853208_f32, -0.21752016_f32, 0.24872463_f32,
    -0.11399775_f32, 0.1222687_f32, 0.05620835_f32, 0.309178_f32,
    -0.18065738_f32, -0.19401479_f32, -0.34495114_f32, -0.01760592_f32,
  ] of Float32

  private LATENT_SCALE = [
    1.63933691_f32, 1.70204478_f32, 1.73642566_f32, 1.90004803_f32,
    1.6675316_f32, 1.69059584_f32, 1.56853198_f32, 1.62314944_f32,
    1.89106626_f32, 1.58086668_f32, 1.60822129_f32, 1.60962993_f32,
    1.63322129_f32, 1.56074359_f32, 1.73419528_f32, 1.7919265_f32,
    1.64040632_f32, 1.66802808_f32, 1.60390303_f32, 1.75480492_f32,
    1.63187587_f32, 1.64334594_f32, 1.61722884_f32, 1.60146046_f32,
    1.63459219_f32, 1.55291476_f32, 1.68771497_f32, 1.68415657_f32,
    1.78966054_f32, 1.66631641_f32, 1.65626686_f32, 1.65976433_f32,
    1.63487607_f32, 1.69513249_f32, 1.72933756_f32, 1.91310663_f32,
    1.67035057_f32, 1.72286863_f32, 1.56719251_f32, 1.61934825_f32,
    1.88628859_f32, 1.56911539_f32, 1.59455129_f32, 1.60829869_f32,
    1.62470611_f32, 1.56052853_f32, 1.73677003_f32, 1.77563606_f32,
    1.63732541_f32, 1.66370527_f32, 1.59508952_f32, 1.75153949_f32,
    1.63029275_f32, 1.64517667_f32, 1.61659342_f32, 1.59722044_f32,
    1.64103121_f32, 1.5408531_f32, 1.68610394_f32, 1.67772755_f32,
    1.78998563_f32, 1.66621713_f32, 1.65458955_f32, 1.66041308_f32,
    1.64710857_f32, 1.68163503_f32, 1.74000294_f32, 1.92784786_f32,
    1.67411194_f32, 1.67395548_f32, 1.57406532_f32, 1.62199356_f32,
    1.87618195_f32, 1.5584375_f32, 1.57438785_f32, 1.61711053_f32,
    1.63094305_f32, 1.55644029_f32, 1.73124302_f32, 1.80666627_f32,
    1.6463621_f32, 1.65932006_f32, 1.60816188_f32, 1.75682671_f32,
    1.64695873_f32, 1.63121722_f32, 1.61380832_f32, 1.60478651_f32,
    1.63396035_f32, 1.53505068_f32, 1.65534289_f32, 1.67132281_f32,
    1.80317197_f32, 1.6767314_f32, 1.65700938_f32, 1.68426259_f32,
    1.65339716_f32, 1.67540638_f32, 1.73298504_f32, 1.94067348_f32,
    1.67893609_f32, 1.70635117_f32, 1.5730906_f32, 1.61928553_f32,
    1.87148809_f32, 1.56244866_f32, 1.56697152_f32, 1.61584394_f32,
    1.62759496_f32, 1.55480378_f32, 1.73484107_f32, 1.79055143_f32,
    1.64688773_f32, 1.66121492_f32, 1.60135887_f32, 1.75254572_f32,
    1.64798332_f32, 1.62989921_f32, 1.61381592_f32, 1.60792883_f32,
    1.63939668_f32, 1.53075757_f32, 1.65371318_f32, 1.66801185_f32,
    1.80029087_f32, 1.67591476_f32, 1.65655173_f32, 1.68533454_f32,
  ] of Float32

  module WeightLayout
    extend self

    # PyTorch attention projections can be stored as [out, in] linear weights;
    # the Metal convolution path consumes the equivalent [out, in, 1, 1] OIHW view.
    # This exception is opt-in so ordinary convolution tensors remain rank-checked.
    def convolution_shape(shape : Array(Int64), linear_1x1 : Bool = false) : Array(Int32)
      dimensions = if shape.size == 2 && linear_1x1
                     [shape[0], shape[1], 1_i64, 1_i64]
                   else
                     shape
                   end
      unless dimensions.size == 4 && dimensions.all? { |dimension| dimension > 0 && dimension <= Int32::MAX }
        raise ArgumentError.new("Ideogram VAE convolution weight must be OIHW; rank-two weights require the attention 1x1 path")
      end
      dimensions.map(&.to_i32)
    end
  end

  module Geometry
    extend self

    # Bound decoder allocations and attention scratch to the supported 1024² workload.
    MAX_TOKENS       = 4096
    PIXELS_PER_TOKEN = PATCH_SIZE * 8

    def validate_grid!(height : Int32, width : Int32) : Nil
      unless height > 0 && width > 0 && height.to_i64 * width <= MAX_TOKENS
        raise ArgumentError.new("Ideogram VAE token grid must be positive and contain at most #{MAX_TOKENS} tokens")
      end
    end

    def grid_for_size(width : Int32, height : Int32) : {Int32, Int32}
      unless width > 0 && height > 0 && width % PIXELS_PER_TOKEN == 0 && height % PIXELS_PER_TOKEN == 0
        raise ArgumentError.new("Ideogram VAE image dimensions must be positive multiples of #{PIXELS_PER_TOKEN}")
      end
      grid_height = height // PIXELS_PER_TOKEN
      grid_width = width // PIXELS_PER_TOKEN
      validate_grid!(grid_height, grid_width)
      {grid_height, grid_width}
    end
  end

  module Latent
    extend self

    # Round to BF16 with round-to-nearest, ties-to-even. The tensor decoder
    # consumes BF16 activations even though its buffers use Float32 storage.
    def bf16(value : Float32) : Float32
      bits = value.unsafe_as(UInt32)
      return value if bits & 0x7f80_0000_u32 == 0x7f80_0000_u32
      rounded = (bits &+ 0x7fff_u32 &+ ((bits >> 16) & 1_u32)) & 0xffff_0000_u32
      rounded.unsafe_as(Float32)
    end

    # Read the posterior mean from [64,64,64] NHWC moments and apply the
    # 2x2 normalization lattice before packing the 4x4 reference tokens.
    def pack_reference(moments : Array(Float32)) : Array(Float32)
      side = REF_GRID * REF_PATCH_SIZE
      unless moments.size == side * side * LATENT_CHANNELS * 2
        raise ArgumentError.new("Ideogram encoder returned unexpected reference moments")
      end
      Array(Float32).new(REF_GRID * REF_GRID * REF_FEATURES) do |index|
        token, feature = index.divmod(REF_FEATURES)
        patch, channel = feature.divmod(LATENT_CHANNELS)
        token_y, token_x = token.divmod(REF_GRID)
        patch_y, patch_x = patch.divmod(REF_PATCH_SIZE)
        y = token_y * REF_PATCH_SIZE + patch_y
        x = token_x * REF_PATCH_SIZE + patch_x
        slot = ((y % PATCH_SIZE) * PATCH_SIZE + x % PATCH_SIZE) * LATENT_CHANNELS + channel
        mean = moments[(y * side + x) * LATENT_CHANNELS * 2 + channel]
        (mean - LATENT_SHIFT[slot]) / LATENT_SCALE[slot]
      end
    end

    # Produce the 2x2 decoder lattice directly from an NHWC encoder posterior.
    def pack_decoder(moments : Array(Float32), grid_height : Int32, grid_width : Int32) : Array(Float32)
      Geometry.validate_grid!(grid_height, grid_width)
      size = grid_height * grid_width * LATENT_FEATURES
      raise ArgumentError.new("Unexpected encoder moments") unless moments.size == size * 2
      Array(Float32).new(size) do |index|
        token, slot = index.divmod(LATENT_FEATURES)
        patch, channel = slot.divmod(LATENT_CHANNELS)
        y = (token // grid_width) * PATCH_SIZE + patch // PATCH_SIZE
        x = (token % grid_width) * PATCH_SIZE + patch % PATCH_SIZE
        mean = moments[(y * grid_width * PATCH_SIZE + x) * LATENT_CHANNELS * 2 + channel]
        (mean - LATENT_SHIFT[slot]) / LATENT_SCALE[slot]
      end
    end

    # Undo the official patch-major token packing and per-feature latent norm.
    # Output is NHWC to match the repository's Metal convolution kernels.
    def unpack(values : Array(Float32), grid_height : Int32 = TOKEN_GRID, grid_width : Int32 = TOKEN_GRID) : Array(Float32)
      Geometry.validate_grid!(grid_height, grid_width)
      tokens = grid_height * grid_width
      unless values.size == tokens * LATENT_FEATURES
        raise ArgumentError.new("Ideogram 4.6 VAE expects token-major [#{tokens},#{LATENT_FEATURES}] latents")
      end

      height = grid_height * PATCH_SIZE
      width = grid_width * PATCH_SIZE
      Array(Float32).new(height * width * LATENT_CHANNELS) do |index|
        channel = index % LATENT_CHANNELS
        pixel = index // LATENT_CHANNELS
        x = pixel % width
        y = pixel // width
        token = (y // PATCH_SIZE) * grid_width + (x // PATCH_SIZE)
        patch_offset = ((y % PATCH_SIZE) * PATCH_SIZE + x % PATCH_SIZE) * LATENT_CHANNELS
        feature = patch_offset + channel
        bf16(values[token * LATENT_FEATURES + feature] * LATENT_SCALE[feature] + LATENT_SHIFT[feature])
      end
    end

    {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
      # GPU-resident equivalent of `unpack`. The input is the denoiser's final
      # shared Metal buffer; only a four-byte finite-status value crosses back
      # to the host. The returned activation is ready for the VAE's first conv.
      def unpack_gpu(token_major_latents : ML::MetalBuffer) : ML::Tensor
        expected_bytes = LATENT_SIZE.to_i64 * sizeof(Float32)
        unless token_major_latents.valid? && token_major_latents.size == expected_bytes
          raise ArgumentError.new("Ideogram 4.6 VAE expects a 524288-byte resident [1024,128] FP32 latent")
        end
        activation = ML::Tensor.new(1, TOKEN_GRID * PATCH_SIZE, TOKEN_GRID * PATCH_SIZE,
          LATENT_CHANNELS, device: ML::Tensor::Device::GPU)
        Kernels.unpack_latent(token_major_latents, activation)
        activation
      end
    {% end %}
  end

  module Pixels
    extend self

    # Matches torch.round after clamping the decoder output to [-1, 1].
    def rgb8(values : Array(Float32), height : Int32 = OUTPUT_HEIGHT, width : Int32 = OUTPUT_WIDTH) : Array(UInt8)
      expected = height.to_i64 * width * OUTPUT_CHANNELS
      raise ArgumentError.new("Ideogram VAE image has #{values.size} values; expected #{expected}") unless values.size.to_i64 == expected

      Array(UInt8).new(values.size) do |index|
        value = values[index].clamp(-1.0_f32, 1.0_f32)
        scaled = ((value + 1.0_f32) * 127.5_f32).to_f64
        floor_value = scaled.floor
        fraction = scaled - floor_value
        rounded = if fraction > 0.5
                    floor_value + 1.0
                  elsif fraction < 0.5 || floor_value.to_i.even?
                    floor_value
                  else
                    floor_value + 1.0
                  end
        rounded.to_u8
      end
    end

    def write_ppm(path : String, pixels : Array(UInt8), height : Int32 = OUTPUT_HEIGHT, width : Int32 = OUTPUT_WIDTH) : Nil
      expected = height.to_i64 * width * OUTPUT_CHANNELS
      raise ArgumentError.new("Ideogram VAE RGB payload has #{pixels.size} bytes; expected #{expected}") unless pixels.size.to_i64 == expected
      File.open(path, "wb") do |file|
        file << "P6\n#{width} #{height}\n255\n"
        file.write(Bytes.new(pixels.to_unsafe, pixels.size))
      end
    end

    def write_png(path : String, pixels : Array(UInt8), height : Int32 = OUTPUT_HEIGHT, width : Int32 = OUTPUT_WIDTH) : Nil
      ML::PNG.write(path, pixels, width, height)
    end

    def write_rgb_f32(path : String, values : Array(Float32), height : Int32 = OUTPUT_HEIGHT, width : Int32 = OUTPUT_WIDTH) : Nil
      expected = height.to_i64 * width * OUTPUT_CHANNELS
      raise ArgumentError.new("Ideogram VAE RGB tensor has #{values.size} values; expected #{expected}") unless values.size.to_i64 == expected
      bytes = Bytes.new(values.size * sizeof(Float32))
      values.each_with_index do |value, index|
        bits = value.unsafe_as(UInt32)
        offset = index * 4
        bytes[offset] = (bits & 0xff_u32).to_u8
        bytes[offset + 1] = ((bits >> 8) & 0xff_u32).to_u8
        bytes[offset + 2] = ((bits >> 16) & 0xff_u32).to_u8
        bytes[offset + 3] = ((bits >> 24) & 0xff_u32).to_u8
      end
      File.open(path, "wb") { |file| file.write(bytes) }
    end
  end

  {% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
    private record CheckpointTensor, dtype : String, shape : Array(Int64), start : Int64, finish : Int64 do
      def elements : Int64
        shape.reduce(1_i64) { |product, dim| product * dim }
      end

      def byte_size : Int64
        finish - start
      end
    end

    # The shared Safetensors reader currently rejects the VAE file's unrelated
    # I64 batch counter. This narrow reader skips that tensor and decodes only
    # the BF16/F32 decoder parameters selected below.
    private class DecoderCheckpoint
      @file : File
      @file_size : Int64
      @data_offset : Int64
      @tensors : Hash(String, CheckpointTensor)

      def initialize(path : String)
        file = File.new(path, "rb")
        file_size = File.size(path)
        data_offset = 0_i64
        tensors = {} of String => CheckpointTensor
        begin
          header_size_bytes = Bytes.new(8)
          file.read_fully(header_size_bytes)
          header_size = IO::ByteFormat::LittleEndian.decode(UInt64, header_size_bytes).to_i64
          unless header_size > 0 && header_size <= 64_i64 * 1024 * 1024 && header_size <= file_size - 8
            raise ArgumentError.new("Invalid Ideogram VAE Safetensors header size")
          end

          header = Bytes.new(header_size.to_i32)
          file.read_fully(header)
          data_offset = 8_i64 + header_size
          JSON.parse(String.new(header)).as_h.each do |name, value|
            next if name == "__metadata__"
            item = value.as_h
            shape = item["shape"].as_a.map(&.as_i64)
            offsets = item["data_offsets"].as_a.map(&.as_i64)
            unless offsets.size == 2 && offsets[0] >= 0 && offsets[1] >= offsets[0] && data_offset + offsets[1] <= file_size
              raise ArgumentError.new("Invalid Ideogram VAE Safetensors extent for #{name}")
            end
            tensors[name] = CheckpointTensor.new(item["dtype"].as_s, shape, offsets[0], offsets[1])
          end
        rescue ex
          file.close unless file.closed?
          raise ex
        end
        @file = file
        @file_size = file_size
        @data_offset = data_offset
        @tensors = tensors
      end

      def close : Nil
        @file.close unless @file.closed?
      end

      def has?(name : String) : Bool
        @tensors.has_key?(name)
      end

      def shape(name : String) : Array(Int64)
        tensor = @tensors[name]? || raise ArgumentError.new("Missing Ideogram VAE tensor #{name}")
        tensor.shape
      end

      def read_f32(name : String) : Array(Float32)
        tensor = @tensors[name]? || raise ArgumentError.new("Missing Ideogram VAE tensor #{name}")
        element_bytes = case tensor.dtype
                        when "BF16" then 2_i64
                        when "F32"  then 4_i64
                        else
                          raise ArgumentError.new("Unsupported Ideogram VAE tensor dtype #{tensor.dtype} for #{name}")
                        end
        expected_bytes = tensor.elements * element_bytes
        unless tensor.elements > 0 && expected_bytes == tensor.byte_size && expected_bytes <= Int32::MAX
          raise ArgumentError.new("Invalid Ideogram VAE tensor extent for #{name}")
        end

        raw = Bytes.new(expected_bytes.to_i32)
        @file.seek(@data_offset + tensor.start)
        @file.read_fully(raw)
        if tensor.dtype == "BF16"
          Array(Float32).new(tensor.elements.to_i32) do |index|
            offset = index * 2
            bits = (raw[offset + 1].to_u32 << 24) | (raw[offset].to_u32 << 16)
            bits.unsafe_as(Float32)
          end
        else
          Array(Float32).new(tensor.elements.to_i32) do |index|
            IO::ByteFormat::LittleEndian.decode(Float32, raw[index * 4, 4])
          end
        end
      end
    end

    private module Kernels
      extend self

      SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/vae_decode.metal") }}
      THREADS = 256

      def round_bf16(tensor : ML::Tensor) : Nil
        count = tensor.numel
        pipeline = get_pipeline("ideogram46_vae_round_bf16")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(tensor.buffer.not_nil!, 0, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(count.to_u32, 1)
          encoder.dispatch_1d(count, THREADS)
        end
      end

      def silu(tensor : ML::Tensor) : Nil
        count = tensor.numel
        pipeline = get_pipeline("ideogram46_vae_silu")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(tensor.buffer.not_nil!, 0, ML::Metal::BufferAccess::ReadWrite)
          encoder.set_value(count.to_u32, 1)
          encoder.dispatch_1d(count, THREADS)
        end
      end

      def add_residual(left : ML::Tensor, right : ML::Tensor) : ML::Tensor
        raise ArgumentError.new("Ideogram VAE residual shape mismatch") unless left.numel == right.numel && left.shape == right.shape
        output = ML::Tensor.new(left.shape, device: ML::Tensor::Device::GPU)
        count = left.numel
        pipeline = get_pipeline("ideogram46_vae_residual_add")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(left.buffer.not_nil!, 0)
          encoder.set_buffer(right.buffer.not_nil!, 1)
          encoder.set_buffer(output.buffer.not_nil!, 2)
          encoder.set_value(count.to_u32, 3)
          encoder.dispatch_1d(count, THREADS)
        end
        output
      end

      def group_norm(input : ML::Tensor, gamma : ML::Tensor, beta : ML::Tensor, channels : Int32) : ML::Tensor
        height = input.shape[1]
        width = input.shape[2]
        unless input.shape[0] == 1 && input.shape[3] == channels && channels % 32 == 0
          raise ArgumentError.new("Invalid Ideogram VAE GroupNorm input geometry")
        end
        output = ML::Tensor.new(1, height, width, channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("ideogram46_vae_group_norm")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(gamma.buffer.not_nil!, 1)
          encoder.set_buffer(beta.buffer.not_nil!, 2)
          encoder.set_buffer(output.buffer.not_nil!, 3)
          encoder.set_value(height.to_u32, 4)
          encoder.set_value(width.to_u32, 5)
          encoder.set_value(channels.to_u32, 6)
          encoder.set_value(32_u32, 7)
          encoder.set_value(1.0e-6_f32, 8)
          encoder.dispatch_threadgroups({32, 1, 1}, {THREADS, 1, 1})
        end
        output
      end

      def pad_bottom_right(input : ML::Tensor) : ML::Tensor
        height, width, channels = input.shape[1], input.shape[2], input.shape[3]
        output = ML::Tensor.new(1, height + 1, width + 1, channels, device: ML::Tensor::Device::GPU)
        pipeline = get_pipeline("ideogram46_vae_pad_bottom_right")
        ML::Metal::Dispatch.execute(pipeline) do |encoder|
          encoder.set_buffer(input.buffer.not_nil!, 0)
          encoder.set_buffer(output.buffer.not_nil!, 1)
          encoder.set_value(height.to_u32, 2)
          encoder.set_value(width.to_u32, 3)
          encoder.set_value(channels.to_u32, 4)
          encoder.dispatch_1d(output.numel, THREADS)
        end
        output
      end

      # The existing tiled attention uses one threadgroup score per key. Larger
      # grids exceed Metal's threadgroup memory limit, so bound global scratch
      # by processing a fixed number of queries per command.
      def attention(query : ML::Tensor, key : ML::Tensor, value : ML::Tensor, output : ML::Tensor, scale : Float32) : Nil
        sequence, channels = query.shape[1], query.shape[2]
        if sequence <= 4096
          ML::NN::GPUOps.fused_attention_tiled(query, key, value, output, scale)
          return
        end

        queries_per_command = 64
        scratch = ML::MetalBuffer.new(queries_per_command * sequence * sizeof(Float32))
        begin
          pipeline = get_pipeline("ideogram46_vae_attention_global_scores")
          (0...sequence).step(queries_per_command) do |first|
            count = Math.min(queries_per_command, sequence - first)
            ML::Metal::Dispatch.execute(pipeline) do |encoder|
              encoder.set_buffer(query.buffer.not_nil!, 0)
              encoder.set_buffer(key.buffer.not_nil!, 1)
              encoder.set_buffer(value.buffer.not_nil!, 2)
              encoder.set_buffer(output.buffer.not_nil!, 3, ML::Metal::BufferAccess::Write)
              encoder.set_buffer(scratch, 4, ML::Metal::BufferAccess::ReadWrite)
              encoder.set_value(sequence.to_u32, 5)
              encoder.set_value(channels.to_u32, 6)
              encoder.set_value(scale, 7)
              encoder.set_value(first.to_u32, 8)
              encoder.set_threadgroup_memory(THREADS * sizeof(Float32), 0)
              encoder.dispatch_threadgroups({count, 1, 1}, {THREADS, 1, 1})
            end
          end
        ensure
          scratch.release
        end
      end

      def unpack_latent(input : ML::MetalBuffer, output : ML::Tensor) : Nil
        expected_bytes = LATENT_SIZE.to_i64 * sizeof(Float32)
        unless input.valid? && input.size == expected_bytes
          raise ArgumentError.new("Invalid resident Ideogram denoiser latent extent")
        end
        unless output.shape == ML::Shape.new(1, TOKEN_GRID * PATCH_SIZE, TOKEN_GRID * PATCH_SIZE, LATENT_CHANNELS) &&
               output.device.gpu?
          raise ArgumentError.new("Invalid GPU Ideogram VAE latent output geometry")
        end

        status = ML::MetalBuffer.new(sizeof(UInt32))
        status_value = 0_u32
        status.write_bytes(pointerof(status_value).as(Pointer(UInt8)), sizeof(UInt32))
        begin
          pipeline = get_pipeline("ideogram46_vae_unpack_latent")
          ML::Metal::Dispatch.execute(pipeline) do |encoder|
            encoder.set_buffer(input, 0)
            encoder.set_buffer(output.buffer.not_nil!, 1, ML::Metal::BufferAccess::Write)
            encoder.set_bytes(LATENT_SHIFT.to_unsafe.as(Pointer(Void)), LATENT_SHIFT.size * sizeof(Float32), 2)
            encoder.set_bytes(LATENT_SCALE.to_unsafe.as(Pointer(Void)), LATENT_SCALE.size * sizeof(Float32), 3)
            encoder.set_buffer(status, 4, ML::Metal::BufferAccess::ReadWrite)
            encoder.dispatch_1d(output.numel, THREADS)
          end
          status.read_bytes(pointerof(status_value).as(Pointer(UInt8)), sizeof(UInt32))
          raise "Ideogram denoiser produced non-finite latents" unless status_value == 0
        ensure
          status.release
        end
      end

      private def get_pipeline(name : String) : ML::Metal::ComputePipeline
        pipeline = ML::Metal::PipelineCache.get_or_compile(name, SOURCE)
        unless pipeline.thread_execution_width == 32 && pipeline.max_total_threads_per_threadgroup >= THREADS
          raise "Unsupported Metal SIMD layout for Ideogram VAE decoder"
        end
        pipeline
      end
    end

    private class ConvLayer
      getter input_channels : Int32
      getter output_channels : Int32
      getter kernel_height : Int32
      getter kernel_width : Int32

      @weight : ML::Tensor
      @bias : ML::Tensor
      @channel_contiguous : Bool

      def initialize(checkpoint : DecoderCheckpoint, prefix : String, linear_1x1 : Bool = false)
        weight_name = "#{prefix}.weight"
        begin
          shape = WeightLayout.convolution_shape(checkpoint.shape(weight_name), linear_1x1)
        rescue ex : ArgumentError
          raise ArgumentError.new("Invalid Ideogram VAE convolution shape for #{weight_name}: #{ex.message}")
        end
        @output_channels = shape[0]
        @input_channels = shape[1]
        @kernel_height = shape[2]
        @kernel_width = shape[3]
        weight_values = checkpoint.read_f32(weight_name)
        bias_values = checkpoint.read_f32("#{prefix}.bias")
        raise ArgumentError.new("Invalid Ideogram VAE bias shape for #{prefix}") unless bias_values.size == @output_channels
        @weight, @channel_contiguous = ML::NN::GPUOps.image_vae_conv2d_weights(weight_values, ML::Shape.new(shape))
        @bias = ML::Tensor.from_array(bias_values, ML::Shape.new([@output_channels])).to_gpu
      end

      def preview_parameters : {Array(Float32), Array(Float32)}
        unless !@channel_contiguous && @kernel_height == 3 && @kernel_width == 3
          raise ArgumentError.new("expected OIHW preview projection")
        end
        {@weight.buffer.not_nil!.read(@weight.numel), @bias.buffer.not_nil!.read(@bias.numel)}
      end

      def forward(input : ML::Tensor, *, stride : Int32 = 1, padding : Int32 = @kernel_height // 2,
                  rows_per_command : Int32? = nil) : ML::Tensor
        unless input.shape[0] == 1 && input.shape[3] == @input_channels
          raise ArgumentError.new("Ideogram VAE convolution expected #{@input_channels} input channels")
        end
        height = input.shape[1]
        width = input.shape[2]
        output_height = (height + 2 * padding - @kernel_height) // stride + 1
        output_width = (width + 2 * padding - @kernel_width) // stride + 1
        output = ML::Tensor.new(1, output_height, output_width, @output_channels, device: ML::Tensor::Device::GPU)
        if rows_per_command
          macs_per_row = output_width.to_i64 * @input_channels * @output_channels * @kernel_height * @kernel_width
          rows_per_command = Math.min(rows_per_command.to_i64, Math.max(1_i64, 4_000_000_000_i64 // macs_per_row)).to_i32
        end
        ML::NN::GPUOps.conv2d_forward(input, @weight, @bias, output,
          stride: stride, padding: padding, rows_per_command: rows_per_command,
          channel_contiguous: @channel_contiguous)
        Kernels.round_bf16(output)
        output
      end
    end

    private class GroupNorm
      @gamma : ML::Tensor
      @beta : ML::Tensor
      getter channels : Int32

      def initialize(checkpoint : DecoderCheckpoint, prefix : String)
        gamma_name = "#{prefix}.weight"
        shape = checkpoint.shape(gamma_name)
        raise ArgumentError.new("Invalid Ideogram VAE GroupNorm shape for #{gamma_name}") unless shape.size == 1
        @channels = shape[0].to_i32
        @gamma = ML::Tensor.from_array(checkpoint.read_f32(gamma_name), ML::Shape.new([@channels])).to_gpu
        @beta = ML::Tensor.from_array(checkpoint.read_f32("#{prefix}.bias"), ML::Shape.new([@channels])).to_gpu
      end

      def forward(input : ML::Tensor) : ML::Tensor
        Kernels.group_norm(input, @gamma, @beta, @channels)
      end
    end

    private class ResidualBlock
      @norm1 : GroupNorm
      @conv1 : ConvLayer
      @norm2 : GroupNorm
      @conv2 : ConvLayer
      @shortcut : ConvLayer?

      def initialize(checkpoint : DecoderCheckpoint, prefix : String)
        @norm1 = GroupNorm.new(checkpoint, "#{prefix}.norm1")
        @conv1 = ConvLayer.new(checkpoint, "#{prefix}.conv1")
        @norm2 = GroupNorm.new(checkpoint, "#{prefix}.norm2")
        @conv2 = ConvLayer.new(checkpoint, "#{prefix}.conv2")
        shortcut_prefix = "#{prefix}.conv_shortcut"
        @shortcut = checkpoint.has?("#{shortcut_prefix}.weight") ? ConvLayer.new(checkpoint, shortcut_prefix) : nil
        unless @norm1.channels == @conv1.input_channels && @norm2.channels == @conv1.output_channels &&
               @conv2.input_channels == @conv1.output_channels && @conv2.output_channels == @conv1.output_channels
          raise ArgumentError.new("Inconsistent Ideogram VAE residual block shapes for #{prefix}")
        end
        if shortcut = @shortcut
          raise ArgumentError.new("Inconsistent Ideogram VAE shortcut shape for #{prefix}") unless shortcut.input_channels == @conv1.input_channels && shortcut.output_channels == @conv2.output_channels
        elsif @conv1.input_channels != @conv2.output_channels
          raise ArgumentError.new("Missing Ideogram VAE shortcut for #{prefix}")
        end
      end

      def forward(input : ML::Tensor, *, rows_per_command : Int32? = nil) : ML::Tensor
        residual = @shortcut.try(&.forward(input, rows_per_command: rows_per_command)) || input
        hidden = @norm1.forward(input)
        Kernels.silu(hidden)
        hidden = @conv1.forward(hidden, rows_per_command: rows_per_command)
        hidden = @norm2.forward(hidden)
        Kernels.silu(hidden)
        hidden = @conv2.forward(hidden, rows_per_command: rows_per_command)
        Kernels.add_residual(residual, hidden)
      end
    end

    private class AttentionBlock
      @norm : GroupNorm
      @query : ConvLayer
      @key : ConvLayer
      @value : ConvLayer
      @projection : ConvLayer
      getter channels : Int32

      def initialize(checkpoint : DecoderCheckpoint, prefix : String)
        @norm = GroupNorm.new(checkpoint, "#{prefix}.group_norm")
        @channels = @norm.channels
        @query = ConvLayer.new(checkpoint, "#{prefix}.to_q", linear_1x1: true)
        @key = ConvLayer.new(checkpoint, "#{prefix}.to_k", linear_1x1: true)
        @value = ConvLayer.new(checkpoint, "#{prefix}.to_v", linear_1x1: true)
        @projection = ConvLayer.new(checkpoint, "#{prefix}.to_out.0", linear_1x1: true)
        unless {@query, @key, @value, @projection}.all? { |layer| layer.input_channels == @channels && layer.output_channels == @channels }
          raise ArgumentError.new("Inconsistent Ideogram VAE attention shapes for #{prefix}")
        end
      end

      def forward(input : ML::Tensor, *, rows_per_command : Int32? = nil) : ML::Tensor
        raise ArgumentError.new("Invalid Ideogram VAE attention input") unless input.shape[3] == @channels
        height = input.shape[1]
        width = input.shape[2]
        sequence = height * width
        normalized = @norm.forward(input)
        query = @query.forward(normalized, rows_per_command: rows_per_command).reshape(1, sequence, @channels)
        key = @key.forward(normalized, rows_per_command: rows_per_command).reshape(1, sequence, @channels)
        value = @value.forward(normalized, rows_per_command: rows_per_command).reshape(1, sequence, @channels)
        attended = ML::Tensor.new(1, sequence, @channels, device: ML::Tensor::Device::GPU)
        Kernels.attention(query, key, value, attended, (1.0_f32 / Math.sqrt(@channels.to_f32)).to_f32)
        Kernels.round_bf16(attended)
        projected = @projection.forward(attended.reshape(1, height, width, @channels), rows_per_command: rows_per_command)
        Kernels.add_residual(input, projected)
      end
    end

    # Native Flux2-style VAE decoder for a single text-to-image latent.
    # It loads only decoder tensors from the official BF16 safetensors snapshot.
    class Decoder
      @post_quant : ConvLayer
      @conv_in : ConvLayer
      @mid_first : ResidualBlock
      @mid_attention : AttentionBlock
      @mid_second : ResidualBlock
      @up_blocks : Array(Array(ResidualBlock))
      @up_convolutions : Hash(Int32, ConvLayer)
      @norm_out : GroupNorm
      @conv_out : ConvLayer

      def self.available? : Bool
        ML::Metal::Device.available?
      end

      def initialize(model_dir : String)
        raise "Ideogram VAE decoder requires Apple Silicon Metal" unless self.class.available?
        checkpoint_path = File.join(model_dir, "vae", "diffusion_pytorch_model.safetensors")
        raise ArgumentError.new("Missing Ideogram VAE checkpoint #{checkpoint_path}") unless File.file?(checkpoint_path)
        checkpoint = DecoderCheckpoint.new(checkpoint_path)
        begin
          @post_quant = ConvLayer.new(checkpoint, "post_quant_conv")
          @conv_in = ConvLayer.new(checkpoint, "decoder.conv_in")
          @mid_first = ResidualBlock.new(checkpoint, "decoder.mid_block.resnets.0")
          @mid_attention = AttentionBlock.new(checkpoint, "decoder.mid_block.attentions.0")
          @mid_second = ResidualBlock.new(checkpoint, "decoder.mid_block.resnets.1")
          @up_blocks = Array(Array(ResidualBlock)).new(4) { [] of ResidualBlock }
          @up_convolutions = {} of Int32 => ConvLayer
          4.times do |level|
            upstream_index = 3 - level
            3.times do |block|
              prefix = "decoder.up_blocks.#{upstream_index}.resnets.#{block}"
              @up_blocks[level] << ResidualBlock.new(checkpoint, prefix)
            end
            if level > 0
              prefix = "decoder.up_blocks.#{upstream_index}.upsamplers.0.conv"
              @up_convolutions[level] = ConvLayer.new(checkpoint, prefix)
            end
          end
          @norm_out = GroupNorm.new(checkpoint, "decoder.conv_norm_out")
          @conv_out = ConvLayer.new(checkpoint, "decoder.conv_out")
        ensure
          checkpoint.close
        end
        unless @post_quant.input_channels == LATENT_CHANNELS && @post_quant.output_channels == LATENT_CHANNELS &&
               @conv_in.input_channels == LATENT_CHANNELS && @mid_attention.channels == 512 &&
               @norm_out.channels == 128 && @conv_out.output_channels == OUTPUT_CHANNELS
          raise ArgumentError.new("Official Ideogram VAE decoder tensor geometry did not match the pinned config")
        end
      end

      def decode_rgb_f32(token_major_latents : Array(Float32), grid_height : Int32 = TOKEN_GRID, grid_width : Int32 = TOKEN_GRID,
                         *, reclaim_scratch : Bool = false) : Array(Float32)
        unpacked = Latent.unpack(token_major_latents, grid_height, grid_width)
        height = grid_height * PATCH_SIZE
        width = grid_width * PATCH_SIZE
        activation = ML::Tensor.from_array(unpacked, ML::Shape.new(1, height, width, LATENT_CHANNELS)).to_gpu
        decode_activation(activation, height, width, reclaim_scratch: reclaim_scratch)
      end

      def decode_rgb_f32(token_major_latents : ML::MetalBuffer) : Array(Float32)
        decode_rgb_f32(token_major_latents) { |_| }
      end

      def decode_rgb_f32(token_major_latents : ML::MetalBuffer, &on_input : Float64 ->) : Array(Float32)
        started = Time.instant
        activation = Latent.unpack_gpu(token_major_latents)
        on_input.call((Time.instant - started).total_seconds)
        decode_activation(activation, TOKEN_GRID * PATCH_SIZE, TOKEN_GRID * PATCH_SIZE)
      end

      # Consume decoder-packed latents. Reference packing has a different order.
      def scene_features(values : Array(Float32), grid : Int32) : ML::Tensor
        raise ArgumentError.new("invalid scene grid") unless grid.in?({12, 32})
        unpacked = Latent.unpack(values, grid, grid)
        side = grid * PATCH_SIZE
        input = ML::Tensor.from_array(unpacked, ML::Shape.new(1, side, side, LATENT_CHANNELS)).to_gpu
        normalized_features(input, side, side)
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
        unless features.on_gpu? && features.dtype.f32? && features.shape == ML::Shape.new(1, 512, 512, 128)
          raise ArgumentError.new("invalid scene feature grid")
        end
      end

      def project_scene_activations(features : ML::Tensor) : Array(Float32)
        validate_scene_features(features)
        project_activated(features, TOKEN_GRID * PATCH_SIZE, TOKEN_GRID * PATCH_SIZE)
      end

      def round_scene_projection!(output : ML::Tensor) : Nil
        Kernels.round_bf16(output)
      end

      def preview_anchor(values : Array(Float32)) : {ML::Tensor, Array(Float32)}
        side = TOKEN_GRID * PATCH_SIZE
        features = scene_features(values, 32)
        # The exact tail applies SiLU in place. Keep the unmodified features
        # on the GPU for later previews and finish the anchor exactly once.
        frozen = ML::Tensor.new(features.shape, device: ML::Tensor::Device::GPU)
        ML::Metal::Dispatch.execute_blit do |blit|
          blit.copy_buffer(features.buffer.not_nil!, 0, frozen.buffer.not_nil!, 0, features.numel * sizeof(Float32))
        end
        {frozen, project!(features, side, side)}
      end

      def preview_parameters : {Array(Float32), Array(Float32)}
        @conv_out.preview_parameters
      end

      private def decode_activation(activation : ML::Tensor, latent_height : Int32, latent_width : Int32,
                                    *, reclaim_scratch : Bool = false) : Array(Float32)
        features = normalized_features(activation, latent_height, latent_width, reclaim_scratch: reclaim_scratch)
        project!(features, latent_height, latent_width)
      end

      private def normalized_features(activation : ML::Tensor, latent_height : Int32, latent_width : Int32,
                                    *, reclaim_scratch : Bool = false) : ML::Tensor
        # Keep individual large convolutions below the command watchdog budget.
        rows = latent_height > TOKEN_GRID * PATCH_SIZE || latent_width > TOKEN_GRID * PATCH_SIZE ? 16 : nil
        activation = @post_quant.forward(activation, rows_per_command: rows)
        activation = @conv_in.forward(activation, rows_per_command: rows)
        activation = @mid_first.forward(activation, rows_per_command: rows)
        activation = @mid_attention.forward(activation, rows_per_command: rows)
        activation = @mid_second.forward(activation, rows_per_command: rows)
        assert_shape!(activation, latent_height, latent_width, 512, "middle block")

        expected_channels = {128, 256, 512, 512}
        3.downto(0) do |level|
          @up_blocks[level].each do |block|
            activation = block.forward(activation, rows_per_command: rows)
            # Dispatches complete synchronously. At the final resolution the
            # previous residual block's intermediates are no longer needed.
            GC.collect if reclaim_scratch && level == 0
          end
          expected_height = latent_height << (3 - level)
          expected_width = latent_width << (3 - level)
          assert_shape!(activation, expected_height, expected_width, expected_channels[level], "up block #{3 - level}")
          if level > 0
            activation = upsample(activation, level, rows)
            # The upsampled tensor has been consumed by the convolution.
            GC.collect if reclaim_scratch && level == 1
          end
        end

        @norm_out.forward(activation)
      end

      private def project!(activation : ML::Tensor, latent_height : Int32, latent_width : Int32) : Array(Float32)
        Kernels.silu(activation)
        project_activated(activation, latent_height, latent_width)
      end

      private def project_activated(activation : ML::Tensor, latent_height : Int32, latent_width : Int32) : Array(Float32)
        rows = latent_height > TOKEN_GRID * PATCH_SIZE || latent_width > TOKEN_GRID * PATCH_SIZE ? 16 : nil
        activation = @conv_out.forward(activation, rows_per_command: rows)
        assert_shape!(activation, latent_height * 8, latent_width * 8, OUTPUT_CHANNELS, "output")
        activation.to_cpu!
        activation.cpu_data.not_nil!.dup
      end

      private def upsample(input : ML::Tensor, level : Int32, rows : Int32?) : ML::Tensor
        height = input.shape[1]
        width = input.shape[2]
        channels = input.shape[3]
        upsampled = ML::Tensor.new(1, height * 2, width * 2, channels, device: ML::Tensor::Device::GPU)
        ML::NN::GPUOps.upsample_nearest_2x(input, upsampled)
        @up_convolutions[level].forward(upsampled, rows_per_command: rows)
      end

      def decode(token_major_latents : Array(Float32)) : Array(UInt8)
        Pixels.rgb8(decode_rgb_f32(token_major_latents))
      end

      private def assert_shape!(tensor : ML::Tensor, height : Int32, width : Int32, channels : Int32, stage : String) : Nil
        unless tensor.shape[0] == 1 && tensor.shape[1] == height && tensor.shape[2] == width && tensor.shape[3] == channels
          raise "Ideogram VAE #{stage} produced unexpected geometry #{tensor.shape}; expected [1,#{height},#{width},#{channels}]"
        end
      end

      def decode_to_ppm(token_major_latents : Array(Float32), output_path : String) : Nil
        Pixels.write_ppm(output_path, decode(token_major_latents))
      end
    end
  {% end %}
end
