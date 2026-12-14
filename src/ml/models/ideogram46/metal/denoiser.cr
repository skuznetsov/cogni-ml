{% if flag?(:darwin) && flag?(:aarch64) && !flag?(:cpu_only) %}
  require "../flow_match"
  require "./text_to_image_block"
  require "./denoiser_boundary"

  module ML::Ideogram46::Metal
    # Single-sample text-to-image denoiser. The text encoder and image decoder
    # are outside this API. Each layer retains its packed checkpoint buffers.
    class Denoiser
      LATENT_CHANNELS = 128
      TEXT_CHANNELS   = 53248
      REFERENCE_CHANNELS = 512
      PIXELS_PER_TOKEN = 16
      LAYERS = 34

      private EULER_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/euler.metal") }}
      private CLEAN_ESTIMATE_SOURCE = {{ read_file("#{__DIR__}/../../../metal/kernels/ideogram46/clean_estimate.metal") }}
      private COMMAND_LAYERS = 8

      private alias View = DenoiserBoundary::F32View
      private alias Checkpoint = ML::Video::CheckpointFile
      private alias Tensor = ML::Video::CheckpointTensor
      private alias DType = ML::GGUF::SafeTensorDType

      struct GenerationResult
        getter latents : Array(Float32)
        getter checkpoint_state : Array(Float32)?

        def initialize(@latents : Array(Float32), @checkpoint_state : Array(Float32)? = nil)
        end
      end

      private def initialize(@boundary : DenoiserBoundary, @layers : Array(TextToImageBlock))
      end

      def self.load(model_dir : String) : self
        ML::Metal::Device.init!
        boundary = DenoiserBoundary.load(model_dir)
        layers = [] of TextToImageBlock
        begin
          LAYERS.times { |layer| layers << TextToImageBlock.load(model_dir, layer) }
          new(boundary, layers)
        rescue ex
          layers.each(&.release)
          boundary.release
          raise ex
        end
      end

      def release : Nil
        @layers.each(&.release)
        @boundary.release
      end

      def generate(input : String, width : Int32, height : Int32, *, tiled_attention : Bool = false,
                   &observe : Int32, Float64 ->) : Array(Float32)
        generate_segment(input, width, height, tiled_attention: tiled_attention,
          start_step: 0, stop_after: FlowMatch::DEFAULT_NUM_STEPS) do |step, seconds|
          observe.call(step, seconds)
        end.latents
      end

      # Runs a bounded interval of the original resolution-adjusted schedule.
      # `start_step` and `stop_after` are absolute schedule indices/counts, so a
      # resumed state never renumbers the remaining six scheduler entries.
      def generate_segment(input : String, width : Int32, height : Int32, *, tiled_attention : Bool = false,
                           start_step : Int32, stop_after : Int32,
                           initial_latent : Array(Float32)? = nil,
                           &observe : Int32, Float64 ->) : GenerationResult
        unless width > 0 && height > 0 && width % PIXELS_PER_TOKEN == 0 && height % PIXELS_PER_TOKEN == 0
          raise ArgumentError.new("Ideogram width and height must be positive multiples of 16")
        end
        image_rows = (width.to_i64 // PIXELS_PER_TOKEN) * (height.to_i64 // PIXELS_PER_TOKEN)
        unless image_rows * LATENT_CHANNELS <= Int32::MAX
          raise ArgumentError.new("Ideogram latent extent is too large")
        end
        image_tokens = image_rows.to_i32
        inputs = Checkpoint.new(input)
        buffers = [] of ML::MetalBuffer
        boundary_work = nil
        block_work = nil
        begin
          tensors = inputs.tensors
          text_info = tensors["text"]
          text_rows = text_info.shape.first? || 0_i64
          unless text_rows > 0 && text_rows * TEXT_CHANNELS <= Int32::MAX
            raise ArgumentError.new("Invalid Ideogram text feature extent")
          end
          text_tokens = text_rows.to_i32
          reference_info = tensors["reference"]?
          reference_tokens = if reference_info
                               reference_rows = reference_info.shape.first? || 0_i64
                               unless reference_info.dtype == DType::F32 &&
                                      reference_info.shape == [reference_rows, REFERENCE_CHANNELS.to_i64] &&
                                      reference_rows.in?({DenoiserBoundary::REFERENCE_TOKENS.to_i64,
                                                          2_i64 * DenoiserBoundary::REFERENCE_TOKENS})
                                 raise ArgumentError.new("Invalid Ideogram reference feature shape or dtype")
                               end
                               reference_rows.to_i32
                             else
                               0
                             end
          token_layout = DenoiserBoundary::TokenLayout.new(text_tokens, reference_tokens, image_tokens)
          tokens = token_layout.total_tokens
          text = upload(inputs, text_info, DType::F32, [text_rows, TEXT_CHANNELS.to_i64], buffers)
          positions = upload_positions(token_layout, width // PIXELS_PER_TOKEN, buffers)
          reference = if info = reference_info
                        upload(inputs, info, DType::F32,
                          [reference_tokens.to_i64, REFERENCE_CHANNELS.to_i64], buffers)
                      end
          latent = upload(inputs, tensors["latent"], DType::F32, [image_rows, LATENT_CHANNELS.to_i64], buffers)
          if restored = initial_latent
            expected_elements = image_rows * LATENT_CHANNELS
            unless start_step > 0 && restored.size == expected_elements && restored.all?(&.finite?)
              raise ArgumentError.new("Invalid Ideogram restored latent shape, step, or values")
            end
            latent.write_bytes(restored.to_unsafe.as(UInt8*), restored.size * sizeof(Float32))
          elsif start_step != 0
            raise ArgumentError.new("Ideogram resumed denoising requires a restored latent")
          end
          inputs.close

          velocity = allocate(image_rows * LATENT_CHANNELS, buffers)
          clean_estimate = stop_after < FlowMatch::DEFAULT_NUM_STEPS ?
                             allocate(image_rows * LATENT_CHANNELS, buffers) : nil
          adaln = allocate(TextToImageBlock::ADALN_DIM.to_i64, buffers)
          hidden_a = allocate(tokens.to_i64 * TextToImageBlock::HIDDEN, buffers)
          hidden_b = allocate(tokens.to_i64 * TextToImageBlock::HIDDEN, buffers)
          block_work = TextToImageBlock::Workspace.new(tokens)
          boundary_work = DenoiserBoundary::Workspace.new(text_tokens, image_tokens, reference_tokens)
          schedule = FlowMatch.schedule(height, width)
          unless start_step >= 0 && start_step < schedule.step_count &&
                 stop_after > start_step && stop_after <= schedule.step_count
            raise ArgumentError.new("Invalid Ideogram denoise schedule interval")
          end
          if stop_after < schedule.step_count && clean_estimate.nil?
            raise ArgumentError.new("A partial Ideogram denoise interval requires a clean estimate buffer")
          end
          (start_step...stop_after).each do |step|
            timestep = schedule.timesteps[step]
            started = Time.instant
            first = 0
            while first < @layers.size
              limit = Math.min(first + COMMAND_LAYERS, @layers.size)
              command_batch do |encoder|
                if first == 0
                  @boundary.encode_input(encoder, View.new(text), View.new(latent), timestep,
                    View.new(hidden_a), View.new(adaln), boundary_work, reference.try { |buffer| View.new(buffer) })
                end
                (first...limit).each do |index|
                  @layers[index].encode(encoder, hidden_a, adaln, positions, hidden_b, block_work,
                    tiled_attention: tiled_attention)
                  hidden_a, hidden_b = hidden_b, hidden_a
                end
                if limit == @layers.size
                  @boundary.encode_output(encoder, View.new(hidden_a), View.new(adaln), View.new(velocity), boundary_work)
                  if step + 1 == stop_after
                    if clean = clean_estimate
                      encode_clean_estimate(encoder, latent, velocity, clean,
                        image_tokens * LATENT_CHANNELS, timestep)
                    end
                  end
                  encode_euler(encoder, latent, velocity, image_tokens * LATENT_CHANNELS, schedule.step_deltas[step])
                end
              end
              first = limit
            end
            observe.call(step, (Time.instant - started).total_seconds)
          end
          state = latent.read(image_tokens * LATENT_CHANNELS)
          raise "Ideogram denoiser produced non-finite latents" unless state.all?(&.finite?)
          if clean = clean_estimate
            preview = clean.read(image_tokens * LATENT_CHANNELS)
            raise "Ideogram clean estimate produced non-finite latents" unless preview.all?(&.finite?)
            GenerationResult.new(preview, state)
          else
            GenerationResult.new(state)
          end
        ensure
          block_work.try(&.release)
          boundary_work.try(&.release)
          buffers.each(&.release)
          inputs.close
        end
      end

      private def command_batch(& : ML::Metal::ComputeEncoder ->) : Nil
        command = ML::Metal::CommandBuffer.new
        begin
          encoder = ML::Metal::ComputeEncoder.new(command)
          begin
            yield encoder
          ensure
            encoder.end_encoding
          end
          command.commit_and_wait
        ensure
          command.discard unless command.committed?
        end
      end

      private def upload(checkpoint : Checkpoint, info : Tensor, dtype : DType, shape : Array(Int64),
                         buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        unless info.dtype == dtype && info.shape == shape
          raise ArgumentError.new("Invalid Ideogram input #{info.name} shape or dtype")
        end
        buffer = allocate(info.n_elements, buffers)
        checkpoint.copy_raw(info, Bytes.new(buffer.contents.as(UInt8*), info.data_bytes.to_i32))
        buffer
      end

      private def allocate(elements : Int64, buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        bytes = elements * sizeof(Float32)
        raise ArgumentError.new("Ideogram buffer exceeds the supported byte extent") if bytes > Int32::MAX
        ML::MetalBuffer.new(bytes).tap { |buffer| buffers << buffer }
      end

      private def upload_positions(layout : DenoiserBoundary::TokenLayout, grid_width : Int32,
                                   buffers : Array(ML::MetalBuffer)) : ML::MetalBuffer
        data = layout.position_ids(grid_width)
        count = data.size
        target = allocate(count.to_i64, buffers)
        target.write_bytes(data.to_unsafe.as(UInt8*), count * sizeof(Int32))
        target
      end

      private def encode_euler(encoder : ML::Metal::ComputeEncoder, sample : ML::MetalBuffer,
                               velocity : ML::MetalBuffer, count : Int32, delta : Float32) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("ideogram46_euler_step", EULER_SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(sample, 0, ML::Metal::BufferAccess::ReadWrite)
        encoder.set_buffer(velocity, 1)
        encoder.set_value(count.to_u32, 2)
        encoder.set_value(delta, 3)
        encoder.dispatch_1d(count)
      end

      private def encode_clean_estimate(encoder : ML::Metal::ComputeEncoder, sample : ML::MetalBuffer,
                                        velocity : ML::MetalBuffer, clean : ML::MetalBuffer,
                                        count : Int32, timestep : Float32) : Nil
        pipeline = ML::Metal::PipelineCache.get_or_compile("ideogram46_clean_estimate", CLEAN_ESTIMATE_SOURCE)
        encoder.set_pipeline(pipeline)
        encoder.set_buffer(sample, 0)
        encoder.set_buffer(velocity, 1)
        encoder.set_buffer(clean, 2, ML::Metal::BufferAccess::Write)
        encoder.set_value(count.to_u32, 3)
        encoder.set_value(timestep, 4)
        encoder.dispatch_1d(count)
      end
    end
  end
{% end %}
